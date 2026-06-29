"""Benchmark the backbone forward: MLX/Metal (compiled + not) vs PyTorch/CPU.

Runs in the parity env (torch + mlx). Loads real EMA weights from a checkpoint
into both the torch and MLX backbones (matching the checkpoint's backbone) so
the comparison uses identical weights. Reports the MIN over many iterations,
which rejects contention spikes on a loaded machine.

Usage:
    PYTHONPATH=. .venv-torch/bin/python -m sgmse_mlx.benchmark --ckpt checkpoints/vb_demand.ckpt
    PYTHONPATH=. .venv-torch/bin/python -m sgmse_mlx.benchmark --ckpt ears_wham_48k.ckpt --freq 768
"""
import argparse
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch
import mlx.core as mx

# backbone name -> upstream torch class
TORCH_BACKBONES = {
    "ncsnpp": ("sgmse.backbones.ncsnpp", "NCSNpp"),
    "ncsnpp_48k": ("sgmse.backbones.ncsnpp_48k", "NCSNpp_48k"),
    "ncsnpp_v2": ("sgmse.backbones.ncsnpp_v2", "NCSNpp_v2"),
}


def bench(fn, n, warm=3):
    """Min wall-time over n calls (min rejects contention spikes)."""
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        s = time.time()
        fn()
        ts.append(time.time() - s)
    return min(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help=".ckpt for real EMA weights")
    ap.add_argument("--freq", type=int, default=256, help="freq bins (256 @16k, 768 @48k)")
    ap.add_argument("--frames", type=int, default=256)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--nfe", type=int, default=60, help="forwards in a full enhance (≈2*N)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    backbone = ck["hyper_parameters"]["backbone"]
    v2 = backbone == "ncsnpp_v2"
    import importlib
    mod, cls = TORCH_BACKBONES[backbone]
    tdnn = getattr(importlib.import_module(mod), cls)().eval()
    names = [n for n, _ in tdnn.named_parameters()]
    shadow = ck["ema"]["shadow_params"]
    assert len(names) == len(shadow), f"{backbone}: {len(names)} params vs {len(shadow)} shadow"
    tdnn.load_state_dict({n: shadow[i] for i, n in enumerate(names)}, strict=True)

    from sgmse_mlx.backbones.shared import BackboneRegistry
    mdnn = BackboneRegistry.get_by_name(backbone)()
    mdnn.load_weights([(n, mx.array(p.detach().numpy().transpose(0, 2, 3, 1)
                                    if p.ndim == 4 else p.detach().numpy()))
                       for n, p in tdnn.named_parameters()], strict=True)
    mdnn.eval()

    F, T = args.freq, args.frames
    xnp = (np.random.randn(1, 2, F, T) + 1j * np.random.randn(1, 2, F, T)).astype(np.complex64)
    tnp = np.array([0.5], dtype=np.float32)
    xm, tm = mx.array(xnp), mx.array(tnp)

    # v2 takes (x, y, t) as separate complex channels; others take (cat[x,y], t).
    def mlx_call(m):
        return m(xm[:, 0:1], xm[:, 1:2], tm) if v2 else m(xm, tm)

    def mlx_fwd():
        o = mlx_call(mdnn); mx.eval(o); return o
    mlx_t = bench(mlx_fwd, args.iters)

    cmdnn = mx.compile(mdnn)
    def mlx_fwd_c():
        o = (cmdnn(xm[:, 0:1], xm[:, 1:2], tm) if v2 else cmdnn(xm, tm)); mx.eval(o); return o
    mlx_tc = bench(mlx_fwd_c, args.iters)

    xt, tt = torch.tensor(xnp), torch.tensor(tnp)
    torch.set_grad_enabled(False)
    def torch_fwd():
        return tdnn(xt[:, [0]], xt[:, [1]], tt) if v2 else tdnn(xt, tt)
    cpu_t = bench(torch_fwd, max(3, args.iters // 2), warm=1)

    print(f"{backbone} forward, input (1,2,{F},{T}) complex64 — min of {args.iters}:")
    print(f"  MLX / Metal (compiled)   : {mlx_tc * 1000:7.1f} ms")
    print(f"  MLX / Metal (uncompiled) : {mlx_t * 1000:7.1f} ms   (compile {mlx_t / mlx_tc:.2f}x)")
    print(f"  torch / CPU              : {cpu_t * 1000:7.1f} ms   ({cpu_t / mlx_tc:.1f}x vs MLX compiled)")
    print(f"full enhance ({args.nfe} NFE): MLX compiled ~{mlx_tc * args.nfe:.1f}s  torch-CPU ~{cpu_t * args.nfe:.1f}s")


if __name__ == "__main__":
    main()
