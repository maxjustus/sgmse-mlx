"""Benchmark the NCSN++ backbone forward: MLX/Metal vs PyTorch/CPU (and MPS if it runs).

Runs in the parity env (torch + mlx). Loads real EMA weights from a checkpoint
into both the torch and MLX backbones so the comparison uses identical weights.

Usage:
    PYTHONPATH=. .venv-torch/bin/python -m sgmse_mlx.benchmark --ckpt checkpoints/vb_demand.ckpt
"""
import argparse
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import torch
import mlx.core as mx


def bench(fn, n, warm=2):
    for _ in range(warm):
        fn()
    t0 = time.time()
    for _ in range(n):
        fn()
    return (time.time() - t0) / n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="ncsnpp .ckpt (for real EMA weights)")
    ap.add_argument("--freq", type=int, default=256)
    ap.add_argument("--frames", type=int, default=256)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--nfe", type=int, default=60, help="forwards in a full enhance (N*2)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    from sgmse.backbones.ncsnpp import NCSNpp as TN
    tdnn = TN().eval()
    names = [n for n, _ in tdnn.named_parameters()]
    tdnn.load_state_dict({n: ck["ema"]["shadow_params"][i] for i, n in enumerate(names)}, strict=True)

    from sgmse_mlx.backbones.ncsnpp import NCSNpp as MN
    mdnn = MN()
    items = []
    for n, p in tdnn.named_parameters():
        w = p.detach().numpy()
        items.append((n, mx.array(w.transpose(0, 2, 3, 1) if w.ndim == 4 else w)))
    mdnn.load_weights(items, strict=True)
    mdnn.eval()

    F, T = args.freq, args.frames
    xnp = (np.random.randn(1, 2, F, T) + 1j * np.random.randn(1, 2, F, T)).astype(np.complex64)
    tnp = np.array([0.5], dtype=np.float32)

    xm, tm = mx.array(xnp), mx.array(tnp)
    def mlx_fwd():
        o = mdnn(xm, tm); mx.eval(o); return o
    mlx_t = bench(mlx_fwd, args.iters)

    xt, tt = torch.tensor(xnp), torch.tensor(tnp)
    torch.set_grad_enabled(False)
    cpu_t = bench(lambda: tdnn(xt, tt), max(3, args.iters // 2), warm=1)

    mps_t = "n/a"
    try:
        if torch.backends.mps.is_available():
            tdnn_m = tdnn.to("mps"); xt_m = xt.to("mps"); tt_m = tt.to("mps")
            def mps_fwd():
                o = tdnn_m(xt_m, tt_m); torch.mps.synchronize(); return o
            mps_t = f"{bench(mps_fwd, 5) * 1000:.1f} ms"
    except Exception as e:
        mps_t = f"failed: {str(e)[:60]}"

    print(f"ncsnpp forward, input (1,2,{F},{T}) complex64:")
    print(f"  MLX / Metal : {mlx_t * 1000:7.1f} ms")
    print(f"  torch / CPU : {cpu_t * 1000:7.1f} ms  ({cpu_t / mlx_t:.1f}x vs MLX)")
    print(f"  torch / MPS : {mps_t}")
    print(f"full enhance ({args.nfe} NFE):  MLX ~{mlx_t * args.nfe:.1f}s  torch-CPU ~{cpu_t * args.nfe:.1f}s")


if __name__ == "__main__":
    main()
