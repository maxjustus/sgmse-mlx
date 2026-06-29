"""Independent adversarial verification of the MLX NCSN++ port.

Builds the upstream torch NCSNpp and the MLX NCSNpp, copies weights by name
using an INDEPENDENT transpose helper, and compares forward outputs in-process.

Run:
  cd /Users/audio/dev/audio/sgmse-mlx && PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/verify_ncsnpp.py
"""
import numpy as np
import torch
import mlx.core as mx
from mlx.utils import tree_flatten

from sgmse.backbones.ncsnpp import NCSNpp as TorchNCSNpp
from sgmse_mlx.backbones.ncsnpp import NCSNpp as MLXNCSNpp
from sgmse.backbones.ncsnpp_utils import layerspp as torch_layerspp
from sgmse_mlx.backbones import layers as mlx_layers


# ---------------------------------------------------------------------------
# Independent weight copy: torch named_parameters -> mlx, keyed by name.
# 4D conv weight (O,I,kH,kW) -> (O,kH,kW,I); everything else unchanged.
# ---------------------------------------------------------------------------
def torch_params_to_mlx(torch_model):
    weights = []
    for name, p in torch_model.named_parameters():
        arr = p.detach().cpu().numpy()
        if arr.ndim == 4:
            arr = np.transpose(arr, (0, 2, 3, 1))
        weights.append((name, mx.array(arr)))
    return weights


def names_torch(torch_model):
    return set(n for n, _ in torch_model.named_parameters())


def names_mlx(mlx_model):
    return set(n for n, _ in tree_flatten(mlx_model.parameters()))


def make_input(B, F, T, seed):
    rng = np.random.default_rng(seed)
    # complex (B, 2, F, T): ch0 current state, ch1 conditioning y
    re = rng.standard_normal((B, 2, F, T)).astype(np.float32)
    im = rng.standard_normal((B, 2, F, T)).astype(np.float32)
    x_np = re + 1j * im
    return x_np


def run_torch(model, x_np, sigmas_np):
    xt = torch.from_numpy(x_np.astype(np.complex64))
    st = torch.from_numpy(sigmas_np.astype(np.float32))
    with torch.no_grad():
        out = model(xt, st)
    return out.detach().cpu().numpy()  # complex (B,1,F,T)


def run_mlx(model, x_np, sigmas_np):
    xm = mx.array(x_np.astype(np.complex64))
    sm = mx.array(sigmas_np.astype(np.float32))
    out = model(xm, sm)
    mx.eval(out)
    return np.array(out)  # complex (B,1,F,T)


def rel_err(a, b):
    return float(np.linalg.norm((a - b).ravel()) / (np.linalg.norm(b.ravel()) + 1e-30))


def main():
    torch.manual_seed(0)
    tmodel = TorchNCSNpp().eval()
    mmodel = MLXNCSNpp()

    # ---- name parity (independent, both directions) ----
    tn, mn = names_torch(tmodel), names_mlx(mmodel)
    only_torch = sorted(tn - mn)
    only_mlx = sorted(mn - tn)
    name_parity = (len(only_torch) == 0 and len(only_mlx) == 0)
    print(f"[names] torch={len(tn)} mlx={len(mn)} parity={name_parity}")
    if only_torch:
        print("  only in torch:", only_torch[:20])
    if only_mlx:
        print("  only in mlx:", only_mlx[:20])

    # ---- copy weights by name, strict ----
    weights = torch_params_to_mlx(tmodel)
    mmodel.load_weights(weights, strict=True)
    mmodel.eval()
    print(f"[copy] loaded {len(weights)} tensors strict=True")

    # ---- channel-order check: real/imag split matches upstream ----
    x_np = make_input(B=2, F=256, T=64, seed=1)
    xt = torch.from_numpy(x_np.astype(np.complex64))
    torch_4ch = torch.cat((xt[:, [0]].real, xt[:, [0]].imag,
                           xt[:, [1]].real, xt[:, [1]].imag), dim=1).numpy()  # (B,4,F,T)
    xm = mx.array(x_np.astype(np.complex64))
    mlx_4ch = np.array(mx.stack([xm[:, 0].real, xm[:, 0].imag,
                                 xm[:, 1].real, xm[:, 1].imag], axis=-1))  # (B,F,T,4)
    chan_err = float(np.abs(np.transpose(torch_4ch, (0, 2, 3, 1)) - mlx_4ch).max())
    print(f"[channels] real/imag split max abs err NHWC = {chan_err:.3e}")

    # ---- instrument attention to confirm resolution-16 path fires ----
    seen_torch_attn = []
    seen_mlx_attn = []
    _t_fwd = torch_layerspp.AttnBlockpp.forward
    def t_fwd(self, x):
        seen_torch_attn.append(int(x.shape[-2]))  # H (freq)
        return _t_fwd(self, x)
    torch_layerspp.AttnBlockpp.forward = t_fwd

    _m_call = mlx_layers.AttnBlockpp.__call__
    def m_call(self, x):
        seen_mlx_attn.append(int(x.shape[1]))  # H (freq, NHWC axis 1)
        return _m_call(self, x)
    mlx_layers.AttnBlockpp.__call__ = m_call

    # ---- edge-case forward comparisons ----
    cases = []
    edge = []

    def compare(label, B, F, T, seed, sigma_val):
        x_np = make_input(B, F, T, seed)
        sig = np.full((B,), sigma_val, dtype=np.float32)
        out_t = run_torch(tmodel, x_np, sig)
        out_m = run_mlx(mmodel, x_np, sig)
        re = rel_err(out_m, out_t)
        mae = float(np.abs(out_m - out_t).max())
        ok = (out_t.shape == out_m.shape) and re < 5e-3
        print(f"[case {label}] shape t={out_t.shape} m={out_m.shape} "
              f"dt_t={out_t.dtype} dt_m={out_m.dtype} rel_err={re:.3e} max_abs={mae:.3e} ok={ok}")
        cases.append((label, re, ok, out_t.shape, out_m.shape, out_t.dtype, out_m.dtype))
        edge.append({"case": label, "rel_err": f"{re:.3e}", "ok": bool(ok)})
        return re

    # main / full model case
    full_re = compare("T64_sig0.5", B=2, F=256, T=64, seed=1, sigma_val=0.5)
    # different T
    compare("T128_sig0.5", B=1, F=256, T=128, seed=2, sigma_val=0.5)
    # different time_cond value
    compare("T64_sig1.7", B=1, F=256, T=64, seed=3, sigma_val=1.7)
    compare("T64_sig0.01", B=1, F=256, T=64, seed=4, sigma_val=0.01)

    print(f"[attn] torch H-dims seen: {sorted(set(seen_torch_attn))} "
          f"(count {len(seen_torch_attn)})")
    print(f"[attn] mlx   H-dims seen: {sorted(set(seen_mlx_attn))} "
          f"(count {len(seen_mlx_attn)})")
    attn_fired = (16 in set(seen_mlx_attn)) and (16 in set(seen_torch_attn))
    print(f"[attn] resolution-16 path exercised: {attn_fired}")

    # dtype / shape of full output
    out_dtype_ok = all(np.iscomplexobj(np.empty(0, dtype=c[5])) for c in cases)
    print(f"[dtype] all torch outputs complex: {out_dtype_ok}")

    all_ok = (name_parity and chan_err < 1e-6 and attn_fired
              and all(c[2] for c in cases))
    print(f"\nVERDICT pass={all_ok}  full_model_rel_err={full_re:.3e}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
