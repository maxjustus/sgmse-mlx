"""De-collapsed full-model parity test for the NCSN++ backbone family.

The per-backbone tests instantiate the network at its default init, where
``init_scale=0`` zeroes the last conv of every resblock (and the output-skip
convs). At random init that makes the output collapse to a near-constant
(the final bias), so a torch-vs-MLX comparison can pass while barely
exercising the forward path.

This test avoids that trap: it randomizes EVERY parameter to a non-zero value
in torch, copies them into the MLX module, and asserts BOTH
  (1) torch<->MLX parity (rel err < 5e-3), and
  (2) genuine input-dependence (two different inputs produce different outputs),
so a collapsed/constant output cannot masquerade as a pass.

Run: cd <repo> && PYTHONPATH=. .venv-torch/bin/python sgmse_mlx/tests/test_backbones_decollapsed.py
(requires the torch+mlx parity env)
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import mlx.core as mx

from sgmse.backbones.ncsnpp import NCSNpp as T_ncsnpp
from sgmse.backbones.ncsnpp_48k import NCSNpp_48k as T_48k
from sgmse.backbones.ncsnpp_v2 import NCSNpp_v2 as T_v2
from sgmse_mlx.backbones.ncsnpp import NCSNpp as M_ncsnpp
from sgmse_mlx.backbones.ncsnpp_48k import NCSNpp_48k as M_48k
from sgmse_mlx.backbones.ncsnpp_v2 import NCSNpp_v2 as M_v2

PARITY_TOL = 5e-3
INPUT_DEP_MIN = 0.05


def copy_weights(tm, mm):
    items = []
    for name, p in tm.named_parameters():
        w = p.detach().numpy()
        if w.ndim == 4:  # conv2d weight O,I,kH,kW -> O,kH,kW,I
            w = w.transpose(0, 2, 3, 1)
        items.append((name, mx.array(w)))
    mm.load_weights(items, strict=True)
    mm.eval()


def rel_err(a, b):
    return float(np.abs(a - b).max() / (np.sqrt((np.abs(b) ** 2).mean()) + 1e-12))


def run(name, T, M, three_arg):
    torch.manual_seed(0)
    tm = T().eval()
    for p in tm.parameters():  # de-collapse: every param non-zero in BOTH frameworks
        p.data = torch.randn_like(p) * 0.05
    mm = M()
    copy_weights(tm, mm)

    xa = torch.randn(1, 2, 256, 64, dtype=torch.complex64)
    xb = torch.randn(1, 2, 256, 64, dtype=torch.complex64)
    t = torch.ones(1) * 0.5

    def torch_out(xc):
        if three_arg:
            return tm(xc[:, [0]], xc[:, [1]], t).detach().numpy()
        return tm(xc, t).detach().numpy()

    def mlx_out(xc):
        xm = mx.array(xc.numpy())
        tm_ = mx.array(t.numpy())
        o = mm(xm[:, 0:1], xm[:, 1:2], tm_) if three_arg else mm(xm, tm_)
        mx.eval(o)
        return np.array(o)

    ta, tb = torch_out(xa), torch_out(xb)
    ma, mb = mlx_out(xa), mlx_out(xb)
    pa, pb = rel_err(ma, ta), rel_err(mb, tb)
    input_dep = rel_err(ta, tb)  # how much torch output changes between the two inputs

    ok = pa < PARITY_TOL and pb < PARITY_TOL and input_dep > INPUT_DEP_MIN
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: parity={max(pa, pb):.2e} "
          f"(tol {PARITY_TOL:g})  input_dependence={input_dep:.3f} (min {INPUT_DEP_MIN:g})")
    assert ok, name
    return max(pa, pb)


def main():
    worst = 0.0
    for name, T, M, three in [
        ("ncsnpp", T_ncsnpp, M_ncsnpp, False),
        ("ncsnpp_48k", T_48k, M_48k, False),
        ("ncsnpp_v2", T_v2, M_v2, True),
    ]:
        worst = max(worst, run(name, T, M, three))
    print("-" * 60)
    print(f"OVERALL: PASS  worst parity={worst:.2e}")


if __name__ == "__main__":
    main()
