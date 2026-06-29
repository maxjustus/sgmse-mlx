"""Regression tests for the Schrödinger-Bridge sampler + SBVESDE boundary.

These run in the pure MLX env (no torch, no checkpoint needed):
- SBVESDE._sigmas_alphas must collapse sigma_bart to sqrt(eps) at t == T.
  (A float64-contaminated value there blows up the SB sampler's first step,
  whose ODE weights divide by sigma_bar_prev at time_prev == T.)
- get_sb_sampler 'ode' (deterministic) and 'sde' run and return finite output
  of the right shape with a dummy data-prediction model.

Run: cd <repo> && PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/test_sb_sampler.py
"""
import math
import numpy as np
import mlx.core as mx

from sgmse_mlx.sdes import SBVESDE
from sgmse_mlx import sampling


def test_sigma_bart_boundary():
    sde = SBVESDE(k=2.6, c=0.4)
    _, _, sigma_bart, _, _, _ = sde._sigmas_alphas(mx.ones(2))  # t == T == 1
    val = float(sigma_bart[0])
    want = math.sqrt(sde.eps)
    assert abs(val - want) < 1e-6, f"sigma_bart(T)={val} != sqrt(eps)={want}"
    print(f"[PASS] sigma_bart(T)={val:.3e} == sqrt(eps)={want:.3e}")


def test_sb_sampler_runs():
    sde = SBVESDE(k=2.6, c=0.4, N=10)
    shape = (1, 1, 32, 16)
    y = mx.array((np.random.RandomState(0).randn(*shape)
                  + 1j * np.random.RandomState(1).randn(*shape)).astype(np.complex64))

    # dummy data-prediction model: returns a fixed linear combination
    def model(xt, yy, t):
        return 0.5 * xt + 0.5 * yy

    for kind in ("ode", "sde"):
        out, n = sampling.get_sb_sampler(sde, model, y, sampler_type=kind, n_steps=sde.N)()
        mx.eval(out)
        arr = np.array(out)
        assert arr.shape == shape, (kind, arr.shape)
        assert np.isfinite(arr).all(), f"{kind} produced non-finite output"
        print(f"[PASS] SB {kind} sampler: shape {arr.shape}, finite, n_steps={n}")


def main():
    test_sigma_bart_boundary()
    test_sb_sampler_runs()
    print("-" * 50)
    print("OVERALL: PASS")


if __name__ == "__main__":
    main()
