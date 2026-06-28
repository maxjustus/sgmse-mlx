"""Parity tests for sgmse_mlx.sdes against numpy reference closed forms.

Deterministic checks (no RNG): OUVESDE _mean/_std/sde/marginal_prob, the
reverse-SDE drift/diffusion, discretize, and reverse discretize, plus a quick
SBVESDE _mean/_std/sde parity check. A separate statistical check validates
OUVESDE.prior_sampling: E[x_T] ~ y, sqrt(E|x_T-y|^2) ~ _std(T), and that the
real and imaginary parts of the noise each carry variance ~ 0.5*std^2 (CN(0,1)).

Run: cd <repo root> && PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/test_sdes.py
"""
import numpy as np
import mlx.core as mx

from sgmse_mlx.sdes import OUVESDE, SBVESDE


def relerr(a_mx, ref_np):
    """Max abs error relative to the scale (max magnitude) of the reference."""
    a = np.array(a_mx)
    diff = np.max(np.abs(a - ref_np))
    scale = np.max(np.abs(ref_np))
    return diff / scale if scale > 0 else diff


# ---------------------------------------------------------------------------
# Inputs: random complex (B, C, F, T) spectrograms and t-values. We round-trip
# through mlx (complex64) so the numpy reference uses the exact float32 values
# the mlx code sees; the residual error is then pure compute precision.
# ---------------------------------------------------------------------------
np.random.seed(1234)
B, C, F, Tdim = 4, 2, 5, 7
shape = (B, C, F, Tdim)

x0_mx = mx.array(np.random.randn(*shape) + 1j * np.random.randn(*shape))
y_mx = mx.array(np.random.randn(*shape) + 1j * np.random.randn(*shape))
x_mx = mx.array(np.random.randn(*shape) + 1j * np.random.randn(*shape))
t_mx = mx.array(np.array([0.05, 0.37, 0.61, 1.0], dtype=np.float64))

x0 = np.array(x0_mx)
y = np.array(y_mx)
x = np.array(x_mx)
t = np.array(t_mx).astype(np.float64)
tb = t[:, None, None, None]  # broadcast over (C, F, T)


# ---------------------------------------------------------------------------
# OUVESDE numpy reference closed forms.
# ---------------------------------------------------------------------------
theta, sigma_min, sigma_max, N = 1.5, 0.05, 0.5, 30
logsig = np.log(sigma_max / sigma_min)
sde = OUVESDE(theta=theta, sigma_min=sigma_min, sigma_max=sigma_max, N=N)


def ref_mean(x0, y, t):
    e = np.exp(-theta * t)[:, None, None, None]
    return e * x0 + (1 - e) * y


def ref_std(t):
    return np.sqrt(
        (sigma_min**2 * np.exp(-2 * theta * t) * (np.exp(2 * (theta + logsig) * t) - 1) * logsig)
        / (theta + logsig)
    )


def ref_sde(x, y, t):
    drift = theta * (y - x)
    sigma = sigma_min * (sigma_max / sigma_min) ** t
    diffusion = sigma * np.sqrt(2 * logsig)
    return drift, diffusion


def fake_score(xx, yy, tt):
    # deterministic complex score (no RNG); works on numpy and mlx alike.
    return 0.3 * xx - 0.1 * yy


checks = {}

# _mean / _std / marginal_prob
checks["_mean"] = relerr(sde._mean(x0_mx, y_mx, t_mx), ref_mean(x0, y, t))
checks["_std"] = relerr(sde._std(t_mx), ref_std(t))
mp_mean, mp_std = sde.marginal_prob(x0_mx, y_mx, t_mx)
checks["marginal_prob.mean"] = relerr(mp_mean, ref_mean(x0, y, t))
checks["marginal_prob.std"] = relerr(mp_std, ref_std(t))

# sde drift / diffusion
d_mx, g_mx = sde.sde(x_mx, y_mx, t_mx)
d_ref, g_ref = ref_sde(x, y, t)
checks["sde.drift"] = relerr(d_mx, d_ref)
checks["sde.diffusion"] = relerr(g_mx, g_ref)

# reverse SDE drift / diffusion, both probability_flow modes
for pf in (False, True):
    rsde = sde.reverse(fake_score, probability_flow=pf)
    factor = 0.5 if pf else 1.0
    sde_drift, sde_diff = ref_sde(x, y, t)
    score = fake_score(x, y, t)
    score_drift = -(sde_diff[:, None, None, None] ** 2) * score * factor
    total_drift_ref = sde_drift + score_drift
    diff_ref = np.zeros_like(sde_diff) if pf else sde_diff
    td_mx, diff_out_mx = rsde.sde(x_mx, y_mx, t_mx)
    checks[f"reverse.drift[pf={pf}]"] = relerr(td_mx, total_drift_ref)
    checks[f"reverse.diffusion[pf={pf}]"] = relerr(diff_out_mx, diff_ref) if not pf \
        else float(np.max(np.abs(np.array(diff_out_mx))))

# discretize (forward) and reverse discretize
dt = 1.0 / N
f_mx, G_mx = sde.discretize(x_mx, y_mx, t_mx, dt)
f_ref = d_ref * dt
G_ref = g_ref * np.sqrt(dt)
checks["discretize.f"] = relerr(f_mx, f_ref)
checks["discretize.G"] = relerr(G_mx, G_ref)

for pf in (False, True):
    rsde = sde.reverse(fake_score, probability_flow=pf)
    factor = 0.5 if pf else 1.0
    score = fake_score(x, y, t)
    rev_f_ref = f_ref - (G_ref[:, None, None, None] ** 2) * score * factor
    rev_G_ref = np.zeros_like(G_ref) if pf else G_ref
    rev_f_mx, rev_G_mx = rsde.discretize(x_mx, y_mx, t_mx, dt)
    checks[f"reverse.discretize.f[pf={pf}]"] = relerr(rev_f_mx, rev_f_ref)
    checks[f"reverse.discretize.G[pf={pf}]"] = relerr(rev_G_mx, rev_G_ref) if not pf \
        else float(np.max(np.abs(np.array(rev_G_mx))))


# ---------------------------------------------------------------------------
# SBVESDE numpy reference (sde / _mean / _std).
# ---------------------------------------------------------------------------
k, c, eps = 2.6, 0.4, 1e-8
sbve = SBVESDE(k=k, c=c, N=50, eps=eps)


def ref_sbve_sigmas(t):
    sigma_t = np.sqrt((c * (k ** (2 * t) - 1.0)) / (2 * np.log(k)))
    sigma_T = np.sqrt((c * (k ** (2 * 1) - 1.0)) / (2 * np.log(k)))
    sigma_bart = np.sqrt(sigma_T**2 - sigma_t**2 + eps)
    alpha_t = np.ones_like(t)
    alpha_bart = alpha_t / (1.0 + eps)
    return sigma_t, sigma_T, sigma_bart, alpha_t, alpha_bart


def ref_sbve_mean(x0, y, t):
    sigma_t, sigma_T, sigma_bart, alpha_t, alpha_bart = ref_sbve_sigmas(t)
    w_xt = alpha_t * sigma_bart**2 / (sigma_T**2 + eps)
    w_yt = alpha_bart * sigma_t**2 / (sigma_T**2 + eps)
    return w_xt[:, None, None, None] * x0 + w_yt[:, None, None, None] * y


def ref_sbve_std(t):
    sigma_t, sigma_T, sigma_bart, alpha_t, alpha_bart = ref_sbve_sigmas(t)
    return (alpha_t * sigma_bart * sigma_t) / (sigma_T + eps)


# avoid t == T == 1 exactly (sigma_bart -> sqrt(eps), tiny, rel-error unstable)
t2_mx = mx.array(np.array([0.05, 0.37, 0.61, 0.9], dtype=np.float64))
t2 = np.array(t2_mx).astype(np.float64)
_, g_sbve = sbve.sde(x_mx, y_mx, t2_mx)
checks["sbve.sde.g"] = relerr(g_sbve, np.sqrt(c) * k ** t2)
checks["sbve._mean"] = relerr(sbve._mean(x0_mx, y_mx, t2_mx), ref_sbve_mean(x0, y, t2))
checks["sbve._std"] = relerr(sbve._std(t2_mx), ref_sbve_std(t2))


# ---------------------------------------------------------------------------
# Report deterministic parity.
# ---------------------------------------------------------------------------
print("=== deterministic parity (max rel error) ===")
max_rel = 0.0
for name, err in checks.items():
    print(f"  {name:32s} {err:.3e}")
    max_rel = max(max_rel, err)
print(f"max rel error (deterministic): {max_rel:.3e}")
det_ok = max_rel < 1e-5


# ---------------------------------------------------------------------------
# Statistical check on OUVESDE.prior_sampling: CN(0,1) noise convention.
# ---------------------------------------------------------------------------
mx.random.seed(0)
Bs, Cs, Fs, Ts = 4000, 1, 8, 8
y_const = (1.0 + 2.0j)
y_big = mx.full((Bs, Cs, Fs, Ts), y_const, dtype=mx.complex64)
x_T = sde.prior_sampling((Bs, Cs, Fs, Ts), y_big)
xT = np.array(x_T)

std_T = float(ref_std(np.array([1.0]))[0])

mean_re = xT.real.mean()
mean_im = xT.imag.mean()
var_re = xT.real.var()
var_im = xT.imag.var()
rms = np.sqrt(np.mean(np.abs(xT - y_const) ** 2))

expected_half_var = 0.5 * std_T**2

print("\n=== prior_sampling statistics (N = %d samples) ===" % xT.size)
print(f"  E[Re] = {mean_re:.4f} (want {y_const.real})   E[Im] = {mean_im:.4f} (want {y_const.imag})")
print(f"  Var[Re] = {var_re:.5f}  Var[Im] = {var_im:.5f}  (want {expected_half_var:.5f})")
print(f"  rms|x_T - y| = {rms:.5f}  _std(T) = {std_T:.5f}")

stat_ok = (
    abs(mean_re - y_const.real) < 0.02
    and abs(mean_im - y_const.imag) < 0.02
    and abs(var_re - expected_half_var) / expected_half_var < 0.05
    and abs(var_im - expected_half_var) / expected_half_var < 0.05
    and abs(rms - std_T) / std_T < 0.05
)

print()
if det_ok and stat_ok:
    print(f"PASS  max_rel_error={max_rel:.3e}  (deterministic) ; prior_sampling stats OK")
else:
    print(f"FAIL  det_ok={det_ok} (max_rel_error={max_rel:.3e})  stat_ok={stat_ok}")
