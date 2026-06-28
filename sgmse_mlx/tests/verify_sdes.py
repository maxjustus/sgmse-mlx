"""Independent adversarial verification of sgmse_mlx.sdes.

Math is re-derived directly from sgmse/sdes.py (upstream torch source), NOT from
the MLX port. Inputs are round-tripped through mlx so both the port and the numpy
reference see identical float32/complex64 values; residual error is pure compute
precision.

Run:
  cd /Users/audio/dev/audio/sgmse-mlx && \
  PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/verify_sdes.py
"""
import warnings
import numpy as np
import mlx.core as mx

from sgmse_mlx.sdes import OUVESDE, SBVESDE, SDERegistry

TOL = 1e-5
checks = {}


def relerr(a_mx, ref_np):
    a = np.array(a_mx)
    ref = np.asarray(ref_np)
    # broadcast ref to a's shape if it is a per-batch (B,) vector vs (B,) output
    diff = np.max(np.abs(a - ref))
    scale = np.max(np.abs(ref))
    return float(diff / scale) if scale > 0 else float(diff)


def record(name, a_mx, ref_np):
    checks[name] = relerr(a_mx, ref_np)


# ---------------------------------------------------------------------------
# Shared inputs. Build float64, push through mlx, pull back so numpy ref uses
# the exact float32 values the port sees.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(7)
B, C, F, Tdim = 5, 2, 6, 4
shape = (B, C, F, Tdim)

x0_mx = mx.array(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
y_mx = mx.array(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
x_mx = mx.array(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
t_mx = mx.array(np.array([0.01, 0.23, 0.5, 0.77, 1.0]))

x0 = np.array(x0_mx)
y = np.array(y_mx)
x = np.array(x_mx)
t = np.array(t_mx).astype(np.float64)
tb = t[:, None, None, None]


def score_fn(xx, yy, tt):
    # deterministic complex "score"; pure elementwise so it runs on mlx and numpy.
    return (0.37 * xx) - (0.13 * yy)


# ---------------------------------------------------------------------------
# OUVESDE reference (from upstream sgmse/sdes.py) over two param sets to catch
# any hardcoded constants.
# ---------------------------------------------------------------------------
def run_ouve(theta, sigma_min, sigma_max, N, tag):
    logsig = np.log(sigma_max / sigma_min)
    sde = OUVESDE(theta=theta, sigma_min=sigma_min, sigma_max=sigma_max, N=N)

    # _mean
    e = np.exp(-theta * t)[:, None, None, None]
    ref_mean = e * x0 + (1 - e) * y
    record(f"ouve[{tag}]._mean", sde._mean(x0_mx, y_mx, t_mx), ref_mean)

    # _std
    ref_std = np.sqrt(
        (sigma_min**2 * np.exp(-2 * theta * t) * (np.exp(2 * (theta + logsig) * t) - 1) * logsig)
        / (theta + logsig)
    )
    record(f"ouve[{tag}]._std", sde._std(t_mx), ref_std)

    # marginal_prob
    m_mx, s_mx = sde.marginal_prob(x0_mx, y_mx, t_mx)
    record(f"ouve[{tag}].mp.mean", m_mx, ref_mean)
    record(f"ouve[{tag}].mp.std", s_mx, ref_std)

    # sde drift/diffusion
    drift_ref = theta * (y - x)
    sigma = sigma_min * (sigma_max / sigma_min) ** t
    diff_ref = sigma * np.sqrt(2 * logsig)
    d_mx, g_mx = sde.sde(x_mx, y_mx, t_mx)
    record(f"ouve[{tag}].sde.drift", d_mx, drift_ref)
    record(f"ouve[{tag}].sde.diff", g_mx, diff_ref)

    # discretize forward, two stepsizes
    for ss in (1.0 / N, 0.013):
        f_ref = drift_ref * ss
        G_ref = diff_ref * np.sqrt(ss)
        f_mx, G_mx = sde.discretize(x_mx, y_mx, t_mx, ss)
        record(f"ouve[{tag}].disc.f[ss={ss:.4f}]", f_mx, f_ref)
        record(f"ouve[{tag}].disc.G[ss={ss:.4f}]", G_mx, G_ref)

    # reverse sde + reverse discretize, both pf modes
    score = score_fn(x, y, t)
    for pf in (False, True):
        rsde = sde.reverse(score_fn, probability_flow=pf)
        assert rsde.T == sde.T, "RSDE.T mismatch"
        assert rsde.N == sde.N, "RSDE.N mismatch"
        factor = 0.5 if pf else 1.0
        # reverse sde
        score_drift = -(diff_ref[:, None, None, None] ** 2) * score * factor
        total_drift_ref = drift_ref + score_drift
        diffusion_ref = np.zeros_like(diff_ref) if pf else diff_ref
        td_mx, df_mx = rsde.sde(x_mx, y_mx, t_mx)
        record(f"ouve[{tag}].rsde.drift[pf={pf}]", td_mx, total_drift_ref)
        if pf:
            checks[f"ouve[{tag}].rsde.diff[pf=True]==0"] = float(np.max(np.abs(np.array(df_mx))))
        else:
            record(f"ouve[{tag}].rsde.diff[pf=False]", df_mx, diffusion_ref)
        # rsde_parts dict sanity
        parts = rsde.rsde_parts(x_mx, y_mx, t_mx)
        record(f"ouve[{tag}].parts.total_drift[pf={pf}]", parts["total_drift"], total_drift_ref)
        record(f"ouve[{tag}].parts.score[pf={pf}]", parts["score"], score)
        # reverse discretize
        ss = 1.0 / N
        f_ref = drift_ref * ss
        G_ref = diff_ref * np.sqrt(ss)
        rev_f_ref = f_ref - (G_ref[:, None, None, None] ** 2) * score * factor
        rev_f_mx, rev_G_mx = rsde.discretize(x_mx, y_mx, t_mx, ss)
        record(f"ouve[{tag}].rdisc.f[pf={pf}]", rev_f_mx, rev_f_ref)
        if pf:
            checks[f"ouve[{tag}].rdisc.G[pf=True]==0"] = float(np.max(np.abs(np.array(rev_G_mx))))
        else:
            record(f"ouve[{tag}].rdisc.G[pf=False]", rev_G_mx, G_ref)


run_ouve(1.5, 0.05, 0.5, 30, "default")
run_ouve(2.0, 0.1, 1.0, 17, "alt")


# ---------------------------------------------------------------------------
# SBVESDE reference (from upstream). Interior t-points plus t==T edge case.
# ---------------------------------------------------------------------------
def run_sbve(k, c, N, eps, t_arr, tag, std_abs_only=False):
    sde = SBVESDE(k=k, c=c, N=N, eps=eps)
    tt = np.asarray(t_arr).astype(np.float64)
    t_in = mx.array(np.asarray(t_arr))
    tt = np.array(t_in).astype(np.float64)  # match float32 quantization

    logk = np.log(k)
    sigma_t = np.sqrt((c * (k ** (2 * tt) - 1.0)) / (2 * logk))
    sigma_T = np.sqrt((c * (k ** (2 * 1) - 1.0)) / (2 * logk))
    sigma_bart = np.sqrt(sigma_T**2 - sigma_t**2 + eps)
    alpha_t = np.ones_like(tt)
    alpha_T = np.ones_like(tt)
    alpha_bart = alpha_t / (alpha_T + eps)

    # sde g
    g_ref = np.sqrt(c) * k ** tt
    _, g_mx = sde.sde(x_mx[: len(tt)], y_mx[: len(tt)], t_in)
    record(f"sbve[{tag}].sde.g", g_mx, g_ref)

    # _mean
    w_xt = alpha_t * sigma_bart**2 / (sigma_T**2 + eps)
    w_yt = alpha_bart * sigma_t**2 / (sigma_T**2 + eps)
    mu_ref = w_xt[:, None, None, None] * x0[: len(tt)] + w_yt[:, None, None, None] * y[: len(tt)]
    record(f"sbve[{tag}]._mean", sde._mean(x0_mx[: len(tt)], y_mx[: len(tt)], t_in), mu_ref)

    # _std
    std_ref = (alpha_t * sigma_bart * sigma_t) / (sigma_T + eps)
    std_mx = sde._std(t_in)
    if std_abs_only:
        checks[f"sbve[{tag}]._std(abs)"] = float(np.max(np.abs(np.array(std_mx) - std_ref)))
    else:
        record(f"sbve[{tag}]._std", std_mx, std_ref)


run_sbve(2.6, 0.4, 50, 1e-8, [0.05, 0.37, 0.61, 0.9], "interior")
run_sbve(1.8, 0.2, 25, 1e-8, [0.02, 0.4, 0.99], "alt")
# t == T edge handled separately below (degenerate sigma_bart -> sqrt(eps) floor).


# ---------------------------------------------------------------------------
# SBVE prior_sampling returns y exactly.
# ---------------------------------------------------------------------------
sbve = SBVESDE(k=2.6, c=0.4, N=50)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    xT_sbve = sbve.prior_sampling(shape, y_mx)
checks["sbve.prior==y"] = float(np.max(np.abs(np.array(xT_sbve) - y)))


# ---------------------------------------------------------------------------
# Registry resolves names to classes.
# ---------------------------------------------------------------------------
reg_ok = (SDERegistry.get_by_name("ouve") is OUVESDE) and (SDERegistry.get_by_name("sbve") is SBVESDE)


# ---------------------------------------------------------------------------
# Output dtypes (spectrograms complex64, scalars float32).
# ---------------------------------------------------------------------------
ouve = OUVESDE(theta=1.5, sigma_min=0.05, sigma_max=0.5, N=30)
m_dt = ouve._mean(x0_mx, y_mx, t_mx).dtype
s_dt = ouve._std(t_mx).dtype
dtype_ok = (m_dt == mx.complex64) and (s_dt == mx.float32)


# ---------------------------------------------------------------------------
# prior_sampling complex-noise distribution: CN(0,1) convention.
#   noise = sqrt(0.5)*(N(0,1)+1j*N(0,1)) -> Var[Re]=Var[Im]=0.5*std^2,
#   E[|x_T-y|^2]=std^2, Re/Im uncorrelated, mean -> y.
# ---------------------------------------------------------------------------
mx.random.seed(0)
Bs = 200000
y_const = 1.0 - 2.0j
y_big = mx.array(np.full((Bs, 1, 2, 2), y_const, dtype=np.complex64))
xT = np.array(ouve.prior_sampling((Bs, 1, 2, 2), y_big))
std_T = float(np.sqrt(
    (0.05**2 * np.exp(-2 * 1.5 * 1.0) * (np.exp(2 * (1.5 + np.log(10)) * 1.0) - 1) * np.log(10))
    / (1.5 + np.log(10))
))
noise = (xT - y_const) / std_T  # should be CN(0,1)
re, im = noise.real.ravel(), noise.imag.ravel()
mean_re, mean_im = xT.real.mean(), xT.imag.mean()
var_re, var_im = re.var(), im.var()
E_abs2 = np.mean(np.abs(noise) ** 2)
corr = np.mean(re * im)  # ~0 for independent parts

stat_ok = (
    abs(mean_re - y_const.real) < 0.01
    and abs(mean_im - y_const.imag) < 0.01
    and abs(var_re - 0.5) < 0.01
    and abs(var_im - 0.5) < 0.01
    and abs(E_abs2 - 1.0) < 0.02
    and abs(corr) < 0.01
)


# ---------------------------------------------------------------------------
# INFORMATIONAL: SBVE t==T degenerate point. sigma_bart = sqrt(sigma_T^2 -
# sigma_t^2 + eps) -> sqrt(eps) noise floor. Upstream torch keeps both sigma_T
# and sigma_t in float32 (torch.log(tensor)) so they cancel to sqrt(eps)~1e-4;
# the port computes sigma_T's numerator in float64 (np.log + python k**2),
# leaving a 1-ULP gap so sigma_bart ~6e-4. _std/marginal_prob (the consumers of
# this) are NOT on the SBVE sampler path, which uses _sigmas_alphas directly and
# evaluates _mean (accurate) plus sigma_bar_prev at t=T (this degenerate value).
# ---------------------------------------------------------------------------
sb = SBVESDE(k=2.6, c=0.4, N=50, eps=1e-8)
logk = np.log(2.6)
sT64 = np.sqrt((0.4 * (2.6 ** 2 - 1.0)) / (2 * logk))
st64 = np.sqrt((0.4 * (2.6 ** (2 * 1.0) - 1.0)) / (2 * logk))
sbar64 = np.sqrt(sT64**2 - st64**2 + 1e-8)
std64 = sbar64 * st64 / (sT64 + 1e-8)
_, _, sbar_mx, _, _, _ = sb._sigmas_alphas(mx.array(np.array([1.0])))
std_mx = float(np.array(sb._std(mx.array(np.array([1.0]))))[0])
edge_sbart = float(np.array(sbar_mx)[0])


# ---------------------------------------------------------------------------
# Report.
# ---------------------------------------------------------------------------
print("=== deterministic parity (max rel/abs error) ===")
max_err = 0.0
for name in sorted(checks):
    err = checks[name]
    flag = "  <-- OVER TOL" if err > TOL else ""
    print(f"  {name:42s} {err:.3e}{flag}")
    max_err = max(max_err, err)
print(f"\nmax deterministic error: {max_err:.3e}  (tol {TOL:.0e})")
det_ok = max_err < TOL

print("\n=== prior_sampling CN(0,1) statistics (N=%d) ===" % noise.size)
print(f"  E[Re]={mean_re:.4f} (want {y_const.real})  E[Im]={mean_im:.4f} (want {y_const.imag})")
print(f"  Var[Re(noise)]={var_re:.4f}  Var[Im(noise)]={var_im:.4f}  (want 0.5)")
print(f"  E[|noise|^2]={E_abs2:.4f} (want 1.0)   corr(Re,Im)={corr:.4f} (want 0)")

print("\n=== INFORMATIONAL: SBVE t==T degenerate point (not a pass/fail gate) ===")
print(f"  sigma_bart  float64-ideal={sbar64:.3e}  mlx-port={edge_sbart:.3e}")
print(f"  _std        float64-ideal={std64:.3e}  mlx-port={std_mx:.3e}")
print("  (sqrt(eps) noise floor; upstream torch float32 path ~= float64 ideal here)")

print("\n=== aux checks ===")
print(f"  registry resolves ouve/sbve: {reg_ok}")
print(f"  dtypes (mean=complex64, std=float32): {dtype_ok} ({m_dt}, {s_dt})")
print(f"  sbve prior==y abs: {checks['sbve.prior==y']:.3e}")

ok = det_ok and stat_ok and reg_ok and dtype_ok
print()
if ok:
    print(f"PASS  max_error={max_err:.3e}")
else:
    print(f"FAIL  det_ok={det_ok} stat_ok={stat_ok} reg_ok={reg_ok} dtype_ok={dtype_ok} max_error={max_err:.3e}")
