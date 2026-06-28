"""Independent adversarial verification of sgmse_mlx.sampling.

Re-derives the PC sampler math directly from the upstream PyTorch source
(sgmse/sampling/{predictors,correctors,__init__}.py and sgmse/sdes.py),
using a numpy/complex64 oracle. Noise is injected identically into both the
real MLX code path and the numpy reference so the comparison is deterministic.

Run:
  cd /Users/audio/dev/audio/sgmse-mlx && PYTHONPATH=. .venv/bin/python sgmse_mlx/tests/verify_sampling.py
"""
import math
import numpy as np
import mlx.core as mx

import sgmse_mlx.sampling as sampling


# ---------------------------------------------------------------------------
# Shared dummy SDE parameters (OUVE-style, mirrors sgmse/sdes.py OUVESDE)
# ---------------------------------------------------------------------------
THETA = 1.5
SIGMA_MIN = 0.05
SIGMA_MAX = 0.5
LOGSIG = np.float32(np.log(SIGMA_MAX / SIGMA_MIN))
N_STEPS_SDE = 4          # reverse sampling steps (sde.N)
T_END = 1
EPS = np.float32(3e-2)

# Linear score: a*x + b*y (python-float coeffs so mlx_score_fn returns an mx
# array; x,y are complex so the score is complex). Using np.float32 scalars here
# would make `coef * mx_array` resolve to numpy and return a numpy array.
SCORE_A = 0.7
SCORE_B = -0.3


# ---------------------------------------------------------------------------
# Deterministic noise feeder shared by MLX path and numpy reference.
# ---------------------------------------------------------------------------
class Feeder:
    def __init__(self, arrays):
        self.arrays = arrays
        self.i = 0

    def reset(self):
        self.i = 0

    def next_np(self):
        a = self.arrays[self.i]
        self.i += 1
        return a

    def mlx_callable(self, x):
        # ignores x.shape (all draws are y.shape); returns next noise as mx.array
        return mx.array(self.next_np())


# ---------------------------------------------------------------------------
# MLX dummy SDE consumed by the real sampling code.
# ---------------------------------------------------------------------------
class MlxSDE:
    def __init__(self, feeder):
        self.theta = THETA
        self.sigma_min = SIGMA_MIN
        self.sigma_max = SIGMA_MAX
        self.logsig = float(LOGSIG)
        self.N = N_STEPS_SDE
        self.feeder = feeder

    @property
    def T(self):
        return T_END

    def sde(self, x, y, t):
        drift = self.theta * (y - x)
        sigma = self.sigma_min * (self.sigma_max / self.sigma_min) ** t
        diffusion = sigma * math.sqrt(2 * self.logsig)
        return drift, diffusion

    def _std(self, t):
        sigma_min, theta, logsig = self.sigma_min, self.theta, self.logsig
        return mx.sqrt(
            (sigma_min ** 2 * mx.exp(-2 * theta * t)
             * (mx.exp(2 * (theta + logsig) * t) - 1) * logsig)
            / (theta + logsig)
        )

    def _mean(self, x0, y, t):
        exp_interp = mx.exp(-self.theta * t)[:, None, None, None]
        return exp_interp * x0 + (1 - exp_interp) * y

    def marginal_prob(self, x0, y, t):
        return self._mean(x0, y, t), self._std(t)

    def prior_sampling(self, shape, y):
        std = self._std(mx.ones((y.shape[0],)))
        noise = self.feeder.mlx_callable(y)
        return y + noise * std[:, None, None, None]

    def discretize(self, x, y, t, stepsize):
        drift, diffusion = self.sde(x, y, t)
        f = drift * stepsize
        G = diffusion * mx.sqrt(stepsize)
        return f, G

    def reverse(self, score_model, probability_flow=False):
        sde_fn = self.sde
        discretize_fn = self.discretize
        N = self.N
        T = T_END

        class RSDE:
            def __init__(s):
                s.N = N
                s.probability_flow = probability_flow

            @property
            def T(s):
                return T

            def sde(s, x, y, t):
                sde_drift, sde_diff = sde_fn(x, y, t)
                score = score_model(x, y, t)
                factor = 0.5 if s.probability_flow else 1.0
                score_drift = -sde_diff[:, None, None, None] ** 2 * score * factor
                diffusion = mx.zeros_like(sde_diff) if s.probability_flow else sde_diff
                return sde_drift + score_drift, diffusion

            def discretize(s, x, y, t, stepsize):
                f, G = discretize_fn(x, y, t, stepsize)
                factor = 0.5 if s.probability_flow else 1.0
                rev_f = f - G[:, None, None, None] ** 2 * score_model(x, y, t) * factor
                rev_G = mx.zeros_like(G) if s.probability_flow else G
                return rev_f, rev_G

        return RSDE()


def mlx_score_fn(x, y, t):
    return SCORE_A * x + SCORE_B * y


# ---------------------------------------------------------------------------
# Numpy reference (re-derived from upstream source).
# ---------------------------------------------------------------------------
def np_sde(x, y, t):
    drift = THETA * (y - x)
    sigma = SIGMA_MIN * (SIGMA_MAX / SIGMA_MIN) ** t
    diffusion = (sigma * np.sqrt(2 * LOGSIG)).astype(np.float32)
    return drift, diffusion


def np_std(t):
    return np.sqrt(
        (SIGMA_MIN ** 2 * np.exp(-2 * THETA * t)
         * (np.exp(2 * (THETA + LOGSIG) * t) - 1) * LOGSIG)
        / (THETA + LOGSIG)
    ).astype(np.float32)


def np_score(x, y, t):
    return (SCORE_A * x + SCORE_B * y).astype(np.complex64)


def np_reverse_sde(x, y, t, pf):
    sde_drift, sde_diff = np_sde(x, y, t)
    score = np_score(x, y, t)
    factor = 0.5 if pf else 1.0
    score_drift = -sde_diff[:, None, None, None] ** 2 * score * factor
    diffusion = np.zeros_like(sde_diff) if pf else sde_diff
    return (sde_drift + score_drift).astype(np.complex64), diffusion.astype(np.float32)


def np_reverse_discretize(x, y, t, stepsize, pf):
    drift, diffusion = np_sde(x, y, t)
    f = drift * stepsize
    G = (diffusion * np.sqrt(stepsize)).astype(np.float32)
    factor = 0.5 if pf else 1.0
    rev_f = f - G[:, None, None, None] ** 2 * np_score(x, y, t) * factor
    rev_G = np.zeros_like(G) if pf else G
    return rev_f.astype(np.complex64), rev_G.astype(np.float32)


def frob_mean(z):
    flat = z.reshape(z.shape[0], -1)
    return np.mean(np.sqrt(np.sum(np.abs(flat) ** 2, axis=-1)))


def np_em_step(x, y, t, noise):
    dt = -1.0 / N_STEPS_SDE
    drift, diffusion = np_reverse_sde(x, y, t, pf=False)
    x_mean = x + drift * dt
    x = x_mean + diffusion[:, None, None, None] * np.sqrt(-dt) * noise
    return x.astype(np.complex64), x_mean.astype(np.complex64)


def np_rd_step(x, y, t, stepsize, noise):
    f, G = np_reverse_discretize(x, y, t, stepsize, pf=False)
    x_mean = x - f
    x = x_mean + G[:, None, None, None] * noise
    return x.astype(np.complex64), x_mean.astype(np.complex64)


def np_langevin_step(x, y, t, snr, noise):
    grad = np_score(x, y, t)
    grad_norm = frob_mean(grad)
    noise_norm = frob_mean(noise)
    step_size = (snr * noise_norm / grad_norm) ** 2 * 2
    x_mean = x + step_size * grad
    x = x_mean + noise * np.sqrt(step_size * 2)
    return x.astype(np.complex64), x_mean.astype(np.complex64)


def np_ald_step(x, y, t, snr, std, noise):
    grad = np_score(x, y, t)
    step_size = (snr * std) ** 2 * 2
    x_mean = x + step_size[:, None, None, None] * grad
    x = x_mean + noise * np.sqrt(step_size * 2)[:, None, None, None]
    return x.astype(np.complex64), x_mean.astype(np.complex64)


def np_pc_sampler(y, predictor, corrector, snr, n_steps, denoise, feeder):
    feeder.reset()
    std0 = np_std(np.ones((y.shape[0],), dtype=np.float32))
    xt = (y + feeder.next_np() * std0[:, None, None, None]).astype(np.complex64)
    timesteps = np.linspace(T_END, EPS, N_STEPS_SDE, dtype=np.float32)
    xt_mean = xt
    for i in range(N_STEPS_SDE):
        t = timesteps[i]
        if i != N_STEPS_SDE - 1:
            stepsize = t - timesteps[i + 1]
        else:
            stepsize = timesteps[-1]
        vec_t = np.ones((y.shape[0],), dtype=np.float32) * t

        # corrector
        if corrector == "langevin":
            xt_mean = xt
            for _ in range(n_steps):
                xt, xt_mean = np_langevin_step(xt, y, vec_t, snr, feeder.next_np())
        elif corrector == "ald":
            std = np_std(vec_t)
            xt_mean = xt
            for _ in range(n_steps):
                xt, xt_mean = np_ald_step(xt, y, vec_t, snr, std, feeder.next_np())
        elif corrector == "none":
            xt_mean = xt
        else:
            raise ValueError(corrector)

        # predictor
        if predictor == "euler_maruyama":
            xt, xt_mean = np_em_step(xt, y, vec_t, feeder.next_np())
        elif predictor == "reverse_diffusion":
            xt, xt_mean = np_rd_step(xt, y, vec_t, stepsize, feeder.next_np())
        elif predictor == "none":
            xt_mean = xt
        else:
            raise ValueError(predictor)

    result = xt_mean if denoise else xt
    eff = 0 if corrector == "none" else n_steps
    nfe = N_STEPS_SDE * (eff + 1)
    return result.astype(np.complex64), nfe


# ---------------------------------------------------------------------------
# Test driver
# ---------------------------------------------------------------------------
def make_noise(rng, shape, count):
    return [(rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
            for _ in range(count)]


def run_case(predictor, corrector, snr, n_steps, denoise, shape, seed):
    rng = np.random.default_rng(seed)
    y = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    # enough noise: prior + N*(n_steps_corr + pred_draws); over-allocate.
    noise = make_noise(rng, shape, 1 + N_STEPS_SDE * (n_steps + 1) + 4)
    feeder = Feeder(noise)

    # --- MLX path (real code, monkeypatched noise) ---
    feeder.reset()
    sampling.complex_randn_like = feeder.mlx_callable
    sde = MlxSDE(feeder)
    pc = sampling.get_pc_sampler(
        predictor, corrector, sde, mlx_score_fn, mx.array(y),
        snr=snr, corrector_steps=n_steps, denoise=denoise,
    )
    mlx_sample, mlx_nfe = pc()
    mlx_sample = np.array(mlx_sample)

    # --- numpy reference ---
    ref_sample, ref_nfe = np_pc_sampler(y, predictor, corrector, snr, n_steps, denoise, feeder)

    err = float(np.max(np.abs(mlx_sample - ref_sample)))
    nfe_ok = (mlx_nfe == ref_nfe)
    return err, mlx_nfe, ref_nfe, nfe_ok


def main():
    mx.random.seed(0)
    print("=== sgmse_mlx.sampling independent verification ===")
    orig_randn = sampling.complex_randn_like

    tol = 1e-4
    max_err = 0.0
    failures = []

    # --- 1. complex_randn_like distribution (parity-critical CN(0,1)) ---
    z = np.array(orig_randn(mx.zeros((200000,)) + 0j))
    e_abs2 = float(np.mean(np.abs(z) ** 2))
    var_re = float(np.var(z.real))
    var_im = float(np.var(z.imag))
    mean_abs = float(np.abs(np.mean(z)))
    print(f"[dist] E|z|^2={e_abs2:.4f} (want ~1.0)  "
          f"var_re={var_re:.4f} var_im={var_im:.4f} (want ~0.5)  |mean|={mean_abs:.4f}")
    if not (abs(e_abs2 - 1.0) < 0.02 and abs(var_re - 0.5) < 0.02
            and abs(var_im - 0.5) < 0.02 and mean_abs < 0.02):
        failures.append("complex_randn_like is not CN(0,1)")

    # --- 2. _frob_norm vs numpy torch.norm equivalent ---
    rng = np.random.default_rng(7)
    a = (rng.standard_normal((3, 1, 5, 4)) + 1j * rng.standard_normal((3, 1, 5, 4))).astype(np.complex64)
    fn_mlx = float(np.array(sampling._frob_norm(mx.array(a))))
    fn_ref = float(frob_mean(a))
    fn_err = abs(fn_mlx - fn_ref)
    print(f"[frob] mlx={fn_mlx:.6f} ref={fn_ref:.6f} err={fn_err:.2e}")
    if fn_err > 1e-4:
        failures.append(f"_frob_norm mismatch {fn_err:.2e}")

    # --- 3. full PC sampler parity across combos ---
    shape = (2, 1, 4, 3)
    cases = [
        ("reverse_diffusion", "langevin", 0.1, 2, True),
        ("euler_maruyama", "ald", 0.15, 2, True),
        ("reverse_diffusion", "none", 0.1, 1, True),
        ("none", "langevin", 0.1, 3, True),
        ("euler_maruyama", "none", 0.1, 1, True),
        ("reverse_diffusion", "langevin", 0.1, 1, False),  # denoise=False
        ("euler_maruyama", "ald", 0.2, 1, False),
        ("none", "none", 0.1, 1, True),
    ]
    for k, (pred, corr, snr, ns, den) in enumerate(cases):
        err, mlx_nfe, ref_nfe, nfe_ok = run_case(pred, corr, snr, ns, den, shape, seed=100 + k)
        max_err = max(max_err, err)
        status = "ok" if (err <= tol and nfe_ok) else "BAD"
        print(f"[pc {status}] {pred:>17}+{corr:<9} snr={snr} ns={ns} denoise={den} "
              f"err={err:.3e} nfe mlx={mlx_nfe} ref={ref_nfe}")
        if err > tol:
            failures.append(f"{pred}+{corr}(ns={ns},denoise={den}) err={err:.3e}")
        if not nfe_ok:
            failures.append(f"{pred}+{corr} nfe {mlx_nfe}!={ref_nfe}")

    # --- 4. probability_flow=True: documents divergence from upstream ---
    # Upstream Predictor ignores probability_flow (always reverse(score_fn) -> pf=False).
    # MLX Predictor forwards probability_flow into reverse(). Show the numeric gap.
    rng = np.random.default_rng(999)
    sh = (2, 1, 3, 2)
    y = (rng.standard_normal(sh) + 1j * rng.standard_normal(sh)).astype(np.complex64)
    x = (rng.standard_normal(sh) + 1j * rng.standard_normal(sh)).astype(np.complex64)
    znoise = (rng.standard_normal(sh) + 1j * rng.standard_normal(sh)).astype(np.complex64)
    feeder = Feeder([znoise])
    sampling.complex_randn_like = feeder.mlx_callable
    sde = MlxSDE(feeder)
    pred_pf = sampling.PredictorRegistry.get_by_name("euler_maruyama")(
        sde, mlx_score_fn, probability_flow=True)
    feeder.reset()
    xpf, xpf_mean = pred_pf.update_fn(mx.array(x), mx.array(y), mx.ones((sh[0],)) * np.float32(0.5))
    xpf_mean = np.array(xpf_mean)
    # upstream-faithful (pf=False) reference x_mean for an EM step:
    dt = -1.0 / N_STEPS_SDE
    drift_false, _ = np_reverse_sde(x, y, np.ones((sh[0],), np.float32) * np.float32(0.5), pf=False)
    xmean_false = (x + drift_false * dt).astype(np.complex64)
    drift_true, _ = np_reverse_sde(x, y, np.ones((sh[0],), np.float32) * np.float32(0.5), pf=True)
    xmean_true = (x + drift_true * dt).astype(np.complex64)
    gap_vs_upstream = float(np.max(np.abs(xpf_mean - xmean_false)))
    match_pf_true = float(np.max(np.abs(xpf_mean - xmean_true)))
    print(f"[pf] MLX(pf=True) vs upstream-faithful(pf=False) gap={gap_vs_upstream:.3e}; "
          f"MLX vs pf=True ref={match_pf_true:.3e}")

    sampling.complex_randn_like = orig_randn  # restore

    print("-" * 60)
    print(f"max_err (default-path cases) = {max_err:.3e}  tol={tol:.0e}")
    if failures:
        print("FAIL")
        for f in failures:
            print("  -", f)
    else:
        print("PASS")
    return failures


if __name__ == "__main__":
    fails = main()
    raise SystemExit(1 if fails else 0)
