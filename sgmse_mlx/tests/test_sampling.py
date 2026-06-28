"""Parity test for the MLX PC sampler against a numpy reference of the same loop.

A dummy OUVE-style SDE and a linear score function are implemented twice (MLX and
numpy). An identical pre-generated complex-noise sequence is injected into both
paths (by replacing the module noise sampler and feeding the dummy SDE prior),
so the only differences are float32 rounding.
"""
import math

import numpy as np
import mlx.core as mx

import sgmse_mlx.sampling as sampling


# --- dummy SDE / score constants -------------------------------------------------
THETA = 1.5
SIGMA_MIN = 0.05
SIGMA_MAX = 0.5
LOGSIG = math.log(SIGMA_MAX / SIGMA_MIN)
C1, C2 = -0.7, 0.3          # linear score: C1*x + C2*y
T_END = 1
N = 5
EPS = 3e-2
SNR = 0.15
N_STEPS = 1
SHAPE = (2, 1, 4, 3)        # (B, C, F, T)


class Feeder:
    """Yields pre-generated noise arrays in order; ignores its shape argument."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.i = 0

    def __call__(self, x=None):
        a = self.arrays[self.i]
        self.i += 1
        return a


# --- MLX dummy SDE ---------------------------------------------------------------
def mlx_score(x, y, t):
    return C1 * x + C2 * y


class MlxRSDE:
    def __init__(self, base, score_fn, probability_flow):
        self.base = base
        self.score_fn = score_fn
        self.pf = probability_flow
        self.N = base.N

    def sde(self, x, y, t):
        drift, diffusion = self.base.sde(x, y, t)
        score = self.score_fn(x, y, t)
        coeff = 0.5 if self.pf else 1.0
        score_drift = -diffusion[:, None, None, None] ** 2 * score * coeff
        diffusion = mx.zeros_like(diffusion) if self.pf else diffusion
        return drift + score_drift, diffusion

    def discretize(self, x, y, t, stepsize):
        f, G = self.base.discretize(x, y, t, stepsize)
        coeff = 0.5 if self.pf else 1.0
        rev_f = f - G[:, None, None, None] ** 2 * self.score_fn(x, y, t) * coeff
        rev_G = mx.zeros_like(G) if self.pf else G
        return rev_f, rev_G


class MlxDummySDE:
    def __init__(self, N, noise_fn):
        self.N = N
        self.noise_fn = noise_fn

    @property
    def T(self):
        return T_END

    def sde(self, x, y, t):
        drift = THETA * (y - x)
        sigma = SIGMA_MIN * mx.exp(t * LOGSIG)
        diffusion = sigma * math.sqrt(2 * LOGSIG)
        return drift, diffusion

    def discretize(self, x, y, t, stepsize):
        drift, diffusion = self.sde(x, y, t)
        return drift * stepsize, diffusion * mx.sqrt(stepsize)

    def _std(self, t):
        return mx.sqrt(
            SIGMA_MIN ** 2
            * mx.exp(-2 * THETA * t)
            * (mx.exp(2 * (THETA + LOGSIG) * t) - 1)
            * LOGSIG
            / (THETA + LOGSIG)
        )

    def _mean(self, x, y, t):
        ei = mx.exp(-THETA * t)[:, None, None, None]
        return ei * x + (1 - ei) * y

    def marginal_prob(self, x, y, t):
        return self._mean(x, y, t), self._std(t)

    def prior_sampling(self, shape, y):
        std = self._std(mx.ones(y.shape[0]))
        return y + self.noise_fn(y) * std[:, None, None, None]

    def reverse(self, score_fn, probability_flow=False):
        return MlxRSDE(self, score_fn, probability_flow)


# --- numpy reference of the SAME PC loop -----------------------------------------
def np_score(x, y, t):
    return C1 * x + C2 * y


def np_sde(x, y, t):
    drift = THETA * (y - x)
    sigma = SIGMA_MIN * np.exp(t * LOGSIG)
    diffusion = sigma * math.sqrt(2 * LOGSIG)
    return drift, diffusion


def np_discretize(x, y, t, stepsize):
    drift, diffusion = np_sde(x, y, t)
    return drift * stepsize, diffusion * np.sqrt(stepsize)


def np_std(t):
    return np.sqrt(
        SIGMA_MIN ** 2
        * np.exp(-2 * THETA * t)
        * (np.exp(2 * (THETA + LOGSIG) * t) - 1)
        * LOGSIG
        / (THETA + LOGSIG)
    )


def np_rsde_sde(x, y, t):
    drift, diffusion = np_sde(x, y, t)
    score_drift = -diffusion[:, None, None, None] ** 2 * np_score(x, y, t)
    return drift + score_drift, diffusion


def np_rsde_discretize(x, y, t, stepsize):
    f, G = np_discretize(x, y, t, stepsize)
    return f - G[:, None, None, None] ** 2 * np_score(x, y, t), G


def np_frob(z):
    flat = z.reshape(z.shape[0], -1)
    return np.mean(np.sqrt(np.sum(np.abs(flat) ** 2, axis=-1)))


def np_corrector(name, x, y, t, feeder, n_steps, snr):
    if name == "none":
        return x, x
    x_mean = x
    if name == "langevin":
        for _ in range(n_steps):
            noise = feeder()
            grad = np_score(x, y, t)
            step = (snr * np_frob(noise) / np_frob(grad)) ** 2 * 2
            x_mean = x + step * grad
            x = x_mean + noise * np.sqrt(step * 2)
        return x, x_mean
    if name == "ald":
        std = np_std(t)
        for _ in range(n_steps):
            noise = feeder()
            grad = np_score(x, y, t)
            step = (snr * std) ** 2 * 2
            x_mean = x + step[:, None, None, None] * grad
            x = x_mean + noise * np.sqrt(step * 2)[:, None, None, None]
        return x, x_mean
    raise ValueError(name)


def np_predictor(name, x, y, t, stepsize, feeder, N):
    if name == "none":
        return x, x
    if name == "reverse_diffusion":
        noise = feeder()
        f, G = np_rsde_discretize(x, y, t, stepsize)
        x_mean = x - f
        return x_mean + G[:, None, None, None] * noise, x_mean
    if name == "euler_maruyama":
        noise = feeder()
        dt = -1.0 / N
        f, g = np_rsde_sde(x, y, t)
        x_mean = x + f * dt
        return x_mean + g[:, None, None, None] * math.sqrt(-dt) * noise, x_mean
    raise ValueError(name)


def numpy_pc(predictor_name, corrector_name, y, feeder, n_steps, snr, N, eps, denoise=True):
    B = y.shape[0]
    std = np_std(np.ones(B, dtype=np.float32))
    xt = y + feeder() * std[:, None, None, None]
    timesteps = np.array(mx.linspace(T_END, eps, N)).astype(np.float32)
    for i in range(N):
        t = timesteps[i]
        stepsize = t - timesteps[i + 1] if i != N - 1 else timesteps[-1]
        vec_t = np.ones(B, dtype=np.float32) * t
        xt, xt_mean = np_corrector(corrector_name, xt, y, vec_t, feeder, n_steps, snr)
        xt, xt_mean = np_predictor(predictor_name, xt, y, vec_t, stepsize, feeder, N)
    return xt_mean if denoise else xt


# --- harness ---------------------------------------------------------------------
def make_noise(rng, count, zero=False):
    if zero:
        return [np.zeros(SHAPE, dtype=np.complex64) for _ in range(count)]
    return [
        (rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)).astype(np.complex64)
        for _ in range(count)
    ]


def run_mlx(predictor_name, corrector_name, y_np, base_noise, n_steps, snr, denoise):
    feeder = Feeder([mx.array(b) for b in base_noise])
    sde = MlxDummySDE(N, feeder)
    orig = sampling.complex_randn_like
    sampling.complex_randn_like = feeder
    try:
        sampler = sampling.get_pc_sampler(
            predictor_name, corrector_name, sde, mlx_score, mx.array(y_np),
            snr=snr, corrector_steps=n_steps, eps=EPS, denoise=denoise,
        )
        result, nfe = sampler()
        mx.eval(result)
    finally:
        sampling.complex_randn_like = orig
    return np.array(result), nfe


def check(predictor_name, corrector_name, y_np, zero=False, denoise=True):
    n_steps = N_STEPS
    count = 1 + N * (n_steps + 1)
    rng = np.random.default_rng(1234)
    base = make_noise(rng, count, zero=zero)

    mlx_result, nfe = run_mlx(predictor_name, corrector_name, y_np, base, n_steps, SNR, denoise)
    np_result = numpy_pc(
        predictor_name, corrector_name, y_np, Feeder([b.copy() for b in base]),
        n_steps, SNR, N, EPS, denoise=denoise,
    )

    err = float(np.abs(mlx_result - np_result).max())
    # NoneCorrector forces n_steps=0, so nfe counts only the predictor per step.
    effective_steps = 0 if corrector_name == "none" else n_steps
    expected_nfe = N * (effective_steps + 1)
    assert nfe == expected_nfe, f"nfe {nfe} != {expected_nfe}"
    return err


def main():
    rng = np.random.default_rng(7)
    y_np = (rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)).astype(np.complex64)

    combos = [
        ("reverse_diffusion", "langevin"),
        ("euler_maruyama", "ald"),
        ("reverse_diffusion", "none"),
        ("none", "langevin"),
    ]

    max_err = 0.0
    for p, c in combos:
        err = check(p, c, y_np)
        max_err = max(max_err, err)
        print(f"  {p:18s} + {c:9s} random-noise max err = {err:.3e}")

    # deterministic (zero-noise) path: result must equal x_mean and match numpy.
    det_err = check("reverse_diffusion", "langevin", y_np, zero=True)
    max_err = max(max_err, det_err)
    print(f"  reverse_diffusion + langevin zero-noise  max err = {det_err:.3e}")

    tol = 1e-5
    if max_err < tol:
        print(f"PASS  max numerical error = {max_err:.3e} (tol {tol})")
    else:
        print(f"FAIL  max numerical error = {max_err:.3e} (tol {tol})")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
