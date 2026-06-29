# Adapted from sgmse/sampling (predictors.py, correctors.py, __init__.py).
# Inference-only MLX port of the Predictor-Corrector sampler.
"""Predictors, correctors, and the PC sampler for MLX."""
import abc
import math

import mlx.core as mx

from sgmse_mlx.util import Registry


__all__ = [
    "PredictorRegistry", "CorrectorRegistry", "Predictor", "Corrector",
    "get_pc_sampler", "get_sb_sampler",
]


PredictorRegistry = Registry("Predictor")
CorrectorRegistry = Registry("Corrector")


def complex_randn_like(x):
    """Standard complex normal CN(0,1) with the shape of ``x`` (matches torch.randn_like on a complex tensor)."""
    shape = x.shape
    return mx.sqrt(mx.array(0.5)) * (mx.random.normal(shape) + 1j * mx.random.normal(shape))


def _frob_norm(z):
    """Per-batch Frobenius norm averaged over the batch.

    Matches ``torch.norm(z.reshape(z.shape[0], -1), dim=-1).mean()`` for complex tensors.
    """
    flat = z.reshape(z.shape[0], -1)
    per_batch = mx.sqrt(mx.sum(mx.abs(flat) ** 2, axis=-1))
    return mx.mean(per_batch)


class Predictor(abc.ABC):
    """The abstract class for a predictor algorithm."""

    def __init__(self, sde, score_fn, probability_flow=False):
        self.sde = sde
        # Upstream Predictor always builds the reverse SDE (probability_flow is
        # stored but not used in the PC path); see sgmse/sampling/predictors.py:18.
        self.rsde = sde.reverse(score_fn)
        self.score_fn = score_fn
        self.probability_flow = probability_flow

    @abc.abstractmethod
    def update_fn(self, x, y, t, stepsize):
        """One update of the predictor, returning ``(x, x_mean)``."""
        pass


@PredictorRegistry.register("euler_maruyama")
class EulerMaruyamaPredictor(Predictor):
    def _step(self, x, y, t, noise):
        dt = -1.0 / self.rsde.N
        f, g = self.rsde.sde(x, y, t)
        x_mean = x + f * dt
        x = x_mean + g[:, None, None, None] * math.sqrt(-dt) * noise
        return x, x_mean

    def update_fn(self, x, y, t, stepsize=None):
        return self._step(x, y, t, complex_randn_like(x))


@PredictorRegistry.register("reverse_diffusion")
class ReverseDiffusionPredictor(Predictor):
    def _step(self, x, y, t, stepsize, noise):
        f, g = self.rsde.discretize(x, y, t, stepsize)
        x_mean = x - f
        x = x_mean + g[:, None, None, None] * noise
        return x, x_mean

    def update_fn(self, x, y, t, stepsize):
        return self._step(x, y, t, stepsize, complex_randn_like(x))


@PredictorRegistry.register("none")
class NonePredictor(Predictor):
    """An empty predictor that does nothing."""

    def __init__(self, *args, **kwargs):
        pass

    def update_fn(self, x, y, t, stepsize=None):
        return x, x


class Corrector(abc.ABC):
    """The abstract class for a corrector algorithm."""

    def __init__(self, sde, score_fn, snr, n_steps):
        self.rsde = sde.reverse(score_fn)
        self.score_fn = score_fn
        self.snr = snr
        self.n_steps = n_steps

    @abc.abstractmethod
    def update_fn(self, x, y, t):
        """``n_steps`` corrector updates, returning ``(x, x_mean)``."""
        pass


@CorrectorRegistry.register("langevin")
class LangevinCorrector(Corrector):
    def _step(self, x, y, t, noise):
        grad = self.score_fn(x, y, t)
        grad_norm = _frob_norm(grad)
        noise_norm = _frob_norm(noise)
        step_size = (self.snr * noise_norm / grad_norm) ** 2 * 2
        x_mean = x + step_size * grad
        x = x_mean + noise * mx.sqrt(step_size * 2)
        return x, x_mean

    def update_fn(self, x, y, t):
        x_mean = x
        for _ in range(self.n_steps):
            x, x_mean = self._step(x, y, t, complex_randn_like(x))
        return x, x_mean


@CorrectorRegistry.register("ald")
class AnnealedLangevinDynamics(Corrector):
    """The original annealed Langevin dynamics corrector in NCSN/NCSNv2."""

    def __init__(self, sde, score_fn, snr, n_steps):
        super().__init__(sde, score_fn, snr, n_steps)
        self.sde = sde

    def _step(self, x, y, t, std, noise):
        grad = self.score_fn(x, y, t)
        step_size = (self.snr * std) ** 2 * 2
        x_mean = x + step_size[:, None, None, None] * grad
        x = x_mean + noise * mx.sqrt(step_size * 2)[:, None, None, None]
        return x, x_mean

    def update_fn(self, x, y, t):
        std = self.sde.marginal_prob(x, y, t)[1]
        x_mean = x
        for _ in range(self.n_steps):
            x, x_mean = self._step(x, y, t, std, complex_randn_like(x))
        return x, x_mean


@CorrectorRegistry.register("none")
class NoneCorrector(Corrector):
    """An empty corrector that does nothing."""

    def __init__(self, *args, **kwargs):
        self.snr = 0
        self.n_steps = 0

    def update_fn(self, x, y, t):
        return x, x


def get_pc_sampler(
    predictor_name, corrector_name, sde, score_fn, y,
    denoise=True, eps=3e-2, snr=0.1, corrector_steps=1, probability_flow=False,
):
    """Create a Predictor-Corrector (PC) sampler.

    Argument order mirrors ``sgmse/sampling/__init__.py:get_pc_sampler``.
    Returns a callable ``pc_sampler() -> (sample, nfe)``.
    """
    predictor_cls = PredictorRegistry.get_by_name(predictor_name)
    corrector_cls = CorrectorRegistry.get_by_name(corrector_name)
    predictor = predictor_cls(sde, score_fn, probability_flow=probability_flow)
    corrector = corrector_cls(sde, score_fn, snr=snr, n_steps=corrector_steps)

    def pc_sampler():
        xt = sde.prior_sampling(y.shape, y)
        timesteps = mx.linspace(sde.T, eps, sde.N)
        for i in range(sde.N):
            t = timesteps[i]
            if i != sde.N - 1:
                stepsize = t - timesteps[i + 1]
            else:
                stepsize = timesteps[-1]  # from eps to 0
            vec_t = mx.ones(y.shape[0]) * t
            xt, xt_mean = corrector.update_fn(xt, y, vec_t)
            xt, xt_mean = predictor.update_fn(xt, y, vec_t, stepsize)
            mx.eval(xt, xt_mean)  # materialize per step to bound the graph/memory
        x_result = xt_mean if denoise else xt
        ns = sde.N * (corrector.n_steps + 1)
        return x_result, ns

    return pc_sampler


def get_sb_sampler(sde, model, y, eps=1e-4, sampler_type="ode"):
    """Schrödinger-Bridge sampler (ported from sgmse/sampling/__init__.py:145-249).

    ``model(xt, y, time)`` returns the data-prediction estimate. The 'ode' path
    (SBVESDE default) is deterministic; 'sde' adds CN(0,1) noise per step.
    Returns ``(sample, nfe)`` where nfe == sde.N model evaluations.
    """
    def _b(v):
        return v[:, None, None, None]

    def sde_sampler():
        xt = y[:, [0], :, :]
        time_steps = mx.linspace(sde.T, eps, sde.N + 1)
        sigma_prev, _, _, alpha_prev, _, _ = sde._sigmas_alphas(time_steps[0] * mx.ones(xt.shape[0]))
        for i in range(1, sde.N + 1):
            time = time_steps[i] * mx.ones(xt.shape[0])
            sigma_t, _, _, alpha_t, _, _ = sde._sigmas_alphas(time)
            current_estimate = model(xt, y, time)
            weight_prev = alpha_t * sigma_t ** 2 / (alpha_prev * sigma_prev ** 2 + sde.eps)
            tmp = 1 - sigma_t ** 2 / (sigma_prev ** 2 + sde.eps)
            weight_estimate = alpha_t * tmp
            weight_z = alpha_t * sigma_t * mx.sqrt(tmp)
            z_norm = complex_randn_like(xt)
            wz = 0.0 if i == sde.N else _b(weight_z)
            xt = _b(weight_prev) * xt + _b(weight_estimate) * current_estimate + wz * z_norm
            mx.eval(xt)  # materialize per step to bound the graph/memory
            alpha_prev, sigma_prev = alpha_t, sigma_t
        return xt, sde.N

    def ode_sampler():
        xt = y
        time_steps = mx.linspace(sde.T, eps, sde.N + 1)
        sigma_prev, _, sigma_bar_prev, alpha_prev, _, _ = sde._sigmas_alphas(time_steps[0] * mx.ones(xt.shape[0]))
        for i in range(1, sde.N + 1):
            time = time_steps[i] * mx.ones(xt.shape[0])
            sigma_t, sigma_T, sigma_bart, alpha_t, alpha_T, _ = sde._sigmas_alphas(time)
            current_estimate = model(xt, y, time)
            weight_prev = alpha_t * sigma_t * sigma_bart / (alpha_prev * sigma_prev * sigma_bar_prev + sde.eps)
            weight_estimate = (
                alpha_t / (sigma_T ** 2 + sde.eps)
                * (sigma_bart ** 2 - sigma_bar_prev * sigma_t * sigma_bart / (sigma_prev + sde.eps))
            )
            weight_prior_mean = (
                alpha_t / (alpha_T * sigma_T ** 2 + sde.eps)
                * (sigma_t ** 2 - sigma_prev * sigma_t * sigma_bart / (sigma_bar_prev + sde.eps))
            )
            xt = _b(weight_prev) * xt + _b(weight_estimate) * current_estimate + _b(weight_prior_mean) * y
            mx.eval(xt)  # materialize per step to bound the graph/memory
            alpha_prev, sigma_prev, sigma_bar_prev = alpha_t, sigma_t, sigma_bart
        return xt, sde.N

    if sampler_type == "sde":
        return sde_sampler
    elif sampler_type == "ode":
        return ode_sampler
    raise ValueError("Invalid sampler_type. Choose 'ode' or 'sde'.")
