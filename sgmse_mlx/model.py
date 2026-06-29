"""Lightning-free ScoreModel for MLX inference.

Ports the inference-relevant parts of ``sgmse/model.py`` (the score forward,
the STFT/transform wrappers, ``get_pc_sampler`` and ``enhance``) without
PyTorch Lightning, ``torch_ema`` or any training machinery. The EMA weights
are baked into the converted safetensors by ``convert.py``, so this class only
loads weights and runs sampling.
"""
import json

import numpy as np
import mlx.core as mx

from sgmse_mlx import sampling
from sgmse_mlx import stft as stft_ops
from sgmse_mlx.sdes import SDERegistry
from sgmse_mlx.backbones.shared import BackboneRegistry


class ScoreModel:
    def __init__(
        self, backbone, dnn, sde, t_eps, sr, n_fft, hop_length, window,
        spec_factor, spec_abs_exponent, transform_type, normalize, num_frames,
        loss_type="score_matching", network_scaling=None,
        c_in="1", c_out="1", c_skip="0", sigma_data=0.1, compile=True,
    ):
        self.backbone = backbone
        self.dnn = dnn
        # The backbone is called N*(corrector_steps+1) times per enhance with
        # fixed shapes, so mx.compile's trace cost is amortized. Inference-only
        # (weights are constant), so the compiled graph is numerically equivalent.
        self._dnn = mx.compile(dnn) if compile else dnn
        self.sde = sde
        self.t_eps = t_eps
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window_name = window
        self.window = stft_ops.get_window(window, n_fft)
        self.spec_factor = spec_factor
        self.spec_abs_exponent = spec_abs_exponent
        self.transform_type = transform_type
        self.normalize = normalize
        self.num_frames = num_frames
        # ncsnpp_v2 (data-prediction / EDM-style) parameters, unused for 'ncsnpp'.
        self.loss_type = loss_type
        self.network_scaling = network_scaling
        self.c_in = c_in
        self.c_out = c_out
        self.c_skip = c_skip
        self.sigma_data = sigma_data

    @classmethod
    def from_pretrained(cls, name_or_weights, config_path=None, cache_dir=None, compile=True):
        """Load a model.

        - ``from_pretrained("vb-demand")``: resolve a registered model name,
          downloading + converting on first use (cached; see sgmse_mlx.pretrained).
        - ``from_pretrained(weights_path, config_path)``: load explicit artifacts.
        """
        if config_path is None:
            from sgmse_mlx.pretrained import ensure_model
            weights_path, config_path = ensure_model(name_or_weights, cache_dir)
        else:
            weights_path = name_or_weights

        with open(config_path) as f:
            cfg = json.load(f)

        dnn = BackboneRegistry.get_by_name(cfg["backbone"])()
        dnn.load_weights(weights_path, strict=True)
        dnn.eval()

        sde = SDERegistry.get_by_name(cfg["sde"])(**cfg["sde_kwargs"])

        return cls(
            backbone=cfg["backbone"], dnn=dnn, sde=sde,
            t_eps=cfg["t_eps"], sr=cfg["sr"], n_fft=cfg["n_fft"],
            hop_length=cfg["hop_length"], window=cfg["window"],
            spec_factor=cfg["spec_factor"],
            spec_abs_exponent=cfg["spec_abs_exponent"],
            transform_type=cfg["transform_type"], normalize=cfg["normalize"],
            num_frames=cfg["num_frames"],
            loss_type=cfg.get("loss_type", "score_matching"),
            network_scaling=cfg.get("network_scaling"),
            c_in=cfg.get("c_in", "1"), c_out=cfg.get("c_out", "1"),
            c_skip=cfg.get("c_skip", "0"), sigma_data=cfg.get("sigma_data", 0.1),
            compile=compile,
        )

    def __call__(self, x_t, y, t):
        """Score forward, mirroring ``sgmse/model.py:264-310``.

        Callable as ``score_fn(x, y, t)`` the way the PC sampler expects.
        """
        if self.backbone == "ncsnpp_v2":
            F = self._dnn(self._c_in(t) * x_t, self._c_in(t) * y, t)
            if self.network_scaling == "1/sigma":
                std = self.sde._std(t)
                F = F / std[:, None, None, None]
            elif self.network_scaling == "1/t":
                F = F / t[:, None, None, None]

            if self.loss_type == "score_matching":
                return self._c_skip(t) * x_t + self._c_out(t) * F
            elif self.loss_type == "denoiser":
                sigmas = self.sde._std(t)[:, None, None, None]
                return (F - x_t) / sigmas**2
            elif self.loss_type == "data_prediction":
                return self._c_skip(t) * x_t + self._c_out(t) * F
            else:
                raise ValueError(f"Invalid loss type: {self.loss_type}")
        else:
            dnn_input = mx.concatenate([x_t, y], axis=1)
            return -self._dnn(dnn_input, t)

    def _c_in(self, t):
        if self.c_in == "1":
            return 1.0
        elif self.c_in == "edm":
            sigma = self.sde._std(t)
            return (1.0 / mx.sqrt(sigma**2 + self.sigma_data**2))[:, None, None, None]
        else:
            raise ValueError(f"Invalid c_in type: {self.c_in}")

    def _c_out(self, t):
        if self.c_out == "1":
            return 1.0
        elif self.c_out == "sigma":
            return self.sde._std(t)[:, None, None, None]
        elif self.c_out == "1/sigma":
            return 1.0 / self.sde._std(t)[:, None, None, None]
        elif self.c_out == "edm":
            sigma = self.sde._std(t)
            return ((sigma * self.sigma_data) / mx.sqrt(self.sigma_data**2 + sigma**2))[:, None, None, None]
        else:
            raise ValueError(f"Invalid c_out type: {self.c_out}")

    def _c_skip(self, t):
        if self.c_skip == "0":
            return 0.0
        elif self.c_skip == "edm":
            sigma = self.sde._std(t)
            return (self.sigma_data**2 / (sigma**2 + self.sigma_data**2))[:, None, None, None]
        else:
            raise ValueError(f"Invalid c_skip type: {self.c_skip}")

    def _stft(self, sig):
        return stft_ops.stft(sig, self.n_fft, self.hop_length, self.window, center=True)

    def _istft(self, spec, length=None):
        return stft_ops.istft(spec, self.n_fft, self.hop_length, self.window, center=True, length=length)

    def _forward_transform(self, spec):
        return stft_ops.spec_fwd(spec, self.spec_factor, self.spec_abs_exponent, self.transform_type)

    def _backward_transform(self, spec):
        return stft_ops.spec_back(spec, self.spec_factor, self.spec_abs_exponent, self.transform_type)

    def to_audio(self, spec, length=None):
        return self._istft(self._backward_transform(spec), length)

    def get_pc_sampler(self, predictor_name, corrector_name, y, N=None, **kwargs):
        """Mirror ``sgmse/model.py:348-355``: copy the SDE, set N, default eps."""
        N = self.sde.N if N is None else N
        sde = self.sde.copy()
        sde.N = N
        kwargs = {"eps": self.t_eps, **kwargs}
        return sampling.get_pc_sampler(predictor_name, corrector_name, sde=sde, score_fn=self, y=y, **kwargs)

    def get_sb_sampler(self, y, sampler_type="ode", N=None, **kwargs):
        """Mirror ``sgmse/model.py:392-397`` for the Schrödinger-Bridge sampler."""
        sde = self.sde.copy()
        sde.N = self.sde.N if N is None else N
        return sampling.get_sb_sampler(sde, self, y=y, sampler_type=sampler_type, **kwargs)

    def enhance(
        self, y, predictor="reverse_diffusion", corrector="ald",
        N=None, corrector_steps=1, snr=0.5,
    ):
        """One-call enhancement of a noisy waveform.

        Ports ``sgmse/model.py:426-465`` without ``.cuda()`` (MLX uses the
        default Metal device). ``y`` is a 1-D (or mono 2-D) waveform; returns
        the enhanced waveform as a 1-D float32 numpy array.
        """
        y = mx.array(np.asarray(y, dtype=np.float32))
        if y.ndim == 2:
            y = y[0]
        y = y.reshape(1, -1)

        T_orig = y.shape[-1]
        norm_factor = mx.abs(y).max()
        y = y / norm_factor

        Y = self._forward_transform(self._stft(y))[None]  # (1, 1, F, T)
        Y = stft_ops.pad_spec(Y)

        sde_name = self.sde.__class__.__name__
        if sde_name == "OUVESDE":
            sampler = self.get_pc_sampler(
                predictor, corrector, Y, N=N,
                corrector_steps=corrector_steps, snr=snr,
            )
        elif sde_name == "SBVESDE":
            sampler = self.get_sb_sampler(Y, sampler_type=self.sde.sampler_type, N=N)
        else:
            raise ValueError(f"enhance() supports OUVESDE/SBVESDE, got {sde_name}")
        sample, _nfe = sampler()
        x_hat = self.to_audio(sample.squeeze(), T_orig)
        x_hat = x_hat * norm_factor
        return np.array(x_hat).squeeze()
