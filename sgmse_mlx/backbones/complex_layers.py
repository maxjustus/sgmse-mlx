"""Complex-valued DCUNet building blocks ported to Apple MLX (inference only).

Mirrors the upstream torch modules in ``sgmse/backbones/shared.py`` and
``sgmse/backbones/dcunet.py`` so that flattened MLX parameter names match torch
``named_parameters()`` / ``named_buffers()`` (e.g. ``conv.re_module.weight``,
``norm.re_module.running_mean``, ``embed_layer.0.dense.re.weight``).

Data plumbing convention: complex64 arrays carried channels-first ``(B, C, F, T)``
to mirror torch NCHW. Real-valued convolutions run channels-last (NHWC), so the
conv wrappers transpose to ``(B, F, T, C)`` only around the conv call.

torch -> mlx weight rules (applied by the test/checkpoint copier):
  * Conv2d weight ``(O, I, kH, kW)`` -> ``(O, kH, kW, I)`` = transpose(0, 2, 3, 1).
  * ConvTranspose2d weight ``(I, O, kH, kW)`` -> ``(O, kH, kW, I)`` = transpose(1, 2, 3, 0).
  * Linear / 1D params / BatchNorm running stats copy unchanged.
"""
import math
from functools import partial

import mlx.core as mx
import mlx.nn as nn


def _pair(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x, x)


def _to_nhwc(x):
    """(B, C, F, T) -> (B, F, T, C)."""
    return x.transpose(0, 2, 3, 1)


def _to_nchw(x):
    """(B, F, T, C) -> (B, C, F, T)."""
    return x.transpose(0, 3, 1, 2)


def get_activation(name):
    """Activation class lookup, matching ``dcunet.get_activation`` (returns a class)."""
    if name == "silu":
        return nn.SiLU
    elif name == "relu":
        return nn.ReLU
    elif name == "leaky_relu":
        return nn.LeakyReLU
    else:
        raise NotImplementedError(f"Unknown activation: {name}")


class OnReIm(nn.Module):
    """Apply a real-valued module separately to the real and imaginary parts.

    Mirrors ``shared.OnReIm``: two independent instances ``re_module``/``im_module``
    (so e.g. BatchNorm keeps separate stats for real and imag).
    """

    def __init__(self, module_cls, *args, **kwargs):
        super().__init__()
        self.re_module = module_cls(*args, **kwargs)
        self.im_module = module_cls(*args, **kwargs)

    def __call__(self, x):
        return self.re_module(x.real) + 1j * self.im_module(x.imag)


class ComplexConv2d(nn.Module):
    """Complex Conv2d via complex-multiplication of two real convs (re/im).

    F(a + ib) = (re(a) - im(b)) + i(re(b) + im(a)). Channels-first complex in/out.
    """

    def __init__(self, in_chan, out_chan, kernel_size, stride=1, padding=0,
                 dilation=1, bias=True):
        super().__init__()
        self.re_module = nn.Conv2d(in_chan, out_chan, kernel_size, stride=stride,
                                   padding=padding, dilation=dilation, bias=bias)
        self.im_module = nn.Conv2d(in_chan, out_chan, kernel_size, stride=stride,
                                   padding=padding, dilation=dilation, bias=bias)

    def __call__(self, x):
        xr, xi = _to_nhwc(x.real), _to_nhwc(x.imag)
        out_real = self.re_module(xr) - self.im_module(xi)
        out_imag = self.re_module(xi) + self.im_module(xr)
        return _to_nchw(out_real) + 1j * _to_nchw(out_imag)


class ComplexConvTranspose2d(nn.Module):
    """Complex ConvTranspose2d via complex-multiplication of two real deconvs.

    Constructor positional order matches ``torch.nn.ConvTranspose2d``
    (``..., padding, output_padding, groups, bias, dilation``) so the upstream
    call sites (which pass ``dilation`` by keyword, and the output layer which
    passes the config's dilation positionally into ``output_padding``) land
    identically.

    ``__call__`` accepts ``output_size`` and reproduces torch's dynamic
    ``output_padding = output_size - min_size`` so it matches the decoder forward
    that passes the skip-connection shape.
    """

    def __init__(self, in_chan, out_chan, kernel_size, stride=1, padding=0,
                 output_padding=0, groups=1, bias=True, dilation=1):
        super().__init__()
        assert groups == 1, "only groups=1 supported"
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.output_padding = _pair(output_padding)
        self.dilation = _pair(dilation)
        # nn.ConvTranspose2d only supplies the (O, kH, kW, I) weight/bias; the
        # transpose maths is driven by the config stored above.
        self.re_module = nn.ConvTranspose2d(in_chan, out_chan, kernel_size, bias=bias)
        self.im_module = nn.ConvTranspose2d(in_chan, out_chan, kernel_size, bias=bias)

    def _resolve_output_padding(self, in_hw, output_size):
        if output_size is None:
            return self.output_padding
        out_h, out_w = int(output_size[-2]), int(output_size[-1])
        min_h = ((in_hw[0] - 1) * self.stride[0] - 2 * self.padding[0]
                 + self.dilation[0] * (self.kernel_size[0] - 1) + 1)
        min_w = ((in_hw[1] - 1) * self.stride[1] - 2 * self.padding[1]
                 + self.dilation[1] * (self.kernel_size[1] - 1) + 1)
        return (out_h - min_h, out_w - min_w)

    def _deconv(self, module, x_nhwc, output_padding):
        out = mx.conv_transpose2d(x_nhwc, module.weight, stride=self.stride,
                                  padding=self.padding, dilation=self.dilation,
                                  output_padding=output_padding)
        if "bias" in module:
            out = out + module.bias
        return out

    def __call__(self, x, output_size=None):
        xr, xi = _to_nhwc(x.real), _to_nhwc(x.imag)
        op = self._resolve_output_padding((x.shape[2], x.shape[3]), output_size)
        out_real = self._deconv(self.re_module, xr, op) - self._deconv(self.im_module, xi, op)
        out_imag = self._deconv(self.re_module, xi, op) + self._deconv(self.im_module, xr, op)
        return _to_nchw(out_real) + 1j * _to_nchw(out_imag)


class ComplexLinear(nn.Module):
    """Potentially complex-valued linear layer (``shared.ComplexLinear``)."""

    def __init__(self, input_dim, output_dim, complex_valued):
        super().__init__()
        self.complex_valued = complex_valued
        if complex_valued:
            self.re = nn.Linear(input_dim, output_dim)
            self.im = nn.Linear(input_dim, output_dim)
        else:
            self.lin = nn.Linear(input_dim, output_dim)

    def __call__(self, x):
        if self.complex_valued:
            return (self.re(x.real) - self.im(x.imag)) + 1j * (self.re(x.imag) + self.im(x.real))
        return self.lin(x)


class FeatureMapDense(nn.Module):
    """Linear layer reshaped to a feature map (``shared.FeatureMapDense``)."""

    def __init__(self, input_dim, output_dim, complex_valued=False):
        super().__init__()
        self.dense = ComplexLinear(input_dim, output_dim, complex_valued=complex_valued)

    def __call__(self, x):
        return self.dense(x)[..., None, None]


class GaussianFourierProjection(nn.Module):
    """Gaussian random features for encoding time steps (``shared.GaussianFourierProjection``)."""

    def __init__(self, embed_dim, scale=16, complex_valued=False):
        super().__init__()
        self.complex_valued = complex_valued
        if not complex_valued:
            embed_dim = embed_dim // 2
        self.W = mx.random.normal((embed_dim,)) * scale

    def __call__(self, t):
        t_proj = t[:, None] * self.W[None, :] * 2 * math.pi
        if self.complex_valued:
            return mx.exp(1j * t_proj)
        return mx.concatenate([mx.sin(t_proj), mx.cos(t_proj)], axis=-1)


class DiffusionStepEmbedding(nn.Module):
    """Diffusion-step embedding (``shared.DiffusionStepEmbedding``). Unused by 'gfp'."""

    def __init__(self, embed_dim, complex_valued=False):
        super().__init__()
        self.complex_valued = complex_valued
        if not complex_valued:
            embed_dim = embed_dim // 2
        self.embed_dim = embed_dim

    def __call__(self, t):
        fac = 10 ** (4 * mx.arange(self.embed_dim) / (self.embed_dim - 1))
        inner = t[:, None] * fac[None, :]
        if self.complex_valued:
            return mx.exp(1j * inner)
        return mx.concatenate([mx.sin(inner), mx.cos(inner)], axis=-1)


class BatchNorm(nn.Module):
    """Real BatchNorm2d, inference (eval) only, channels-first ``(B, C, F, T)``.

    Eval-mode normalization uses the stored running statistics:
    ``y = (x - running_mean) / sqrt(running_var + eps) * weight + bias``.
    ``running_mean`` / ``running_var`` are torch buffers; the copier loads them
    from ``named_buffers()``.
    """

    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((num_features,))
        self.bias = mx.zeros((num_features,))
        self.running_mean = mx.zeros((num_features,))
        self.running_var = mx.ones((num_features,))

    def __call__(self, x):
        v = lambda a: a.reshape(1, -1, 1, 1)
        return (x - v(self.running_mean)) / mx.sqrt(v(self.running_var) + self.eps) \
            * v(self.weight) + v(self.bias)


class ComplexBatchNorm(nn.Module):
    """Complex batch norm with 2x2 covariance whitening (``dcunet.ComplexBatchNorm``).

    ``track_running_stats=False`` (the upstream default): batch statistics are
    used even in eval. Per-channel mean over (batch, freq, time) for real & imag,
    a 2x2 covariance (Vrr, Vri, Vii) + eps, its inverse square root, whitening,
    then the affine (Wrr, Wri, Wii, Br, Bi). Channels-first ``(B, C, F, T)``.
    """

    def __init__(self, num_features, eps=1e-5, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.Wrr = mx.ones((num_features,))
            self.Wri = mx.zeros((num_features,))
            self.Wii = mx.ones((num_features,))
            self.Br = mx.zeros((num_features,))
            self.Bi = mx.zeros((num_features,))

    def __call__(self, x):
        xr, xi = x.real, x.imag
        v = lambda a: a.reshape(1, -1, 1, 1)
        redux = (0, 2, 3)

        Mr = mx.mean(xr, axis=redux, keepdims=True)
        Mi = mx.mean(xi, axis=redux, keepdims=True)
        xr = xr - Mr
        xi = xi - Mi

        Vrr = mx.mean(xr * xr, axis=redux, keepdims=True) + self.eps
        Vri = mx.mean(xr * xi, axis=redux, keepdims=True)
        Vii = mx.mean(xi * xi, axis=redux, keepdims=True) + self.eps

        tau = Vrr + Vii
        delta = Vrr * Vii - Vri * Vri
        s = mx.sqrt(delta)
        t = mx.sqrt(tau + 2 * s)
        rst = 1.0 / (s * t)
        Urr = (s + Vii) * rst
        Uii = (s + Vrr) * rst
        Uri = (-Vri) * rst

        if self.affine:
            Wrr, Wri, Wii = v(self.Wrr), v(self.Wri), v(self.Wii)
            Zrr = (Wrr * Urr) + (Wri * Uri)
            Zri = (Wrr * Uri) + (Wri * Uii)
            Zir = (Wri * Urr) + (Wii * Uri)
            Zii = (Wri * Uri) + (Wii * Uii)
        else:
            Zrr, Zri, Zir, Zii = Urr, Uri, Uri, Uii

        yr = (Zrr * xr) + (Zri * xi)
        yi = (Zir * xr) + (Zii * xi)
        if self.affine:
            yr = yr + v(self.Br)
            yi = yi + v(self.Bi)
        return yr + 1j * yi


def _get_norm(norm_type):
    if norm_type == "CbN":
        return ComplexBatchNorm
    elif norm_type == "bN":
        return partial(OnReIm, BatchNorm)
    else:
        raise NotImplementedError(f"Unknown norm type: {norm_type}")


def _build_embed_layer(embed_dim, out_chan, temb_layers, temb_activation):
    """Per-block time-embedding ops (a plain list -> param names ``embed_layer.<i>...``)."""
    ops = []
    for _ in range(max(0, temb_layers - 1)):
        ops += [
            ComplexLinear(embed_dim, embed_dim, complex_valued=True),
            OnReIm(get_activation(temb_activation)),
        ]
    ops += [
        FeatureMapDense(embed_dim, out_chan, complex_valued=True),
        OnReIm(get_activation(temb_activation)),
    ]
    return ops


def _apply_embed(ops, t_embed):
    out = t_embed
    for op in ops:
        out = op(out)
    return out


class DCUNetComplexEncoderBlock(nn.Module):
    """conv -> (+ time embedding) -> norm -> activation (``dcunet.DCUNetComplexEncoderBlock``)."""

    def __init__(self, in_chan, out_chan, kernel_size, stride, padding, dilation,
                 norm_type="bN", activation="leaky_relu", embed_dim=None,
                 complex_time_embedding=False, temb_layers=1, temb_activation="silu"):
        super().__init__()
        self.conv = ComplexConv2d(in_chan, out_chan, kernel_size, stride, padding,
                                  bias=norm_type is None, dilation=dilation)
        self.norm = _get_norm(norm_type)(out_chan)
        self.activation = OnReIm(get_activation(activation))
        self.embed_dim = embed_dim
        if embed_dim is not None:
            self.embed_layer = _build_embed_layer(embed_dim, out_chan, temb_layers, temb_activation)

    def __call__(self, x, t_embed):
        y = self.conv(x)
        if self.embed_dim is not None:
            y = y + _apply_embed(self.embed_layer, t_embed)
        return self.activation(self.norm(y))


class DCUNetComplexDecoderBlock(nn.Module):
    """deconv -> (+ time embedding) -> norm -> activation (``dcunet.DCUNetComplexDecoderBlock``)."""

    def __init__(self, in_chan, out_chan, kernel_size, stride, padding, dilation,
                 output_padding=(0, 0), norm_type="bN", activation="leaky_relu",
                 embed_dim=None, temb_layers=1, temb_activation="silu",
                 complex_time_embedding=False):
        super().__init__()
        self.deconv = ComplexConvTranspose2d(in_chan, out_chan, kernel_size, stride,
                                             padding, output_padding, dilation=dilation,
                                             bias=norm_type is None)
        self.norm = _get_norm(norm_type)(out_chan)
        self.activation = OnReIm(get_activation(activation))
        self.embed_dim = embed_dim
        if embed_dim is not None:
            self.embed_layer = _build_embed_layer(embed_dim, out_chan, temb_layers, temb_activation)

    def __call__(self, x, t_embed, output_size=None):
        y = self.deconv(x, output_size=output_size)
        if self.embed_dim is not None:
            y = y + _apply_embed(self.embed_layer, t_embed)
        return self.activation(self.norm(y))
