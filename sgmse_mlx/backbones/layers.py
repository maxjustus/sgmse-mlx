"""NCSN++ building blocks ported to Apple MLX (inference only, channels-last).

Mirrors the upstream torch modules in ``sgmse/backbones/ncsnpp_utils`` so that
mx tree-flattened parameter names match torch ``named_parameters()`` names
(e.g. ``Conv_0.weight``, ``GroupNorm_0.weight``, ``NIN_0.W``). Every block runs
in NHWC; the torch originals run in NCHW.

torch -> mlx weight rule (applied by the checkpoint/test copier): a 4D conv
weight ``(O, I, kH, kW)`` becomes ``(O, kH, kW, I)`` via ``transpose(0, 2, 3, 1)``;
all other parameters are copied unchanged.
"""
import math

import mlx.core as mx
import mlx.nn as nn


def get_act(config):
    """Activation lookup, matching ``layers.get_act``."""
    if config == "elu":
        return nn.ELU()
    elif config == "relu":
        return nn.ReLU()
    elif config == "lrelu":
        return nn.LeakyReLU(negative_slope=0.2)
    elif config == "swish":
        return nn.SiLU()
    else:
        raise NotImplementedError("activation function does not exist!")


def ddpm_conv1x1(in_planes, out_planes, stride=1, bias=True, init_scale=1.0, padding=0):
    """1x1 convolution (NHWC). ``init_scale`` is unused at inference (weights copied)."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride,
                     padding=padding, bias=bias)


def ddpm_conv3x3(in_planes, out_planes, stride=1, bias=True, dilation=1,
                 init_scale=1.0, padding=1):
    """3x3 convolution (NHWC)."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=padding, dilation=dilation, bias=bias)


def group_norm(num_groups, num_channels, eps=1e-6):
    """GroupNorm matching upstream usage (eps=1e-6 in every NCSN++ block).

    ``pytorch_compatible=True`` makes MLX GroupNorm match torch on NCHW<->NHWC.
    """
    return nn.GroupNorm(num_groups, num_channels, eps=eps, pytorch_compatible=True)


class GaussianFourierProjection(nn.Module):
    """Gaussian Fourier embeddings for noise levels (layerspp)."""

    def __init__(self, embedding_size=256, scale=1.0):
        super().__init__()
        self.W = mx.random.normal((embedding_size,)) * scale

    def __call__(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * math.pi
        return mx.concatenate([mx.sin(x_proj), mx.cos(x_proj)], axis=-1)


class NIN(nn.Module):
    """1x1 "network-in-network" linear map over channels (layers.NIN).

    torch permutes NCHW->NHWC, contracts ``x @ W + b`` over channels, permutes
    back. In NHWC there is no permute: the input already has channels last.
    """

    def __init__(self, in_dim, num_units, init_scale=0.1):
        super().__init__()
        self.W = mx.zeros((in_dim, num_units))
        self.b = mx.zeros((num_units,))

    def __call__(self, x):
        return x @ self.W + self.b


# ---------------------------------------------------------------------------
# FIR / naive up- and down-sampling (up_or_down_sampling.py)
# ---------------------------------------------------------------------------
def _setup_kernel(k):
    """Normalize a separable FIR kernel into a 2D kernel summing to 1."""
    k = mx.array(k, dtype=mx.float32)
    if k.ndim == 1:
        k = k[:, None] * k[None, :]
    return k / k.sum()


def upfirdn2d(x, kernel, up=1, down=1, pad=(0, 0)):
    """Upsample, FIR-filter, downsample (NHWC port of op/upfirdn2d_native.py).

    ``x`` is ``(N, H, W, C)``; ``kernel`` is a 2D array; ``up``/``down`` are the
    integer factors; ``pad`` is the symmetric ``(lo, hi)`` pad applied on both
    spatial axes (matching ``upfirdn2d(input, kernel, up, down, pad)``).
    """
    N, in_h, in_w, channel = x.shape
    pad_lo, pad_hi = pad
    kernel_h, kernel_w = kernel.shape

    # Fold channels into the batch so the FIR conv is single-channel (minor=1).
    out = x.transpose(0, 3, 1, 2).reshape(-1, in_h, in_w, 1)

    # Upsample: insert (up-1) zeros after each sample along H and W.
    out = out.reshape(-1, in_h, 1, in_w, 1, 1)
    out = mx.pad(out, [(0, 0), (0, 0), (0, up - 1), (0, 0), (0, up - 1), (0, 0)])
    out = out.reshape(-1, in_h * up, in_w * up, 1)

    # Zero-pad (positive) then crop (negative) on both spatial axes.
    out = mx.pad(out, [(0, 0),
                       (max(pad_lo, 0), max(pad_hi, 0)),
                       (max(pad_lo, 0), max(pad_hi, 0)),
                       (0, 0)])
    out = out[:,
              max(-pad_lo, 0): out.shape[1] - max(-pad_hi, 0),
              max(-pad_lo, 0): out.shape[2] - max(-pad_hi, 0),
              :]

    # FIR convolution (conv with flipped kernel == convolution).
    w = kernel[::-1, ::-1].reshape(1, kernel_h, kernel_w, 1)
    out = mx.conv2d(out, w, stride=1, padding=0)

    # Downsample by striding.
    out = out[:, ::down, ::down, :]

    oh, ow = out.shape[1], out.shape[2]
    return out.reshape(N, channel, oh, ow).transpose(0, 2, 3, 1)


def upsample_2d(x, k=None, factor=2, gain=1):
    """FIR upsample by ``factor`` (NHWC)."""
    if k is None:
        k = [1] * factor
    k = _setup_kernel(k) * (gain * (factor ** 2))
    p = k.shape[0] - factor
    return upfirdn2d(x, k, up=factor, pad=((p + 1) // 2 + factor - 1, p // 2))


def downsample_2d(x, k=None, factor=2, gain=1):
    """FIR downsample by ``factor`` (NHWC)."""
    if k is None:
        k = [1] * factor
    k = _setup_kernel(k) * gain
    p = k.shape[0] - factor
    return upfirdn2d(x, k, down=factor, pad=((p + 1) // 2, p // 2))


def naive_upsample_2d(x, factor=2):
    """Nearest-neighbour upsample by repetition (NHWC)."""
    N, H, W, C = x.shape
    x = x.reshape(N, H, 1, W, 1, C)
    x = mx.broadcast_to(x, (N, H, factor, W, factor, C))
    return x.reshape(N, H * factor, W * factor, C)


def naive_downsample_2d(x, factor=2):
    """Average-pool downsample by ``factor`` (NHWC)."""
    N, H, W, C = x.shape
    x = x.reshape(N, H // factor, factor, W // factor, factor, C)
    return x.mean(axis=(2, 4))


class Upsample(nn.Module):
    """Upsampling layer (layerspp.Upsample), with_conv unused by default NCSN++."""

    def __init__(self, in_ch=None, out_ch=None, with_conv=False, fir=False,
                 fir_kernel=(1, 3, 3, 1)):
        super().__init__()
        assert not with_conv, "with_conv Upsample is not used by the biggan NCSN++"
        self.fir = fir
        self.with_conv = with_conv
        self.fir_kernel = fir_kernel
        self.out_ch = out_ch if out_ch else in_ch

    def __call__(self, x):
        if not self.fir:
            return naive_upsample_2d(x, factor=2)
        return upsample_2d(x, self.fir_kernel, factor=2)


class Downsample(nn.Module):
    """Downsampling layer (layerspp.Downsample), with_conv unused by default NCSN++."""

    def __init__(self, in_ch=None, out_ch=None, with_conv=False, fir=False,
                 fir_kernel=(1, 3, 3, 1)):
        super().__init__()
        assert not with_conv, "with_conv Downsample is not used by the biggan NCSN++"
        self.fir = fir
        self.with_conv = with_conv
        self.fir_kernel = fir_kernel
        self.out_ch = out_ch if out_ch else in_ch

    def __call__(self, x):
        if not self.fir:
            return naive_downsample_2d(x, factor=2)
        return downsample_2d(x, self.fir_kernel, factor=2)


class AttnBlockpp(nn.Module):
    """Channel-wise self-attention (layerspp.AttnBlockpp), NHWC."""

    def __init__(self, channels, skip_rescale=False, init_scale=0.0):
        super().__init__()
        self.GroupNorm_0 = group_norm(min(channels // 4, 32), channels, eps=1e-6)
        self.NIN_0 = NIN(channels, channels)
        self.NIN_1 = NIN(channels, channels)
        self.NIN_2 = NIN(channels, channels)
        self.NIN_3 = NIN(channels, channels, init_scale=init_scale)
        self.skip_rescale = skip_rescale

    def __call__(self, x):
        B, H, W, C = x.shape
        h = self.GroupNorm_0(x)
        q = self.NIN_0(h)
        k = self.NIN_1(h)
        v = self.NIN_2(h)

        w = mx.einsum("bhwc,bijc->bhwij", q, k) * (int(C) ** (-0.5))
        w = w.reshape(B, H, W, H * W)
        w = mx.softmax(w, axis=-1)
        w = w.reshape(B, H, W, H, W)
        h = mx.einsum("bhwij,bijc->bhwc", w, v)
        h = self.NIN_3(h)
        if not self.skip_rescale:
            return x + h
        return (x + h) / math.sqrt(2.0)


class ResnetBlockBigGANpp(nn.Module):
    """BigGAN-style residual block (layerspp.ResnetBlockBigGANpp), NHWC."""

    def __init__(self, act, in_ch, out_ch=None, temb_dim=None, up=False, down=False,
                 dropout=0.1, fir=False, fir_kernel=(1, 3, 3, 1),
                 skip_rescale=True, init_scale=0.0):
        super().__init__()
        out_ch = out_ch if out_ch else in_ch
        self.GroupNorm_0 = group_norm(min(in_ch // 4, 32), in_ch, eps=1e-6)
        self.up = up
        self.down = down
        self.fir = fir
        self.fir_kernel = fir_kernel

        self.Conv_0 = ddpm_conv3x3(in_ch, out_ch)
        if temb_dim is not None:
            self.Dense_0 = nn.Linear(temb_dim, out_ch)

        self.GroupNorm_1 = group_norm(min(out_ch // 4, 32), out_ch, eps=1e-6)
        self.Dropout_0 = nn.Dropout(dropout)
        self.Conv_1 = ddpm_conv3x3(out_ch, out_ch, init_scale=init_scale)
        if in_ch != out_ch or up or down:
            self.Conv_2 = ddpm_conv1x1(in_ch, out_ch)

        self.skip_rescale = skip_rescale
        self.act = act
        self.in_ch = in_ch
        self.out_ch = out_ch

    def __call__(self, x, temb=None):
        h = self.act(self.GroupNorm_0(x))

        if self.up:
            if self.fir:
                h = upsample_2d(h, self.fir_kernel, factor=2)
                x = upsample_2d(x, self.fir_kernel, factor=2)
            else:
                h = naive_upsample_2d(h, factor=2)
                x = naive_upsample_2d(x, factor=2)
        elif self.down:
            if self.fir:
                h = downsample_2d(h, self.fir_kernel, factor=2)
                x = downsample_2d(x, self.fir_kernel, factor=2)
            else:
                h = naive_downsample_2d(h, factor=2)
                x = naive_downsample_2d(x, factor=2)

        h = self.Conv_0(h)
        if temb is not None:
            h = h + self.Dense_0(self.act(temb))[:, None, None, :]
        h = self.act(self.GroupNorm_1(h))
        h = self.Dropout_0(h)
        h = self.Conv_1(h)

        if self.in_ch != self.out_ch or self.up or self.down:
            x = self.Conv_2(x)

        if not self.skip_rescale:
            return x + h
        return (x + h) / math.sqrt(2.0)
