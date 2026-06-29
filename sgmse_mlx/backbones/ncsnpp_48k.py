"""NCSN++ 48k backbone ported to Apple MLX (inference only, channels-last).

MLX port of ``sgmse/backbones/ncsnpp_48k.py``. This variant fixes
``progressive='none'`` and ``progressive_input='none'`` (no pyramid up/down,
no combiner) and uses an empty ``attn_resolutions`` by default, so it is a plain
U-Net with a single attention block at the bottleneck.

Like the base ``ncsnpp`` port, the ``all_modules`` list is built in the SAME
construction order as upstream so the MLX tree-flattened parameter names equal
the torch ``named_parameters()`` names and the ``forward`` ``m_idx`` walk lines
up. Everything runs in NHWC; the complex input ``(B, 2, F, T)`` is split into
four real channels laid out as ``(B, F, T, 4)`` and recombined into complex
``(B, 1, F, T)`` on output.

Output ordering matches upstream ncsnpp_48k: ``output_layer`` is applied BEFORE
the ``scale_by_sigma`` division (the opposite of the base ncsnpp), which matters
because ``output_layer`` carries a bias.
"""
import functools

import mlx.core as mx
import mlx.nn as nn

from . import layers
from .shared import BackboneRegistry

ResnetBlockBigGAN = layers.ResnetBlockBigGANpp
AttnBlockpp = layers.AttnBlockpp
GaussianFourierProjection = layers.GaussianFourierProjection
conv3x3 = layers.ddpm_conv3x3
get_act = layers.get_act
group_norm = layers.group_norm


@BackboneRegistry.register("ncsnpp_48k")
class NCSNpp_48k(nn.Module):
    """NCSN++ model, adapted from https://github.com/yang-song/score_sde repository"""

    def __init__(self,
        scale_by_sigma=True,
        nonlinearity="swish",
        nf=128,
        ch_mult=(1, 1, 2, 2, 2, 2, 2),
        num_res_blocks=2,
        attn_resolutions=(),
        resamp_with_conv=True,
        conditional=True,
        fir=True,
        fir_kernel=(1, 3, 3, 1),
        skip_rescale=True,
        resblock_type="biggan",
        progressive="none",
        progressive_input="none",
        progressive_combine="sum",
        init_scale=0.0,
        fourier_scale=16,
        image_size=256,
        embedding_type="fourier",
        dropout=0.0,
        centered=True,
        **unused_kwargs,
    ):
        super().__init__()
        self.act = act = get_act(nonlinearity)

        self.nf = nf
        self.num_res_blocks = num_res_blocks
        self.attn_resolutions = attn_resolutions
        self.num_resolutions = num_resolutions = len(ch_mult)
        self.all_resolutions = all_resolutions = [
            image_size // (2 ** i) for i in range(num_resolutions)
        ]

        self.conditional = conditional
        self.centered = centered
        self.scale_by_sigma = scale_by_sigma

        self.skip_rescale = skip_rescale
        self.resblock_type = resblock_type = resblock_type.lower()
        self.progressive = progressive = progressive.lower()
        self.progressive_input = progressive_input = progressive_input.lower()
        self.embedding_type = embedding_type = embedding_type.lower()
        assert progressive == "none"
        assert progressive_input == "none"
        assert embedding_type in ["fourier", "positional"]

        num_channels = 4  # x.real, x.imag, y.real, y.imag
        self.output_layer = nn.Conv2d(num_channels, 2, 1)

        modules = []
        # timestep/noise_level embedding
        if embedding_type == "fourier":
            modules.append(GaussianFourierProjection(
                embedding_size=nf, scale=fourier_scale
            ))
            embed_dim = 2 * nf
        elif embedding_type == "positional":
            embed_dim = nf
        else:
            raise ValueError(f"embedding type {embedding_type} unknown.")

        if conditional:
            modules.append(nn.Linear(embed_dim, nf * 4))
            modules.append(nn.Linear(nf * 4, nf * 4))

        AttnBlock = functools.partial(AttnBlockpp,
            init_scale=init_scale, skip_rescale=skip_rescale)

        if resblock_type == "biggan":
            ResnetBlock = functools.partial(ResnetBlockBigGAN, act=act,
                dropout=dropout, fir=fir, fir_kernel=fir_kernel,
                init_scale=init_scale, skip_rescale=skip_rescale, temb_dim=nf * 4)
        else:
            raise ValueError(f"resblock type {resblock_type} unrecognized.")

        # Downsampling block
        channels = num_channels
        modules.append(conv3x3(channels, nf))
        hs_c = [nf]

        in_ch = nf
        for i_level in range(num_resolutions):
            # Residual blocks for this resolution
            for i_block in range(num_res_blocks):
                out_ch = nf * ch_mult[i_level]
                modules.append(ResnetBlock(in_ch=in_ch, out_ch=out_ch))
                in_ch = out_ch

                if all_resolutions[i_level] in attn_resolutions:
                    modules.append(AttnBlock(channels=in_ch))
                hs_c.append(in_ch)

            if i_level != num_resolutions - 1:
                modules.append(ResnetBlock(down=True, in_ch=in_ch))
                hs_c.append(in_ch)

        in_ch = hs_c[-1]
        modules.append(ResnetBlock(in_ch=in_ch))
        modules.append(AttnBlock(channels=in_ch))
        modules.append(ResnetBlock(in_ch=in_ch))

        # Upsampling block
        for i_level in reversed(range(num_resolutions)):
            for i_block in range(num_res_blocks + 1):
                out_ch = nf * ch_mult[i_level]
                modules.append(ResnetBlock(in_ch=in_ch + hs_c.pop(), out_ch=out_ch))
                in_ch = out_ch

            if all_resolutions[i_level] in attn_resolutions:
                modules.append(AttnBlock(channels=in_ch))

            if i_level != 0:
                modules.append(ResnetBlock(in_ch=in_ch, up=True))

        assert not hs_c

        modules.append(group_norm(min(in_ch // 4, 32), in_ch, eps=1e-6))
        modules.append(conv3x3(in_ch, channels, init_scale=init_scale))

        self.all_modules = modules

    def __call__(self, x, time_cond):
        # timestep/noise_level embedding; only for continuous training
        modules = self.all_modules
        m_idx = 0

        # Convert real and imaginary parts of (x, y) into four channel dims (NHWC).
        x = mx.stack([x[:, 0].real, x[:, 0].imag,
                      x[:, 1].real, x[:, 1].imag], axis=-1)

        if self.embedding_type == "fourier":
            used_sigmas = time_cond
            temb = modules[m_idx](mx.log(used_sigmas))
            m_idx += 1
        else:
            raise ValueError(f"embedding type {self.embedding_type} unknown.")

        if self.conditional:
            temb = modules[m_idx](temb)
            m_idx += 1
            temb = modules[m_idx](self.act(temb))
            m_idx += 1
        else:
            temb = None

        if not self.centered:
            x = 2 * x - 1.0

        # Input layer: Conv2d 4ch -> nf ch
        hs = [modules[m_idx](x)]
        m_idx += 1

        # Down path in U-Net
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = modules[m_idx](hs[-1], temb)
                m_idx += 1
                # H dim is NHWC axis 1 (frequency, == upstream NCHW axis -2)
                if h.shape[1] in self.attn_resolutions:
                    h = modules[m_idx](h)
                    m_idx += 1
                hs.append(h)

            if i_level != self.num_resolutions - 1:
                h = modules[m_idx](hs[-1], temb)
                m_idx += 1
                hs.append(h)

        h = hs[-1]
        h = modules[m_idx](h, temb)  # ResNet block
        m_idx += 1
        h = modules[m_idx](h)        # Attention block
        m_idx += 1
        h = modules[m_idx](h, temb)  # ResNet block
        m_idx += 1

        # Up path in U-Net
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = modules[m_idx](mx.concatenate([h, hs.pop()], axis=-1), temb)
                m_idx += 1

            if h.shape[1] in self.attn_resolutions:
                h = modules[m_idx](h)
                m_idx += 1

            if i_level != 0:
                h = modules[m_idx](h, temb)  # Upsampling
                m_idx += 1

        assert not hs

        h = self.act(modules[m_idx](h))
        m_idx += 1
        h = modules[m_idx](h)
        m_idx += 1

        assert m_idx == len(modules), "Implementation error"

        # Convert back to a complex number (B, 1, F, T) from NHWC (B, F, T, 2).
        h = self.output_layer(h)
        if self.scale_by_sigma:
            used_sigmas = used_sigmas.reshape((x.shape[0], *([1] * len(x.shape[1:]))))
            h = h / used_sigmas
        h = h[..., 0] + 1j * h[..., 1]
        return h[:, None, :, :]
