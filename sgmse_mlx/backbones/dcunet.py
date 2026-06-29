"""DCUNet (DilDCUNet-v2) backbone ported to Apple MLX (inference only).

Mirrors ``sgmse/backbones/dcunet.py`` attribute-for-attribute (``self.embed``,
``self.encoders``, ``self.decoders``, ``self.output_layer``) so the flattened MLX
parameter / buffer names equal torch ``named_parameters()`` / ``named_buffers()``
(e.g. ``embed.0.W``, ``encoders.0.conv.re_module.weight``,
``decoders.0.norm.re_module.running_mean``, ``output_layer.re_module.bias``).

Complex data is carried channels-first ``(B, C, F, T)`` (mirroring torch NCHW);
the complex layers transpose to NHWC only around the actual conv calls.

Only the SGMSE default config is built: architecture 'DilDCUNet-v2',
time_embedding 'gfp' (embed_dim=128, real), temb_layers_global=2,
temb_layers_local=1, norm_type 'bN', activation 'relu', fix_length 'pad'.
"""
import numpy as np

import mlx.core as mx
import mlx.nn as nn

from .shared import BackboneRegistry
from .complex_layers import (
    ComplexConvTranspose2d,
    ComplexLinear,
    DiffusionStepEmbedding,
    GaussianFourierProjection,
    OnReIm,
    get_activation,
    DCUNetComplexEncoderBlock,
    DCUNetComplexDecoderBlock,
)


def unet_decoder_args(encoders, *, skip_connections):
    """Decoder args for the upsampling side of a symmetric u-net (mirrors upstream)."""
    decoder_args = []
    for enc_in_chan, enc_out_chan, enc_kernel_size, enc_stride, enc_padding, enc_dilation in reversed(encoders):
        if skip_connections and decoder_args:
            skip_in_chan = enc_out_chan
        else:
            skip_in_chan = 0
        decoder_args.append(
            (enc_out_chan + skip_in_chan, enc_in_chan, enc_kernel_size, enc_stride, enc_padding, enc_dilation)
        )
    return tuple(decoder_args)


def make_unet_encoder_decoder_args(encoder_args, decoder_args):
    encoder_args = tuple(
        (
            in_chan,
            out_chan,
            tuple(kernel_size),
            tuple(stride),
            tuple([n // 2 for n in kernel_size]) if padding == "auto" else tuple(padding),
            tuple(dilation),
        )
        for in_chan, out_chan, kernel_size, stride, padding, dilation in encoder_args
    )

    if decoder_args == "auto":
        decoder_args = unet_decoder_args(encoder_args, skip_connections=True)
    else:
        decoder_args = tuple(
            (
                in_chan,
                out_chan,
                tuple(kernel_size),
                tuple(stride),
                tuple([n // 2 for n in kernel_size]) if padding == "auto" else padding,
                tuple(dilation),
                output_padding,
            )
            for in_chan, out_chan, kernel_size, stride, padding, dilation, output_padding in decoder_args
        )

    return encoder_args, decoder_args


DCUNET_ARCHITECTURES = {
    "DilDCUNet-v2": make_unet_encoder_decoder_args(  # architecture used in SGMSE / Interspeech paper
        # Encoders: (in_chan, out_chan, kernel_size, stride, padding, dilation)
        (
            (1,  32,   (4, 4), (1, 1), "auto", (1, 1)),
            (32, 32,   (4, 4), (1, 1), "auto", (1, 1)),
            (32, 32,   (4, 4), (1, 1), "auto", (1, 1)),
            (32, 64,   (4, 4), (2, 1), "auto", (2, 1)),
            (64, 128,  (4, 4), (2, 2), "auto", (4, 1)),
            (128, 256, (4, 4), (2, 2), "auto", (8, 1)),
        ),
        # Decoders: automatic inverse
        "auto",
    ),
}


@BackboneRegistry.register("dcunet")
class DCUNet(nn.Module):
    def __init__(
        self,
        dcunet_architecture: str = "DilDCUNet-v2",
        dcunet_time_embedding: str = "gfp",
        dcunet_temb_layers_global: int = 2,
        dcunet_temb_layers_local: int = 1,
        dcunet_temb_activation: str = "silu",
        dcunet_time_embedding_complex: bool = False,
        dcunet_fix_length: str = "pad",
        dcunet_mask_bound: str = "none",
        dcunet_norm_type: str = "bN",
        dcunet_activation: str = "relu",
        embed_dim: int = 128,
        **kwargs,
    ):
        super().__init__()

        self.architecture = dcunet_architecture
        self.fix_length_mode = dcunet_fix_length if dcunet_fix_length != "none" else None
        self.norm_type = dcunet_norm_type
        self.activation = dcunet_activation
        self.input_channels = 2  # x_t and y, treated directly as complex channels
        self.time_embedding = dcunet_time_embedding if dcunet_time_embedding != "none" else None
        self.time_embedding_complex = dcunet_time_embedding_complex
        self.temb_layers_global = dcunet_temb_layers_global
        self.temb_layers_local = dcunet_temb_layers_local
        self.temb_activation = dcunet_temb_activation
        conf_encoders, conf_decoders = DCUNET_ARCHITECTURES[dcunet_architecture]

        # Replace `input_channels` in encoders config
        _replaced_input_channels, *rest = conf_encoders[0]
        encoders = ((self.input_channels, *rest), *conf_encoders[1:])
        decoders = conf_decoders
        self.encoders_stride_product = np.prod(
            [enc_stride for _, _, _, enc_stride, _, _ in encoders], axis=0
        )

        encoder_decoder_kwargs = dict(
            norm_type=self.norm_type, activation=self.activation,
            temb_layers=self.temb_layers_local, temb_activation=self.temb_activation)

        # Instantiate (global) time embedding layer
        embed_ops = []
        if self.time_embedding is not None:
            complex_valued = self.time_embedding_complex
            if self.time_embedding == "gfp":
                embed_ops += [GaussianFourierProjection(embed_dim=embed_dim, complex_valued=complex_valued)]
                encoder_decoder_kwargs["embed_dim"] = embed_dim
            elif self.time_embedding == "ds":
                embed_ops += [DiffusionStepEmbedding(embed_dim=embed_dim, complex_valued=complex_valued)]
                encoder_decoder_kwargs["embed_dim"] = embed_dim

            if self.time_embedding_complex:
                assert self.time_embedding in ("gfp", "ds"), "Complex timestep embedding only available for gfp and ds"
                encoder_decoder_kwargs["complex_time_embedding"] = True
            for _ in range(self.temb_layers_global):
                embed_ops += [
                    ComplexLinear(embed_dim, embed_dim, complex_valued=True),
                    OnReIm(get_activation(dcunet_temb_activation)),
                ]
        # plain list -> MLX flattens as embed.0.x, matching torch nn.Sequential
        self.embed = embed_ops

        ### Instantiate DCUNet layers ###
        output_layer = ComplexConvTranspose2d(*decoders[-1])
        encoders = [DCUNetComplexEncoderBlock(*args, **encoder_decoder_kwargs) for args in encoders]
        decoders = [DCUNetComplexDecoderBlock(*args, **encoder_decoder_kwargs) for args in decoders[:-1]]

        self.mask_bound = dcunet_mask_bound if dcunet_mask_bound != "none" else None
        if self.mask_bound is not None:
            raise NotImplementedError("sorry, mask bounding not implemented at the moment")

        assert len(encoders) == len(decoders) + 1
        self.encoders = encoders
        self.decoders = decoders
        self.output_layer = output_layer

    def __call__(self, spec, t):
        """spec: complex64 (B, 2, F, T); t: real (B,). Returns complex64 (B, 1, F, T)."""
        x_in = self.fix_input_dims(spec)
        x = x_in
        t_embed = self._embed(t + 0j) if self.time_embedding is not None else None

        enc_outs = []
        for enc in self.encoders:
            x = enc(x, t_embed)
            enc_outs.append(x)  # UNet skip connection
        for enc_out, dec in zip(reversed(enc_outs[:-1]), self.decoders):
            x = dec(x, t_embed, output_size=enc_out.shape)
            x = mx.concatenate([x, enc_out], axis=1)

        output = self.output_layer(x, output_size=x_in.shape)
        output = self.fix_output_dims(output, spec)
        return output

    def _embed(self, t):
        for op in self.embed:
            t = op(t)
        return t

    def fix_input_dims(self, x):
        freq_prod = int(self.encoders_stride_product[0])
        time_prod = int(self.encoders_stride_product[1])
        if (x.shape[2] - 1) % freq_prod:
            raise TypeError(
                f"Input shape must be [batch, ch, freq + 1, time + 1] with freq divisible by "
                f"{freq_prod}, got {x.shape} instead"
            )
        time_remainder = (x.shape[3] - 1) % time_prod
        if time_remainder:
            if self.fix_length_mode is None:
                raise TypeError(
                    f"Input shape must be [batch, ch, freq + 1, time + 1] with time divisible by "
                    f"{time_prod}, got {x.shape} instead. Set 'fix_length_mode' to 'pad' or 'trim'."
                )
            elif self.fix_length_mode == "pad":
                x = mx.pad(x, [(0, 0), (0, 0), (0, 0), (0, time_prod - time_remainder)])
            elif self.fix_length_mode == "trim":
                x = x[..., : x.shape[3] - time_remainder]
            else:
                raise ValueError(f"Unknown fix_length mode '{self.fix_length_mode}'")
        return x

    def fix_output_dims(self, out, x):
        """Pad/crop `out` last dim back to the original `x` length."""
        diff = x.shape[-1] - out.shape[-1]
        if diff > 0:
            out = mx.pad(out, [(0, 0), (0, 0), (0, 0), (0, diff)])
        elif diff < 0:
            out = out[..., : x.shape[-1]]
        return out
