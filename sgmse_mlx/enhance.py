"""CLI for SGMSE speech enhancement on MLX.

Reads a noisy wav, resamples to the model sample rate if needed, runs the
PC sampler, and writes the enhanced wav. Mirrors ``sgmse/enhancement.py``.
"""
import argparse
import time

import numpy as np
import soundfile as sf
import soxr

from sgmse_mlx.model import ScoreModel


def main():
    parser = argparse.ArgumentParser(description="Enhance a noisy wav with SGMSE (MLX).")
    parser.add_argument("--model", help="Registered model name (e.g. vb-demand); downloads + "
                                        "converts on first use, then caches. See sgmse_mlx.download --list.")
    parser.add_argument("--weights", help="Path to converted safetensors weights (with --config).")
    parser.add_argument("--config", help="Path to the model config JSON (with --weights).")
    parser.add_argument("--input", required=True, help="Noisy input wav.")
    parser.add_argument("--output", required=True, help="Enhanced output wav.")
    parser.add_argument("--N", type=int, default=None,
                        help="Number of reverse steps (default: the model's own N, 30 for OUVE / 50 for SB).")
    # The remaining flags apply to the OUVE predictor-corrector sampler; SB models ignore them.
    parser.add_argument("--snr", type=float, default=0.5, help="OUVE corrector step size (signal-to-noise ratio).")
    parser.add_argument("--corrector", default="ald", help="OUVE corrector name.")
    parser.add_argument("--predictor", default="reverse_diffusion", help="OUVE predictor name.")
    parser.add_argument("--corrector_steps", type=int, default=1, help="OUVE corrector steps per reverse step.")
    parser.add_argument("--no-compile", dest="compile", action="store_false",
                        help="Disable mx.compile of the backbone (compiled by default).")
    args = parser.parse_args()

    if args.model:
        model = ScoreModel.from_pretrained(args.model, compile=args.compile)
    elif args.weights and args.config:
        model = ScoreModel.from_pretrained(args.weights, args.config, compile=args.compile)
    else:
        parser.error("provide either --model NAME, or both --weights and --config")

    y, sr = sf.read(args.input, dtype="float32", always_2d=True)
    y = y[:, 0]  # take first channel (mono)
    if sr != model.sr:
        y = soxr.resample(y, sr, model.sr)

    start = time.time()
    x_hat = model.enhance(
        y, predictor=args.predictor, corrector=args.corrector,
        N=args.N, corrector_steps=args.corrector_steps, snr=args.snr,
    )
    elapsed = time.time() - start

    sf.write(args.output, np.asarray(x_hat, dtype=np.float32), model.sr)

    rtf = elapsed / (len(x_hat) / model.sr)
    print(f"Wrote {args.output} ({len(x_hat)} samples @ {model.sr} Hz)")
    print(f"Enhancement took {elapsed:.2f}s, real-time factor {rtf:.2f}")


if __name__ == "__main__":
    main()
