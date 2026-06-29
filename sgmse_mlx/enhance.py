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
    parser.add_argument("--weights", required=True, help="Path to the converted safetensors weights.")
    parser.add_argument("--config", required=True, help="Path to the model config JSON.")
    parser.add_argument("--input", required=True, help="Noisy input wav.")
    parser.add_argument("--output", required=True, help="Enhanced output wav.")
    parser.add_argument("--N", type=int, default=30, help="Number of reverse diffusion steps.")
    parser.add_argument("--snr", type=float, default=0.5, help="Corrector step size (signal-to-noise ratio).")
    parser.add_argument("--corrector", default="ald", help="Corrector name.")
    parser.add_argument("--predictor", default="reverse_diffusion", help="Predictor name.")
    parser.add_argument("--corrector_steps", type=int, default=1, help="Corrector steps per reverse step.")
    args = parser.parse_args()

    model = ScoreModel.from_pretrained(args.weights, args.config)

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
