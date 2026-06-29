"""Download published SGMSE checkpoints by name.

Collates the checkpoint sources from the upstream README into one registry so
the convert -> enhance workflow is fully scriptable. Google-Drive entries use
``gdown`` (``pip install gdown``); HTTP entries use urllib.

Each entry records the sample rate to pass to ``convert.py --sr`` (the 48 kHz
EARS checkpoints do not record their rate).

Usage:
    python -m sgmse_mlx.download --list
    python -m sgmse_mlx.download vb-demand --out-dir checkpoints
"""
import argparse
import os
import urllib.request

# name -> (kind, ref, backbone, sr, filename)
MODELS = {
    "vb-demand":   ("gdrive", "1_H3EXvhcYBhOZ9QNUcD5VZHc6ktrRbwQ", "ncsnpp",     16000, "vb_demand.ckpt"),
    "wsj0-chime3": ("gdrive", "16K4DUdpmLhDNC7pJhBBc08pkSIn_yMPi", "ncsnpp",     16000, "wsj0_chime3.ckpt"),
    "wsj0-reverb": ("gdrive", "1eiOy0VjHh9V9ZUFTxu1Pq2w19izl9ejD", "ncsnpp",     16000, "wsj0_reverb.ckpt"),
    "ears-wham":   ("gdrive", "1t_DLLk8iPH6nj8M5wGeOP3jFPaz3i7K5", "ncsnpp_48k", 48000, "ears_wham_48k.ckpt"),
    "ears-reverb": ("gdrive", "1PunXuLbuyGkknQCn_y-RCV2dTZBhyE3V", "ncsnpp_48k", 48000, "ears_reverb_48k.ckpt"),
    "sb-vb-dmd":   ("http",
                    "https://www2.informatik.uni-hamburg.de/sp/audio/publications/"
                    "lipdiffuser/checkpoints/SB_VB-DMD_EARS-WHAM_900k.pt",
                    "ncsnpp_v2", 16000, "sb_vb_dmd.pt"),
}


def download(name, out_dir):
    if name not in MODELS:
        raise SystemExit(f"unknown model '{name}'. choices: {', '.join(MODELS)}")
    kind, ref, backbone, sr, filename = MODELS[name]
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, filename)
    if os.path.exists(out):
        print(f"already present: {out}")
    elif kind == "gdrive":
        import gdown  # noqa: imported lazily so HTTP-only use needs no gdown
        gdown.download(id=ref, output=out, quiet=False)
    else:
        print(f"downloading {ref} ...")
        urllib.request.urlretrieve(ref, out)
    sr_flag = f" --sr {sr}" if sr != 16000 else ""
    print(f"\nconvert with:")
    print(f"  python -m sgmse_mlx.convert --ckpt {out} "
          f"--out-weights {out_dir}/{name}.safetensors "
          f"--out-config {out_dir}/{name}.config.json{sr_flag}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help="model name (see --list)")
    ap.add_argument("--out-dir", default="checkpoints", help="download directory")
    ap.add_argument("--list", action="store_true", help="list available models")
    args = ap.parse_args()

    if args.list or not args.name:
        print(f"{'name':<12} {'backbone':<12} {'sr':<6} file")
        for n, (_, _, bb, sr, fn) in MODELS.items():
            print(f"{n:<12} {bb:<12} {sr:<6} {fn}")
        return
    download(args.name, args.out_dir)


if __name__ == "__main__":
    main()
