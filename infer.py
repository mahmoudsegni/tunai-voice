#!/usr/bin/env python3
"""tunai-voice — synthesize Tunisian Derja speech with a fine-tuned XTTS voice.

Works with a local checkpoint dir (model.pth + config.json + vocab.json)
or a Hugging Face repo id — files are downloaded once and cached.

    python infer.py --ckpt Mui17/tunisian-xtts-v1 \
        --ref my-voice.wav --text "صباح الخير كيفاش حالك" --out out.wav
"""
import argparse
import sys
from pathlib import Path

import soundfile as sf
import torch


def get_ckpt_files(ref: str):
    """Return (model_path, config_path, vocab_path) for a local dir or HF id."""
    p = Path(ref)
    if p.is_dir():
        model, cfg, vocab = p / "model.pth", p / "config.json", p / "vocab.json"
        if not all(f.exists() for f in (model, cfg, vocab)):
            sys.exit(f"error: {p} must contain model.pth, config.json and vocab.json")
        return str(model), str(cfg), str(vocab)
    from huggingface_hub import hf_hub_download
    print(f"downloading {ref} (cached after first run)...")
    return tuple(
        hf_hub_download(ref, f)
        for f in ("model.pth", "config.json", "vocab.json")
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True,
                    help="checkpoint dir, or HF repo id like Mui17/tunisian-xtts-v1")
    ap.add_argument("--ref", required=True,
                    help="reference voice clip (>=6s, clean, single speaker)")
    ap.add_argument("--text", required=True, help="text to speak (Tunisian Derja or Arabic)")
    ap.add_argument("--lang", default="ar", help="language code (default: ar)")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: auto)")
    args = ap.parse_args()

    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    model_path, cfg_path, vocab_path = get_ckpt_files(args.ckpt)
    cfg = XttsConfig()
    cfg.load_json(cfg_path)
    model = Xtts.init_from_config(cfg)
    model.load_checkpoint(cfg, checkpoint_path=model_path,
                          vocab_path=vocab_path, eval=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    out = model.synthesize(args.text, cfg, speaker_wav=args.ref, language=args.lang)
    wav, sr = out["wav"], cfg.audio.output_sample_rate
    sf.write(args.out, wav, sr)
    print(f"wrote {args.out} ({len(wav) / sr:.1f}s @ {sr}Hz, device={device})")


if __name__ == "__main__":
    main()
