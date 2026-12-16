#!/usr/bin/env python3
"""Speak Tunisian Derja with a fine-tuned XTTS voice.

--ckpt is either a local run dir (model.pth or best_model.pth, plus
config.json and vocab.json) or a Hugging Face repo id.

    python infer.py --ckpt Mui17/tunisian-xtts-v1 \
        --ref my-voice.wav --text "صباح الخير كيفاش حالك" --out out.wav
"""
import argparse
import sys
from pathlib import Path

import soundfile as sf
import torch


def ckpt_files(ckpt):
    d = Path(ckpt)
    if d.is_dir():
        model = d / "model.pth"
        if not model.exists():
            model = d / "best_model.pth"
        cfg, vocab = d / "config.json", d / "vocab.json"
        missing = [f.name for f in (model, cfg, vocab) if not f.exists()]
        if missing:
            sys.exit(f"{d} is missing: {', '.join(missing)}")
        return str(model), str(cfg), str(vocab)

    from huggingface_hub import hf_hub_download

    print(f"fetching {ckpt} from Hugging Face (cached after the first run)")
    return tuple(hf_hub_download(ckpt, f) for f in ("model.pth", "config.json", "vocab.json"))


def main():
    ap = argparse.ArgumentParser(description="Tunisian Derja TTS")
    ap.add_argument("--ckpt", required=True, help="run dir or HF repo id, e.g. Mui17/tunisian-xtts-v1")
    ap.add_argument("--ref", required=True, help="clean clip of the voice to clone, 6s or more")
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="ar")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--device", help="cuda or cpu, picked automatically if not set")
    args = ap.parse_args()

    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    model_path, cfg_path, vocab_path = ckpt_files(args.ckpt)
    cfg = XttsConfig()
    cfg.load_json(cfg_path)
    model = Xtts.init_from_config(cfg)
    model.load_checkpoint(cfg, checkpoint_path=model_path, vocab_path=vocab_path, eval=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    wav = model.synthesize(args.text, cfg, speaker_wav=args.ref, language=args.lang)["wav"]
    sr = cfg.audio.output_sample_rate
    sf.write(args.out, wav, sr)
    print(f"{args.out}: {len(wav) / sr:.1f}s on {device}")


if __name__ == "__main__":
    main()
