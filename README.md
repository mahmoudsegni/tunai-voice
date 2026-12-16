# TunAI Voice

**Tunisian Derja text-to-speech, and a recipe to train your own voice on it.**

Built on XTTS v2 fine-tuned on Tunisian Arabic (TUNIFRA corpus + FLEURS-EG
bootstrap), with an F5-TTS lane that trains on a free Kaggle GPU. Give it a
10-second reference clip of any voice and it speaks your Derja text in that
voice.

[![License: All rights reserved](https://img.shields.io/badge/License-All_Rights_Reserved-red.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)

## Why this exists

Arabic TTS models speak MSA. Nobody speaks MSA at home. Tunisia talks Derja —
and mixes it with French mid-sentence — and general-purpose multilingual
models mangle both. This project is the working recipe for a voice that
actually sounds Tunisian, plus everything you need to train **your own** voice
or dialect the same way.

## Quickstart — speak Derja

```bash
pip install -r requirements.txt

# weights live on Hugging Face (downloaded once, then cached)
python infer.py --ckpt Mui17/tunisian-xtts-v1 \
    --ref my-voice.wav \
    --text "صباح الخير، كيفاش حالك اليوم؟" \
    --out hello.wav
```

- `--ref` = 6+ seconds of clean audio from the voice you want to clone
- `--lang ar` is the default; the fine-tune is tuned for Tunisian Derja
- a local checkpoint dir (with `model.pth`, `config.json`, `vocab.json`) also
  works in `--ckpt`

## Train your own voice

**On your GPU (XTTS v2 fine-tune):**

```bash
python data/prepare.py --out data/tunifra     # ~2-15s clips + metadata.csv
python train_xtts.py --data data/tunifra --out runs/myvoice
python infer.py --ckpt runs/myvoice/... --ref target-voice.wav --text "..."
```

**No GPU? (F5-TTS lane on Kaggle, free T4/P100):** open
[`kaggle/f5_finetune.ipynb`](kaggle/f5_finetune.ipynb) — data prep, resume,
training and synthesis are all in there. Kaggle sessions cap at ~12h; save a
Version and the notebook resumes from your checkpoints next session.

## What's inside

- `infer.py` — voice-cloning inference CLI (local checkpoint or HF weights)
- `train_xtts.py` — XTTS v2 GPT fine-tune (single GPU)
- `data/prepare.py` — TUNIFRA → wavs + metadata.csv dataset builder
- `kaggle/f5_finetune.ipynb` — the zero-GPU-at-home training lane
- the `mui17` voice — the first fine-tune, as the reference artifact

## Contributing

Issues labeled [`ready`](https://github.com/mahmoudsegni/tunai-voice/labels/ready)
are picked to be well-scoped for outside contributors — grab one, no need to
ask first. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Source-available, all rights reserved — see [LICENSE](LICENSE). The base XTTS
v2 model is Coqui CPML (non-commercial); fine-tunes inherit that. The demo
checkpoint `Mui17/tunisian-xtts-v1` is distributed on Hugging Face under its
published terms.
