# TunAI Voice

Text-to-speech for Tunisian Derja, plus the recipe to train your own voice.

It's XTTS v2 fine-tuned on Tunisian Arabic (the TUNIFRA corpus, with a FLEURS-EG
bootstrap). Give it a 10 second clip of any voice and it reads your Derja text
in that voice. There's also an F5-TTS notebook that trains on a free Kaggle GPU.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt)

## Why

Arabic TTS models speak MSA, and nobody speaks MSA at home. In Tunisia we speak
Derja and switch to French mid-sentence, and the big multilingual models get
both wrong. This repo is what I used to get a voice that sounds Tunisian, and
everything you need to train your own voice or dialect the same way.

## Quickstart

```bash
pip install -r requirements.txt

# the weights come from Hugging Face and are cached after the first run
python infer.py --ckpt Mui17/tunisian-xtts-v1 \
    --ref my-voice.wav \
    --text "صباح الخير، كيفاش حالك اليوم؟" \
    --out hello.wav
```

- `--ref` is 6+ seconds of clean audio of the voice you want
- `--lang` defaults to `ar`, which is what the fine-tune was trained on
- `--ckpt` also takes a local run dir from `train_xtts.py`

## Train your own voice

On your own GPU (XTTS v2):

```bash
python data/prepare.py --out data/tunifra
python train_xtts.py --data data/tunifra --out runs/myvoice --ref target-voice.wav
python infer.py --ckpt runs/myvoice/<run-folder> --ref target-voice.wav --text "..."
```

No GPU? Open [`kaggle/f5_finetune.ipynb`](kaggle/f5_finetune.ipynb) on Kaggle
(free T4 or P100). It does data prep, training, resuming and a test sample.
Kaggle stops sessions at about 12 hours, so save a version and the next session
picks up from your checkpoints.

## What's in here

- `infer.py`: voice cloning CLI, local checkpoint or HF weights
- `train_xtts.py`: XTTS v2 GPT fine-tune on one GPU
- `data/prepare.py`: turns TUNIFRA into wavs + metadata.csv
- `kaggle/f5_finetune.ipynb`: the F5-TTS lane for people without a GPU
- `Mui17/tunisian-xtts-v1` on Hugging Face: the first fine-tuned voice

## Contributing

Issues labeled [`ready`](https://github.com/mahmoudsegni/tunai-voice/labels/ready)
are scoped so you can pick one up without asking first. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

The code in this repo is Apache 2.0, see [LICENSE](LICENSE).

The models are a different story. XTTS v2 is released under the Coqui Public
Model License, which is non-commercial, so the fine-tuned XTTS weights carry
the same restriction. The F5-TTS base model used by the Kaggle notebook is
CC-BY-NC, also non-commercial.
