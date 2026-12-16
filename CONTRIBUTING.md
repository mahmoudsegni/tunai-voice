# Contributing

Thanks for taking a look. This repo is Tunisian Derja TTS: inference,
fine-tuning, datasets and (soon) evaluation.

## Picking something up

Issues labeled [`ready`](https://github.com/mahmoudsegni/tunai-voice/labels/ready)
are scoped so you can start without asking. Open a PR against `main` and
mention the issue number.

## Ground rules

- Contributions are accepted under the same Apache 2.0 license as the rest of
  the code.
- One PR per issue. Small diffs are easier to review than big ones.
- Checkpoints you train with this code are yours. Keep in mind the base models
  are non-commercial (see the License section of the README).

## Dev setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/prepare.py --out data/tunifra
```

`infer.py` runs on CPU (slowly), which is fine for testing. Training needs a
GPU or the Kaggle notebook.
