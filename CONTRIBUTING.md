# Contributing to TunAI Voice

Thanks for your interest! TunAI Voice is a Tunisian Derja text-to-speech model
and the training recipe behind it — inference, fine-tuning, datasets, eval.

## How to help

Issues labeled [`ready`](https://github.com/mahmoudsegni/tunai-voice/labels/ready)
are scoped so you can pick one up without asking. Open a PR against `main`
referencing the issue number.

## Ground rules

- **License assignment:** this project is source-available (all rights
  reserved). By submitting a contribution you assign its copyright to the
  project owner. If that's a blocker for you, say so in the issue before
  writing code — no hard feelings.
- One PR per issue, small diffs beat big ones.
- Anything you trained belongs to you — the assignment covers contributions to
  this repository only, not checkpoints you produce with it.

## Dev setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/prepare.py --out data/tunifra
```

CPU is enough to run `infer.py` (slow but fine for testing); training wants a
GPU or the Kaggle notebook.
