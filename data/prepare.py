#!/usr/bin/env python3
"""Build an XTTS training set from the TUNIFRA corpus.

Downloads the TUNIFRA train split from Hugging Face, keeps clips between
2 and 15 seconds that have a transcript, and writes them out in the
LJSpeech layout that train_xtts.py expects:

    <out>/wavs/00042.wav
    <out>/metadata.csv      00042|text|text

Usage:
    python data/prepare.py --out data/tunifra
"""
import argparse
import io
import os

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

TUNIFRA_REPO = "fbougares/TUNIFRA"
TUNIFRA_FILE = "data/train-00000-of-00001.parquet"


def main():
    ap = argparse.ArgumentParser(description="Build an XTTS dataset from TUNIFRA")
    ap.add_argument("--out", default="data/tunifra")
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--max-sec", type=float, default=15.0)
    args = ap.parse_args()

    wav_dir = os.path.join(args.out, "wavs")
    os.makedirs(wav_dir, exist_ok=True)

    parquet = hf_hub_download(TUNIFRA_REPO, TUNIFRA_FILE, repo_type="dataset")
    rows = pq.read_table(parquet).to_pylist()

    kept = 0
    with open(os.path.join(args.out, "metadata.csv"), "w", encoding="utf-8") as meta:
        for i, row in enumerate(rows):
            text = (row.get("transcription") or "").strip().replace("|", " ")
            audio = row["audio"]["bytes"]
            if not text or not audio:
                continue
            dur = sf.info(io.BytesIO(audio)).duration
            if not args.min_sec <= dur <= args.max_sec:
                continue
            clip_id = f"{i:05d}"
            with open(os.path.join(wav_dir, clip_id + ".wav"), "wb") as f:
                f.write(audio)
            meta.write(f"{clip_id}|{text}|{text}\n")
            kept += 1

    print(f"kept {kept} of {len(rows)} clips -> {args.out}")


if __name__ == "__main__":
    main()
