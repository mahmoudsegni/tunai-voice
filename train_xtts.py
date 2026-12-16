#!/usr/bin/env python3
"""tunai-voice — fine-tune XTTS v2 on your own Derja/Arabic dataset.

Prep: put wavs + metadata.csv (lines of `wavs/file.wav|text`) in a dataset dir
(see data/prepare.py to build one from TUNIFRA in minutes).

Run on a single GPU (>=16GB, or lower batch size + enable mixed precision):
    python train_xtts.py --data data/tunifra --out runs/myvoice

Then point infer.py at the best checkpoint dir it prints.
"""
import argparse
import glob
import os

import torch
from trainer import Trainer, TrainerArgs  # coqui-tts's bundled trainer package

from TTS.tts.configs.shared_configs import BaseDatasetConfig
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.layers.xtts.trainer.gpt_trainer import (
    GPTArgs,
    GPTTrainer,
    XttsAudioConfig,
)
from TTS.tts.models.xtts import Xtts
from TTS.utils.manage import ModelManager


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="dataset dir with metadata.csv")
    ap.add_argument("--out", required=True, help="output dir for checkpoints")
    ap.add_argument("--lang", default="ar", help="language code of the data")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    args = ap.parse_args()

    mm = ModelManager()
    base_model_path, base_config_path, _ = mm.download_model("tts_models/multilingual/xtts_v2")

    dataset_config = BaseDatasetConfig(
        formatter="ljspeech",
        dataset_name=os.path.basename(os.path.normpath(args.data)),
        path=os.path.abspath(args.data),
        meta_file_train="metadata.csv",
        language=args.lang,
    )

    gpt_args = GPTArgs(
        max_conditioning_seconds=15,
        min_conditioning_seconds=3,
        max_wav_length=15,
        max_text_length=200,
        gpt_batch_size=args.batch,
        mixed_precision=False,
        optimizer_wd_only_on_weights=True,
        learning_rate=args.lr,
        low_lr=1e-5,
        weight_decay=1e-2,
    )

    audio_config = XttsAudioConfig(sample_rate=22050, output_sample_rate=24000)

    config = XttsConfig(
        run_name=os.path.basename(os.path.normpath(args.out)),
        model_args=gpt_args,
        audio=audio_config,
        batch_size=args.batch,
        epochs=args.epochs,
        languages=[args.lang],
        text_separator="\n",
        print_step=50,
        print_eval=False,
        save_step=1000,
        save_n_checkpoints=2,
        save_checkpoints=True,
        output_path=args.out,
        datasets=[dataset_config],
        model_dir=base_model_path,
        num_chars=255,
        temperature=0.75,
        length_penalty=1.0,
        repetition_penalty=5.0,
        decoder_input_dim=1024,
        decoder_output_dim=576,
    )

    model = GPTTrainer.init_from_config(config)
    trainer = Trainer(
        TrainerArgs(restore_path=None, skip_train_step=False),
        config,
        output_path=args.out,
        model=model,
    )
    trainer.fit()

    # point infer.py at the final/best checkpoint dir
    ckpts = sorted(glob.glob(os.path.join(args.out, "*", "best_model.pth")))
    last = sorted(glob.glob(os.path.join(args.out, "*", "GPT_*", "*.pth")))
    for c in (ckpts or last)[-1:]:
        print(f"\nnext: python infer.py --ckpt {os.path.dirname(c)} --ref <voice.wav> ...")


if __name__ == "__main__":
    main()
