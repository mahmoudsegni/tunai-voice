#!/usr/bin/env python3
"""Fine-tune XTTS v2 on a Derja (or any Arabic) dataset.

The dataset dir needs wavs/ and an LJSpeech-style metadata.csv
(id|text|text). data/prepare.py builds one from TUNIFRA.

    python train_xtts.py --data data/tunifra --out runs/myvoice

Needs one GPU with ~16GB. If you run out of memory, lower --batch and
raise --grad-accum so batch * grad_accum stays around 250.
"""
import argparse
import glob
import os
import shutil

from huggingface_hub import hf_hub_download
from trainer import Trainer, TrainerArgs

from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.configs.xtts_config import XttsAudioConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig

BASE_REPO = "coqui/XTTS-v2"


def base_file(name):
    return hf_hub_download(BASE_REPO, name)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune XTTS v2")
    ap.add_argument("--data", required=True, help="dataset dir with wavs/ and metadata.csv")
    ap.add_argument("--out", required=True, help="where checkpoints go")
    ap.add_argument("--lang", default="ar")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=84)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--ref", help="voice clip used for the test samples during training")
    args = ap.parse_args()

    vocab = base_file("vocab.json")
    model_args = GPTArgs(
        max_conditioning_length=132300,  # 6s at 22.05kHz
        min_conditioning_length=66150,  # 3s
        max_wav_length=255995,  # ~11.6s
        max_text_length=200,
        mel_norm_file=base_file("mel_stats.pth"),
        dvae_checkpoint=base_file("dvae.pth"),
        xtts_checkpoint=base_file("model.pth"),
        tokenizer_file=vocab,
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True,
        gpt_use_perceiver_resampler=True,
    )

    dataset = BaseDatasetConfig(
        formatter="ljspeech",
        dataset_name=os.path.basename(os.path.normpath(args.data)),
        path=os.path.abspath(args.data),
        meta_file_train="metadata.csv",
        language=args.lang,
    )

    tests = []
    if args.ref:
        tests = [{"text": "صباح الخير، كيفاش حالك اليوم؟", "speaker_wav": [args.ref], "language": args.lang}]

    config = GPTTrainerConfig(
        output_path=args.out,
        run_name=os.path.basename(os.path.normpath(args.out)),
        model_args=model_args,
        audio=XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000),
        datasets=[dataset],
        epochs=args.epochs,
        batch_size=args.batch,
        eval_batch_size=args.batch,
        batch_group_size=48,
        num_loader_workers=4,
        eval_split_max_size=256,
        print_step=50,
        plot_step=100,
        save_step=1000,
        save_n_checkpoints=2,
        save_checkpoints=True,
        print_eval=False,
        optimizer="AdamW",
        optimizer_wd_only_on_weights=True,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
        lr=args.lr,
        test_sentences=tests,
    )

    model = GPTTrainer(config)
    train_samples, eval_samples = load_tts_samples(
        config,
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )

    trainer = Trainer(
        TrainerArgs(restore_path=None, skip_train_epoch=False, grad_accum_steps=args.grad_accum),
        config,
        output_path=args.out,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )
    trainer.fit()

    # infer.py wants vocab.json next to the checkpoint
    best = sorted(glob.glob(os.path.join(args.out, "*", "best_model.pth")), key=os.path.getmtime)
    if best:
        run_dir = os.path.dirname(best[-1])
        shutil.copy(vocab, os.path.join(run_dir, "vocab.json"))
        print(f"\ndone. try: python infer.py --ckpt {run_dir} --ref voice.wav --text \"...\"")


if __name__ == "__main__":
    main()
