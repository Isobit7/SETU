"""
SETU — Fine-tune google/flan-t5-base for ISL Gloss -> English Translation.

Input  : "translate ISL gloss to English: ME WATER WANT"
Output : "I would like some water."

GPU    : RTX 3050 6GB — uses ~1.2 GB VRAM, leaves room for recognition models
Time   : ~15 minutes on RTX 3050
Output : models/weights/flan_t5_isl/  (full model + tokenizer saved here)

Usage:
    python -m training.finetune_flan_t5_isl
    python -m training.finetune_flan_t5_isl --epochs 5
    python -m training.finetune_flan_t5_isl --test
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SETU.FinetuneFlanT5")

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH  = ROOT_DIR / "data" / "nlp" / "isl_gloss_pairs.json"
OUTPUT_DIR = ROOT_DIR / "models" / "weights" / "flan_t5_isl"
MODEL_ID   = "google/flan-t5-base"

MAX_INPUT_LEN  = 128
MAX_TARGET_LEN = 64


def load_dataset_from_json(path: Path) -> Dataset:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Normalize — accept both {"input":..,"target":..} and {"gloss":..,"english":..}
    normalized = []
    for item in data:
        inp = item.get("input") or item.get("gloss") or ""
        tgt = item.get("target") or item.get("english") or ""
        if inp and tgt:
            # Ensure the input has the task prefix
            if not inp.startswith("translate ISL gloss to English:"):
                inp = f"translate ISL gloss to English: {inp}"
            normalized.append({"input": inp, "target": tgt})
    logger.info("Loaded %d valid pairs from %s", len(normalized), path.name)
    return Dataset.from_list(normalized)


def preprocess(examples, tokenizer):
    model_inputs = tokenizer(
        examples["input"],
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding=False,
    )
    labels = tokenizer(
        text_target=examples["target"],
        max_length=MAX_TARGET_LEN,
        truncation=True,
        padding=False,
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def run_test_inference(model, tokenizer, device: str) -> None:
    test_samples = [
        "translate ISL gloss to English: ME WATER WANT",
        "translate ISL gloss to English: DOCTOR WHERE",
        "translate ISL gloss to English: YOUR NAME WHAT",
        "translate ISL gloss to English: ME WRONG NOT",
        "translate ISL gloss to English: HELLO FRIEND",
        "translate ISL gloss to English: TODAY SCHOOL STUDY",
        "translate ISL gloss to English: HELP ME PLEASE",
        "translate ISL gloss to English: MOTHER ANGRY WHY",
        "translate ISL gloss to English: YOU_ARE_PERFECT",
        "translate ISL gloss to English: YESTERDAY FRIEND CALL",
    ]
    logger.info("\n%s", "=" * 60)
    logger.info("TEST INFERENCE RESULTS")
    logger.info("=" * 60)
    model.eval()
    for sample in test_samples:
        inputs = tokenizer(
            sample, return_tensors="pt", max_length=MAX_INPUT_LEN, truncation=True
        ).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=60,
                num_beams=4,
                early_stopping=True,
            )
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        gloss = sample.replace("translate ISL gloss to English: ", "")
        logger.info("  IN : %s", gloss)
        logger.info("  OUT: %s", result)
        logger.info("")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=10)
    parser.add_argument("--batch-size", type=int,   default=8)
    parser.add_argument("--lr",         type=float, default=5e-5)
    parser.add_argument("--test",       action="store_true",
                        help="Run test inference only (requires trained model)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)
    if device == "cuda":
        free_gb  = torch.cuda.mem_get_info()[0] / 1e9
        total_gb = torch.cuda.mem_get_info()[1] / 1e9
        logger.info("GPU: %s  (%.1f GB free / %.1f GB total)",
                    torch.cuda.get_device_name(0), free_gb, total_gb)

    # ── Load tokenizer & model ────────────────────────────────────────────
    load_path = str(OUTPUT_DIR) if (OUTPUT_DIR / "config.json").exists() and args.test else MODEL_ID
    logger.info("Loading tokenizer and model from %s ...", load_path)
    tokenizer = AutoTokenizer.from_pretrained(load_path)
    model     = AutoModelForSeq2SeqLM.from_pretrained(load_path)

    if args.test:
        model = model.to(device)
        run_test_inference(model, tokenizer, device)
        return

    # ── Load and split dataset ────────────────────────────────────────────
    dataset  = load_dataset_from_json(DATA_PATH)
    split    = dataset.train_test_split(test_size=0.1, seed=42)
    train_ds = split["train"]
    eval_ds  = split["test"]
    logger.info("Train: %d  |  Eval: %d", len(train_ds), len(eval_ds))

    # ── Tokenize ─────────────────────────────────────────────────────────
    train_tok = train_ds.map(
        lambda x: preprocess(x, tokenizer), batched=True,
        remove_columns=["input", "target"]
    )
    eval_tok = eval_ds.map(
        lambda x: preprocess(x, tokenizer), batched=True,
        remove_columns=["input", "target"]
    )

    # ── Training arguments ────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_args = Seq2SeqTrainingArguments(
        output_dir                  = str(OUTPUT_DIR / "checkpoints"),
        num_train_epochs            = args.epochs,
        per_device_train_batch_size = args.batch_size,
        per_device_eval_batch_size  = args.batch_size,
        learning_rate               = args.lr,
        warmup_steps                = 100,
        weight_decay                = 0.01,
        fp16                        = False,
        bf16                        = (device == "cuda" and torch.cuda.is_bf16_supported()),
        max_grad_norm               = 1.0,
        predict_with_generate       = True,
        eval_strategy               = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_loss",
        greater_is_better           = False,
        logging_steps               = 10,
        save_total_limit            = 2,
        report_to                   = "none",
        dataloader_num_workers      = 0,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    trainer = Seq2SeqTrainer(
        model         = model,
        args          = training_args,
        train_dataset = train_tok,
        eval_dataset  = eval_tok,
        tokenizer     = tokenizer,
        data_collator = data_collator,
        callbacks     = [EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # ── Train ─────────────────────────────────────────────────────────────
    logger.info("Starting training for %d epochs ...", args.epochs)
    trainer.train()
    logger.info("Training complete.")

    # ── Save final model ──────────────────────────────────────────────────
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    logger.info("Model saved to %s", OUTPUT_DIR)

    # ── Test inference ────────────────────────────────────────────────────
    run_test_inference(model, tokenizer, device)
    logger.info("\nNext step:")
    logger.info("  .venv\\Scripts\\python.exe -m training.finetune_flan_t5_isl --test")


if __name__ == "__main__":
    main()
