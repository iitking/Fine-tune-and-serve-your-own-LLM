"""
Chat Formatting and Train/Val/Test Split Module
Converts raw instruction-input-output records into standardized OpenAI / ChatML
conversational format:
{"messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
]}
Splits data into train (80%), validation (10%), and test (10%),
and runs strict leakage verification.
"""

import os
import json
import random
import hashlib
import argparse
import logging
from typing import List, Dict, Any, Tuple
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are an expert structured data extraction engine. "
    "Your objective is to extract information accurately from the provided context and return ONLY a valid JSON object matching the requested schema. "
    "Do not include conversational preamble, markdown code fences, or trailing notes unless instructed."
)


def format_record_to_chatml(record: Dict[str, Any], system_prompt: str = SYSTEM_PROMPT) -> Dict[str, Any]:
    """Converts instruction, input, and output into standard OpenAI messages schema."""
    user_content = record.get("instruction", "").strip()
    inp = record.get("input", "").strip()
    if inp:
        user_content = f"{user_content}\n\nContext:\n{inp}"

    assistant_content = record.get("output", "").strip()

    return {
        "id": record.get("id", ""),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content}
        ]
    }


def split_and_verify_leakage(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits records and asserts zero test set data leakage into training/validation sets."""
    rnd = random.Random(seed)
    shuffled = list(records)
    rnd.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_set = shuffled[:n_train]
    val_set = shuffled[n_train:n_train + n_val]
    test_set = shuffled[n_train + n_val:]

    # Data leakage assertion check
    train_prompts = {
        hashlib.sha256(item["messages"][1]["content"].strip().encode("utf-8")).hexdigest()
        for item in train_set
    }
    val_prompts = {
        hashlib.sha256(item["messages"][1]["content"].strip().encode("utf-8")).hexdigest()
        for item in val_set
    }
    test_prompts = {
        hashlib.sha256(item["messages"][1]["content"].strip().encode("utf-8")).hexdigest()
        for item in test_set
    }

    train_test_overlap = train_prompts.intersection(test_prompts)
    val_test_overlap = val_prompts.intersection(test_prompts)

    if train_test_overlap or val_test_overlap:
        raise ValueError(
            f"DATA LEAKAGE DETECTED! Overlapping prompt hashes: "
            f"Train/Test: {len(train_test_overlap)}, Val/Test: {len(val_test_overlap)}"
        )

    logger.info("Leakage verification passed: 0% prompt collision between splits.")
    return train_set, val_set, test_set


def process_and_save_splits(
    input_file: str,
    output_dir: str,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42
):
    os.makedirs(output_dir, exist_ok=True)
    raw_records = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_records.append(json.loads(line))

    logger.info(f"Loaded {len(raw_records)} records to format into ChatML.")
    chat_records = [format_record_to_chatml(r) for r in raw_records]

    train_ds, val_ds, test_ds = split_and_verify_leakage(
        chat_records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed
    )

    splits = {
        "train.jsonl": train_ds,
        "val.jsonl": val_ds,
        "test.jsonl": test_ds
    }

    for fname, data in splits.items():
        out_path = os.path.join(output_dir, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        logger.info(f"Saved {len(data)} items to {out_path}")

    # Also prepare DPO pair split if available
    dpo_input = "data/synthetic/synthetic_dpo.jsonl"
    if os.path.exists(dpo_input):
        dpo_out = os.path.join(output_dir, "dpo_pairs.jsonl")
        dpo_records = []
        with open(dpo_input, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    dpo_records.append(json.loads(line))
        with open(dpo_out, "w", encoding="utf-8") as f:
            for item in dpo_records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        logger.info(f"Saved {len(dpo_records)} DPO preference pairs to {dpo_out}")


def main():
    parser = argparse.ArgumentParser(description="Format dataset to ChatML and generate train/val/test splits")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to data config")
    args = parser.parse_args()

    processed_dir = "data/processed"
    train_ratio = 0.80
    val_ratio = 0.10
    test_ratio = 0.10
    seed = 42

    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            processed_dir = cfg.get("dataset", {}).get("processed_dir", processed_dir)
            s_cfg = cfg.get("split", {})
            train_ratio = s_cfg.get("train_ratio", train_ratio)
            val_ratio = s_cfg.get("val_ratio", val_ratio)
            test_ratio = s_cfg.get("test_ratio", test_ratio)
            seed = s_cfg.get("random_seed", seed)

    clean_file = os.path.join(processed_dir, "cleaned_sft.jsonl")
    if not os.path.exists(clean_file):
        logger.warning(f"{clean_file} does not exist. Running data clean first...")
        from src.data.clean_dedup import main as clean_main
        clean_main()

    process_and_save_splits(
        input_file=clean_file,
        output_dir=processed_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed
    )


if __name__ == "__main__":
    main()
