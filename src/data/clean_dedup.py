"""
Data Cleaning and Deduplication Module
Implements:
1. Exact deduplication via SHA-256 hash of normalized text.
2. Near-duplicate detection via MinHash shingling and Jaccard similarity.
3. Content filtering (PII anonymization, HTML/tag cleanup, length validation).
4. Structural quality verification (valid JSON output check).
"""

import os
import re
import json
import hashlib
import argparse
import logging
from typing import List, Dict, Any, Set, Tuple
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class MinHash:
    """Lightweight pure-python MinHash for near-duplicate text detection."""
    def __init__(self, num_perm: int = 64, seed: int = 42):
        self.num_perm = num_perm
        self.prime = 4294967311  # Large prime > 2^32
        import random
        rnd = random.Random(seed)
        self.a = [rnd.randint(1, self.prime - 1) for _ in range(num_perm)]
        self.b = [rnd.randint(0, self.prime - 1) for _ in range(num_perm)]

    def _get_shingles(self, text: str, k: int = 2) -> Set[str]:
        words = text.lower().split()
        if len(words) < k:
            return set(words) if words else {"<empty>"}
        return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}

    def compute_signature(self, text: str) -> List[int]:
        shingles = self._get_shingles(text)
        sig = [float("inf")] * self.num_perm
        for s in shingles:
            # 32-bit hash of token
            h = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)
            for i in range(self.num_perm):
                val = (self.a[i] * h + self.b[i]) % self.prime
                if val < sig[i]:
                    sig[i] = val
        return sig

    def jaccard_similarity(self, sig1: List[int], sig2: List[int]) -> float:
        matches = sum(1 for x, y in zip(sig1, sig2) if x == y)
        return matches / self.num_perm


def clean_text(text: str) -> str:
    """Normalize text, remove excess whitespace, and mask sensitive PII."""
    if not isinstance(text, str):
        return ""
    # Strip HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Mask credit card patterns (4 groups of 4 digits)
    text = re.sub(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b", "[REDACTED_CC]", text)
    # Mask SSN patterns
    text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_SSN]", text)
    # Normalize excessive spaces and blank lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def is_valid_json_output(output_str: str) -> bool:
    """Verify that the model target output is well-formed JSON."""
    try:
        json.loads(output_str)
        return True
    except (ValueError, TypeError):
        return False


def deduplicate_and_clean(
    records: List[Dict[str, Any]],
    min_prompt_len: int = 15,
    max_prompt_len: int = 4096,
    minhash_threshold: float = 0.85,
    num_perm: int = 64
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filters, deduplicates, and validates data records."""
    minhash = MinHash(num_perm=num_perm)
    exact_hashes: Set[str] = set()
    signatures: List[List[int]] = []
    cleaned_records: List[Dict[str, Any]] = []

    stats = {
        "initial": len(records),
        "exact_duplicates_dropped": 0,
        "near_duplicates_dropped": 0,
        "length_rejected": 0,
        "invalid_json_rejected": 0,
        "accepted": 0
    }

    for record in records:
        instruction = clean_text(record.get("instruction", ""))
        inp = clean_text(record.get("input", ""))
        output = record.get("output", "").strip()

        combined_prompt = f"{instruction} {inp}".strip()

        # 1. Length validation
        if len(combined_prompt) < min_prompt_len or len(combined_prompt) > max_prompt_len:
            stats["length_rejected"] += 1
            continue

        # 2. Output structure validation
        if not is_valid_json_output(output):
            stats["invalid_json_rejected"] += 1
            continue

        # 3. Exact duplicate check (SHA-256 of combined text)
        full_hash = hashlib.sha256(f"{combined_prompt}###{output}".encode("utf-8")).hexdigest()
        if full_hash in exact_hashes:
            stats["exact_duplicates_dropped"] += 1
            continue

        # 4. Near-duplicate check (MinHash)
        sig = minhash.compute_signature(combined_prompt)
        is_near_dup = False
        for existing_sig in signatures:
            sim = minhash.jaccard_similarity(sig, existing_sig)
            if sim >= minhash_threshold:
                is_near_dup = True
                break

        if is_near_dup:
            stats["near_duplicates_dropped"] += 1
            continue

        # Accept record
        exact_hashes.add(full_hash)
        signatures.append(sig)
        cleaned_records.append({
            "id": record.get("id", f"clean-{len(cleaned_records):05d}"),
            "instruction": instruction,
            "input": inp,
            "output": output
        })

    stats["accepted"] = len(cleaned_records)
    return cleaned_records, stats


def main():
    parser = argparse.ArgumentParser(description="Clean and deduplicate dataset")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to config file")
    args = parser.parse_args()

    min_prompt = 15
    max_prompt = 4096
    sim_thresh = 0.85
    synthetic_dir = "data/synthetic"
    processed_dir = "data/processed"

    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            c_cfg = cfg.get("cleaning", {})
            min_prompt = c_cfg.get("min_prompt_length_chars", min_prompt)
            max_prompt = c_cfg.get("max_prompt_length_chars", max_prompt)
            sim_thresh = c_cfg.get("deduplication", {}).get("minhash_threshold", sim_thresh)
            synthetic_dir = cfg.get("dataset", {}).get("synthetic_dir", synthetic_dir)
            processed_dir = cfg.get("dataset", {}).get("processed_dir", processed_dir)

    os.makedirs(processed_dir, exist_ok=True)
    input_file = os.path.join(synthetic_dir, "synthetic_sft.jsonl")

    if not os.path.exists(input_file):
        logger.warning(f"Input file {input_file} not found. Running synthetic generator first...")
        from src.data.synthetic_gen import run_synthetic_pipeline
        run_synthetic_pipeline(1000, synthetic_dir)

    raw_records = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_records.append(json.loads(line))

    logger.info(f"Loaded {len(raw_records)} records for cleaning and deduplication...")
    cleaned_records, stats = deduplicate_and_clean(
        raw_records,
        min_prompt_len=min_prompt,
        max_prompt_len=max_prompt,
        minhash_threshold=sim_thresh
    )

    clean_output = os.path.join(processed_dir, "cleaned_sft.jsonl")
    with open(clean_output, "w", encoding="utf-8") as f:
        for r in cleaned_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    logger.info("Cleaning and Deduplication Summary:")
    for k, v in stats.items():
        logger.info(f"  • {k}: {v}")
    logger.info(f"Cleaned dataset saved to: {clean_output}")


if __name__ == "__main__":
    main()
