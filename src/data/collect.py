"""
Data Collection Module
Loads raw datasets from Hugging Face Hub, local files, or public APIs,
and stores raw samples in data/raw/.
"""

import os
import json
import argparse
import logging
from typing import List, Dict, Any, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_local_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load records from a local JSONL file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    logger.info(f"Loaded {len(records)} records from {file_path}")
    return records


def load_hf_dataset(dataset_name: str, split: str = "train", limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load records from Hugging Face datasets."""
    try:
        from datasets import load_dataset
        logger.info(f"Downloading dataset '{dataset_name}' split='{split}' from Hugging Face...")
        ds = load_dataset(dataset_name, split=split)
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        records = [dict(item) for item in ds]
        logger.info(f"Successfully retrieved {len(records)} records from {dataset_name}")
        return records
    except ImportError:
        logger.warning("Hugging Face 'datasets' library not installed. Falling back to mock dataset.")
        return []
    except Exception as e:
        logger.error(f"Error loading HF dataset {dataset_name}: {e}")
        return []


def save_raw_dataset(records: List[Dict[str, Any]], output_path: str):
    """Save records to target JSONL file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(f"Saved {len(records)} raw records to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Collect raw dataset for LLM fine-tuning")
    parser.add_argument("--source", type=str, default="local", choices=["local", "hf"], help="Data source")
    parser.add_argument("--hf-name", type=str, default="HuggingFaceH4/no_robots", help="Hugging Face dataset identifier")
    parser.add_argument("--input-file", type=str, default="", help="Path to local file if source=local")
    parser.add_argument("--output", type=str, default="data/raw/raw_samples.jsonl", help="Target output file")
    parser.add_argument("--limit", type=int, default=1000, help="Max records to collect")
    args = parser.parse_args()

    if args.source == "hf":
        records = load_hf_dataset(args.hf_name, limit=args.limit)
    else:
        if args.input_file and os.path.exists(args.input_file):
            records = load_local_jsonl(args.input_file)
        else:
            logger.info("No input file provided. Creating initial starter seed in data/raw/")
            records = [
                {
                    "instruction": "Extract the person's name, email, and company from the following biography.",
                    "input": "Dr. Sarah Lin (sarah.lin@biotech-innovations.org) is the Principal Scientist at BioTech Innovations.",
                    "output": json.dumps({"name": "Dr. Sarah Lin", "email": "sarah.lin@biotech-innovations.org", "company": "BioTech Innovations"}, indent=2)
                }
            ]

    save_raw_dataset(records, args.output)


if __name__ == "__main__":
    main()
