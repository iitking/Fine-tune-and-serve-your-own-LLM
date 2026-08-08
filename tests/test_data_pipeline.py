"""
Unit Tests for Data Pipeline
"""

import json
import pytest
from src.data.clean_dedup import (
    clean_text,
    is_valid_json_output,
    MinHash,
    deduplicate_and_clean
)
from src.data.format_chat import (
    format_record_to_chatml,
    split_and_verify_leakage
)


def test_clean_text_pii_and_html():
    raw = "<p>User card: 4111-2222-3333-4444 and SSN: 123-45-6789.   Extra    spaces.</p>"
    cleaned = clean_text(raw)
    assert "[REDACTED_CC]" in cleaned
    assert "[REDACTED_SSN]" in cleaned
    assert "<p>" not in cleaned
    assert "Extra spaces." in cleaned


def test_is_valid_json_output():
    assert is_valid_json_output('{"name": "Alice", "age": 30}') is True
    assert is_valid_json_output('{"broken": ') is False
    assert is_valid_json_output('Plain text response') is False


def test_minhash_near_duplicate():
    mh = MinHash(num_perm=64)
    t1 = "Dr. Sarah Lin is the Principal Scientist at BioTech Innovations in Seattle."
    t2 = "Dr. Sarah Lin is a Principal Scientist at BioTech Innovations in Seattle."
    t3 = "Marcus Chen works as a DevOps Engineer deploying Kubernetes clusters in London."

    sig1 = mh.compute_signature(t1)
    sig2 = mh.compute_signature(t2)
    sig3 = mh.compute_signature(t3)

    sim_near = mh.jaccard_similarity(sig1, sig2)
    sim_diff = mh.jaccard_similarity(sig1, sig3)

    assert sim_near > 0.55
    assert sim_diff < 0.20


def test_deduplicate_and_clean():
    records = [
        {
            "id": "1",
            "instruction": "Extract JSON details from context.",
            "input": "User Alice is 28 years old.",
            "output": '{"name": "Alice", "age": 28}'
        },
        # Exact duplicate
        {
            "id": "2",
            "instruction": "Extract JSON details from context.",
            "input": "User Alice is 28 years old.",
            "output": '{"name": "Alice", "age": 28}'
        },
        # Invalid JSON output
        {
            "id": "3",
            "instruction": "Extract JSON details from context.",
            "input": "User Bob is 40.",
            "output": 'Here is Bob: age 40'
        }
    ]

    cleaned, stats = deduplicate_and_clean(records, min_prompt_len=5, minhash_threshold=0.90)
    assert len(cleaned) == 1
    assert stats["exact_duplicates_dropped"] == 1
    assert stats["invalid_json_rejected"] == 1
    assert stats["accepted"] == 1


def test_chatml_formatting():
    record = {
        "id": "item-001",
        "instruction": "Extract customer details.",
        "input": "Customer John Doe.",
        "output": '{"customer": "John Doe"}'
    }
    chatml = format_record_to_chatml(record)
    assert "messages" in chatml
    assert len(chatml["messages"]) == 3
    assert chatml["messages"][0]["role"] == "system"
    assert chatml["messages"][1]["role"] == "user"
    assert "Customer John Doe." in chatml["messages"][1]["content"]
    assert chatml["messages"][2]["role"] == "assistant"
    assert chatml["messages"][2]["content"] == '{"customer": "John Doe"}'


def test_zero_leakage_split():
    records = [
        format_record_to_chatml({
            "id": f"item-{i}",
            "instruction": f"Instruction {i}",
            "input": f"Input context {i}",
            "output": json.dumps({"idx": i})
        })
        for i in range(50)
    ]

    train, val, test = split_and_verify_leakage(records, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)
    assert len(train) == 40
    assert len(val) == 5
    assert len(test) == 5

    # Check zero intersection of prompts
    train_prompts = {item["messages"][1]["content"] for item in train}
    test_prompts = {item["messages"][1]["content"] for item in test}
    assert len(train_prompts.intersection(test_prompts)) == 0
