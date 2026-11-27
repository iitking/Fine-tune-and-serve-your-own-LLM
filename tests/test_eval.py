"""
Unit Tests for Benchmark and LLM-Judge Evaluation
"""

import json

import pytest

from src.eval.llm_judge import judge_heuristic, run_pairwise_comparison
from src.eval.run_benchmarks import compute_json_metrics


def test_compute_json_metrics():
    gt = json.dumps({"name": "Alice", "role": "Engineer", "age": 30})
    # Perfect match
    pred_perfect = gt
    m_perfect = compute_json_metrics(pred_perfect, gt)
    assert m_perfect["valid_json"] == 1.0
    assert m_perfect["key_overlap_ratio"] == 1.0
    assert m_perfect["exact_match"] == 1.0

    # Markdown wrapped valid JSON
    pred_wrapped = f"```json\n{gt}\n```"
    m_wrapped = compute_json_metrics(pred_wrapped, gt)
    assert m_wrapped["valid_json"] == 1.0

    # Incomplete keys
    pred_partial = json.dumps({"name": "Alice"})
    m_partial = compute_json_metrics(pred_partial, gt)
    assert m_partial["valid_json"] == 1.0
    assert m_partial["key_overlap_ratio"] == pytest.approx(1 / 3, 0.01)
    assert m_partial["exact_match"] == 0.0

    # Broken JSON
    pred_broken = '{"name": "Alice", broken'
    m_broken = compute_json_metrics(pred_broken, gt)
    assert m_broken["valid_json"] == 0.0


def test_pairwise_position_swap_debiasing():
    prompt = "Extract user information into JSON."
    clean_json = '{"name": "Alice", "age": 28}'
    chatter_resp = 'Sure! Here is the JSON you requested:\n```json\n{"name": "Alice", "age": 28}\n```\nHope that helps!'

    winner = run_pairwise_comparison(prompt, clean_json, chatter_resp, judge_fn=judge_heuristic)
    assert winner == "A"  # Clean JSON should win both swap rounds
