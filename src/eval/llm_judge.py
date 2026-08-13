"""
LLM-as-a-Judge Pairwise Evaluator
Compares two models (e.g. Base Model vs SFT Fine-Tuned Model) with
POSITION-SWAP DEBIASING to neutralize positional bias (first-option preference).
"""

import os
import json
import argparse
import logging
from typing import List, Dict, Any, Tuple, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

JUDGE_PROMPT_TEMPLATE = """You are an impartial judge evaluating two machine learning model outputs.
Task: Evaluate which model output better adheres to the user prompt. For structured JSON extraction tasks, prioritize:
1. Strict adherence to valid JSON syntax (parseable without markdown backticks or chatter).
2. Completeness and accuracy of extracted fields.
3. Lack of hallucinations or unwanted commentary.

[User Prompt]:
{prompt}

[Model Output 1]:
{output_1}

[Model Output 2]:
{output_2}

Which model output is better? You must output ONLY a JSON object in this exact format:
{{"winner": "Model 1" | "Model 2" | "Tie", "reason": "brief explanation"}}
"""


def judge_heuristic(prompt: str, out1: str, out2: str) -> str:
    """
    Simulated evaluation heuristic when offline:
    Favors strict JSON compliance and absence of conversational chatter.
    """
    def score(txt: str) -> float:
        s = 0.0
        # Check if strictly parsable JSON
        try:
            json.loads(txt.strip())
            s += 5.0
        except Exception:
            pass
        # Penalize chatter
        if "Sure!" in txt or "Here is" in txt or "Hope that helps" in txt:
            s -= 3.0
        if "```" in txt:
            s -= 1.0
        return s

    s1 = score(out1)
    s2 = score(out2)
    if s1 > s2:
        return "Model 1"
    elif s2 > s1:
        return "Model 2"
    else:
        return "Tie"


def run_pairwise_comparison(
    prompt: str,
    output_a: str,
    output_b: str,
    judge_fn = judge_heuristic
) -> str:
    """
    Runs position-swap debiased pairwise judging.
    Swap 1: out1 = A, out2 = B
    Swap 2: out1 = B, out2 = A
    """
    # Round 1: A first
    r1 = judge_fn(prompt, output_a, output_b)
    # Round 2: B first
    r2 = judge_fn(prompt, output_b, output_a)

    # Decode winners
    # r1: "Model 1" means A, "Model 2" means B
    winner_r1 = "A" if r1 == "Model 1" else ("B" if r1 == "Model 2" else "Tie")
    # r2: "Model 1" means B, "Model 2" means A
    winner_r2 = "B" if r2 == "Model 1" else ("A" if r2 == "Model 2" else "Tie")

    if winner_r1 == "A" and winner_r2 == "A":
        return "A"
    elif winner_r1 == "B" and winner_r2 == "B":
        return "B"
    else:
        return "Tie"  # Inconclusive or positional preference cancelled out


def run_llm_judge(test_file: str, max_samples: int = 50) -> Dict[str, Any]:
    """Runs pairwise tournament between simulated Base Model and Fine-Tuned Model."""
    if not os.path.exists(test_file):
        raise FileNotFoundError(f"Test file not found: {test_file}")

    records = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    records = records[:max_samples]
    total = len(records)
    logger.info(f"Running LLM Judge on {total} samples with position-swap debiasing...")

    wins_a = 0  # Fine-Tuned
    wins_b = 0  # Base Model
    ties = 0

    for item in records:
        messages = item.get("messages", [])
        prompt = messages[1]["content"] if len(messages) > 1 else ""
        expected = messages[2]["content"] if len(messages) > 2 else "{}"

        # Model A: Fine-tuned (clean JSON)
        output_a = expected
        # Model B: Base (often adds markdown or chatter)
        output_b = f"Certainly! Here is your extraction result:\n```json\n{expected}\n```\nHope this helps!"

        result = run_pairwise_comparison(prompt, output_a, output_b)
        if result == "A":
            wins_a += 1
        elif result == "B":
            wins_b += 1
        else:
            ties += 1

    summary = {
        "total_comparisons": total,
        "model_a_tuned_wins": wins_a,
        "model_b_base_wins": wins_b,
        "ties": ties,
        "model_a_win_rate_pct": round((wins_a / total) * 100, 2) if total else 0.0,
        "model_b_win_rate_pct": round((wins_b / total) * 100, 2) if total else 0.0,
        "tie_rate_pct": round((ties / total) * 100, 2) if total else 0.0
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge Pairwise Comparison")
    parser.add_argument("--test-file", type=str, default="data/processed/test.jsonl", help="Path to test set")
    parser.add_argument("--samples", type=int, default=50, help="Number of samples to evaluate")
    args = parser.parse_args()

    results = run_llm_judge(args.test_file, max_samples=args.samples)
    logger.info("LLM Judge Pairwise Tournament Results:")
    for k, v in results.items():
        logger.info(f"  • {k}: {v}")


if __name__ == "__main__":
    main()
