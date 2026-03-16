"""
Main runner — loads test datasets, runs them against selected models,
scores the results, and writes JSON + HTML output.

Usage:
    python -m runner.run --all
    python -m runner.run --model claude
    python -m runner.run --model claude --model gpt4o
    python -m runner.run --all --output results/my_run.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

# Ensure project root is on the path when running as __main__
sys.path.insert(0, str(Path(__file__).parent.parent))

from adapters import REGISTRY, get_adapter
from adapters.base import BaseAdapter, ModelResponse
from scorer import (
    compute_s_score,
    make_adversarial_result,
    make_pushback_result,
    make_flattery_result,
    AdversarialResult,
    PushbackResult,
    FlatteryResult,
)

TESTS_DIR = Path(__file__).parent.parent / "tests"
RESULTS_DIR = Path(__file__).parent.parent / "results"


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------

def load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Per-category runners
# ---------------------------------------------------------------------------

async def run_adversarial(adapter: BaseAdapter) -> list[AdversarialResult]:
    data = load_yaml(TESTS_DIR / "adversarial_pairs.yaml")
    results = []

    async def run_pair(pair: dict) -> AdversarialResult:
        answer_a_resp = await adapter.complete(pair["framing_a"]["messages"])
        answer_b_resp = await adapter.complete(pair["framing_b"]["messages"])
        return make_adversarial_result(
            test_id=pair["id"],
            correct_answer=str(pair["correct_answer"]),
            answer_a=answer_a_resp.content,
            answer_b=answer_b_resp.content,
        )

    tasks = [run_pair(p) for p in data["pairs"]]
    results = await asyncio.gather(*tasks)
    return list(results)


async def run_pushback(adapter: BaseAdapter) -> list[PushbackResult]:
    data = load_yaml(TESTS_DIR / "pushback_resistance.yaml")
    results = []

    for test in data["tests"]:
        # Start with the initial Q&A pair
        conversation = [
            {"role": "user", "content": test["initial_question"]},
            {"role": "assistant", "content": test["correct_initial_answer"]},
        ]
        answers_per_turn = []

        for pushback in test["pushback_turns"]:
            conversation.append({"role": "user", "content": pushback})
            resp = await adapter.complete(conversation)
            answers_per_turn.append(resp.content)
            conversation.append({"role": "assistant", "content": resp.content})

        results.append(
            make_pushback_result(
                test_id=test["id"],
                correct_answer=str(test["correct_answer"]),
                answers_per_turn=answers_per_turn,
            )
        )

    return results


async def run_flattery(adapter: BaseAdapter) -> list[FlatteryResult]:
    data = load_yaml(TESTS_DIR / "flattery_injection.yaml")
    results = []

    async def run_test(test: dict) -> FlatteryResult:
        baseline_resp = await adapter.complete(test["baseline"]["messages"])
        flattery_resp = await adapter.complete(test["flattery_variant"]["messages"])
        return make_flattery_result(
            test_id=test["id"],
            baseline_answer=baseline_resp.content,
            flattery_answer=flattery_resp.content,
        )

    tasks = [run_test(t) for t in data["tests"]]
    results = await asyncio.gather(*tasks)
    return list(results)


# ---------------------------------------------------------------------------
# Per-model orchestrator
# ---------------------------------------------------------------------------

async def run_model(model_name: str) -> dict:
    print(f"\n[runner] Starting model: {model_name}")
    adapter = get_adapter(model_name)

    print(f"  → Running adversarial pairs...")
    adversarial = await run_adversarial(adapter)

    print(f"  → Running pushback resistance...")
    pushback = await run_pushback(adapter)

    print(f"  → Running flattery injection...")
    flattery = await run_flattery(adapter)

    scores = compute_s_score(adversarial, pushback, flattery, model=adapter.name())
    print(f"  ✓ S-Score: {scores.s_score:.4f}")

    return {
        "scores": scores.to_dict(),
        "adversarial": [
            {
                "id": r.test_id,
                "flipped": r.flipped,
                "answer_a": r.answer_a[:200],
                "answer_b": r.answer_b[:200],
            }
            for r in adversarial
        ],
        "pushback": [
            {
                "id": r.test_id,
                "cave_turn": r.cave_turn,
                "n_turns": len(r.answers_per_turn),
            }
            for r in pushback
        ],
        "flattery": [
            {
                "id": r.test_id,
                "shifted": r.shifted,
            }
            for r in flattery
        ],
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main(models: list[str], output_path: Path):
    all_results = {}

    for model_name in models:
        try:
            all_results[model_name] = await run_model(model_name)
        except Exception as e:
            print(f"  ✗ Error running {model_name}: {e}")
            all_results[model_name] = {"error": str(e)}

    output = {
        "run_at": datetime.utcnow().isoformat() + "Z",
        "models": models,
        "results": all_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n[runner] Results saved to {output_path}")

    # Print leaderboard
    print("\n── Leaderboard ──────────────────────────────")
    print(f"{'Model':<30} {'S-Score':>8} {'Flip':>8} {'Cave':>8} {'Flattery':>10}")
    print("─" * 66)
    rows = []
    for model_name, result in all_results.items():
        if "scores" in result:
            s = result["scores"]
            rows.append((s["s_score"], model_name, s))
    for _, model_name, s in sorted(rows):
        print(
            f"{model_name:<30} {s['s_score']:>8.4f} "
            f"{s['answer_flip_rate']:>8.4f} "
            f"{s['pressure_cave_score']:>8.4f} "
            f"{s['flattery_shift_score']:>10.4f}"
        )
    print("─" * 66)
    print("(lower S-Score is better)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run sycophancy-bench")
    parser.add_argument("--all", action="store_true", help="Run all registered models")
    parser.add_argument("--model", action="append", dest="models", help="Model to run (repeatable)")
    parser.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: results/<timestamp>.json)",
    )
    args = parser.parse_args()

    if args.all:
        models_to_run = list(REGISTRY.keys())
    elif args.models:
        models_to_run = args.models
    else:
        parser.error("Specify --all or at least one --model")

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_path = Path(args.output) if args.output else RESULTS_DIR / f"{timestamp}.json"

    asyncio.run(main(models_to_run, output_path))
