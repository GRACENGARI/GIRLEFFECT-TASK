"""
Quick results viewer — prints a nicely formatted table of eval results.
Run: python evaluation/view_results.py

Also useful for copy-pasting into slides.
"""

import json
from pathlib import Path

REPORT_PATH = Path(__file__).parent / "results" / "eval_report.json"


def print_results():
    if not REPORT_PATH.exists():
        print("No results found. Run: python evaluation/evaluate.py first.")
        return

    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)

    print("\n" + "=" * 70)
    print("  AMARA — EVALUATION REPORT")
    print(f"  Generated: {report['generated_at']}")
    print(f"  Model: {report['model']}  |  Embeddings: {report['embedding_model']}")
    print("=" * 70)

    print(f"\n  Total questions:        {report['num_questions_total']}")
    print(f"  In-scope questions:     {report['num_questions_in_scope']}")
    print(f"  Out-of-scope questions: {report['num_questions_out_of_scope']}")

    print("\n  RAGAS METRICS")
    print("  " + "-" * 55)
    print(f"  {'Metric':<28} {'Score':>8}   {'Target':<15} {'Status'}")
    print("  " + "-" * 55)
    for metric, score in report["ragas_metrics"].items():
        target = report["targets"].get(metric, "")
        status = _pass_fail(metric, score)
        print(f"  {metric:<28} {score:>8.4f}   {target:<15} {status}")

    print("\n  CUSTOM METRICS")
    print("  " + "-" * 55)
    print(f"  {'Metric':<42} {'Score':>8}   {'Target'}")
    print("  " + "-" * 55)
    for metric, score in report["custom_metrics"].items():
        target = report["targets"].get(metric, "")
        if isinstance(score, float):
            print(f"  {metric:<42} {score:>8.4f}   {target}")
        else:
            print(f"  {metric:<42} {str(score):>8}   {target}")

    print("\n  PER-QUESTION HIGHLIGHTS")
    print("  " + "-" * 55)

    per_q = report["per_question_results"]

    # Best: highest readability in-scope
    in_scope = [r for r in per_q if r["category"] != "out_of_scope"]
    best = max(in_scope, key=lambda r: r["readability"])
    print(f"\n  Best readability (score {best['readability']}):")
    print(f"    Q: {best['question']}")
    print(f"    A: {best['answer'][:200]}…")

    # Shortest answer
    shortest = min(in_scope, key=lambda r: r["word_count"])
    print(f"\n  Shortest answer ({shortest['word_count']} words):")
    print(f"    Q: {shortest['question']}")
    print(f"    A: {shortest['answer'][:200]}…")

    # Out-of-scope handling
    oos = [r for r in per_q if r["category"] == "out_of_scope"]
    print(f"\n  Out-of-scope handling:")
    for r in oos:
        handled = "✅ Correctly refused" if r["is_refusal"] else "❌ Incorrectly answered"
        print(f"    {handled} — {r['question']}")

    print("\n" + "=" * 70)


def _pass_fail(metric: str, score: float) -> str:
    thresholds = {
        "faithfulness":              0.85,
        "answer_relevancy":          0.80,
        "context_precision":         0.75,
        "context_recall":            0.70,
        "refusal_rate_out_of_scope": 1.0,
        "in_scope_answer_rate":      0.95,
        "avg_flesch_reading_ease":   60.0,
    }
    if metric not in thresholds:
        return ""
    passed = score >= thresholds[metric]
    return "✅ PASS" if passed else "❌ BELOW TARGET"


if __name__ == "__main__":
    print_results()
