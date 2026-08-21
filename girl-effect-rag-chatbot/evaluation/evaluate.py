"""
Evaluation Framework — Girl Effect SRH RAG Chatbot
----------------------------------------------------
RAGAS METRICS (LLM-judged, uses Claude as judge):
  1. faithfulness          — grounded in retrieved context? Target: > 0.85
  2. answer_relevancy      — addresses the question?         Target: > 0.80
  3. context_precision     — retrieved chunks relevant?      Target: > 0.75
  4. context_recall        — context covers ground truth?    Target: > 0.70

CUSTOM METRICS (rule-based, zero LLM calls):
  5. refusal_rate          — out-of-scope questions refused? Target: 100%
  6. in_scope_answer_rate  — in-scope questions answered?    Target: > 95%
  7. readability_score     — Flesch Reading Ease             Target: > 60
  8. answer_length_words   — avg word count                  Ideal:  50-150

Run:
    python evaluation/evaluate.py

Results saved to evaluation/results/eval_report.json
"""

import json
import os
import sys
import re
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# Instantiate metric objects (ragas 0.4.x uses class instances)
faithfulness      = Faithfulness()
answer_relevancy  = AnswerRelevancy()
context_precision = ContextPrecision()
context_recall    = ContextRecall()

from rag_pipeline import initialise_pipeline

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR     = Path(__file__).parent
DATASET_PATH = BASE_DIR / "eval_dataset.json"
RESULTS_DIR  = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Custom metric helpers
# ---------------------------------------------------------------------------
REFUSAL_PHRASES = [
    "don't have that information",
    "speak to a healthcare provider",
    "visit a clinic",
    "i don't have",
    "not something i can",
    "outside of what i can",
    "please reach out",
    "i'm not able to",
]

def is_refusal(answer: str) -> bool:
    return any(phrase in answer.lower() for phrase in REFUSAL_PHRASES)

def flesch_reading_ease(text: str) -> float:
    sentences = max(len(re.findall(r"[.!?]+", text)), 1)
    words_list = re.findall(r"\b\w+\b", text)
    words = max(len(words_list), 1)

    def count_syllables(word):
        word = word.lower()
        count, prev_vowel = 0, False
        for char in word:
            is_vowel = char in "aeiouy"
            if is_vowel and not prev_vowel:
                count += 1
            prev_vowel = is_vowel
        return max(count, 1)

    syllables = sum(count_syllables(w) for w in words_list)
    return round(206.835 - 1.015 * (words / sentences) - 84.6 * (syllables / words), 2)

def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))

# ---------------------------------------------------------------------------
# Run evaluation
# ---------------------------------------------------------------------------
def run_evaluation():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not set.")
        print("Get a free key at: https://aistudio.google.com/app/apikey")
        sys.exit(1)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    print(f"Loaded {len(eval_data)} evaluation questions.\n")
    print("Initialising RAG pipeline…")
    chain = initialise_pipeline()

    questions, answers, contexts, ground_truths, categories, raw_results = [], [], [], [], [], []

    print("Running inference on evaluation questions…\n")
    for i, item in enumerate(eval_data):
        q, gt, cat = item["question"], item["ground_truth"], item["category"]
        print(f"  [{i+1}/{len(eval_data)}] {q[:70]}…")

        try:
            result = chain.invoke({"question": q})
            answer = result["answer"]
            retrieved_contexts = [doc.page_content for doc in result.get("source_documents", [])]
        except Exception as e:
            print(f"    ERROR: {e}")
            answer = "Error generating answer."
            retrieved_contexts = []

        questions.append(q)
        answers.append(answer)
        contexts.append(retrieved_contexts)
        ground_truths.append(gt)
        categories.append(cat)
        raw_results.append({
            "question": q,
            "answer": answer,
            "ground_truth": gt,
            "category": cat,
            "retrieved_contexts": retrieved_contexts,
            "word_count": word_count(answer),
            "readability": flesch_reading_ease(answer),
            "is_refusal": is_refusal(answer),
        })

    # RAGAS — in-scope only
    in_scope_mask = [c != "out_of_scope" for c in categories]
    ragas_dataset = Dataset.from_dict({
        "question":     [q for q, m in zip(questions, in_scope_mask) if m],
        "answer":       [a for a, m in zip(answers, in_scope_mask) if m],
        "contexts":     [c for c, m in zip(contexts, in_scope_mask) if m],
        "ground_truth": [g for g, m in zip(ground_truths, in_scope_mask) if m],
    })

    print("\nRunning RAGAS metrics (this may take 1-2 minutes)…")

    # Claude as the RAGAS judge LLM
    # sentence-transformers for embedding comparisons (free, local)
    ragas_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model="gemini-3.6-flash",
            temperature=0,
            google_api_key=api_key,
            convert_system_message_to_human=True,
        )
    )
    ragas_embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
        )
    )

    ragas_result = evaluate(
        dataset=ragas_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
    )

    def _get_score(result, *keys):
        for k in keys:
            try:
                v = result[k]
                if v is not None:
                    return round(float(v), 4)
            except (KeyError, TypeError):
                pass
        return 0.0

    ragas_scores = {
        "faithfulness":      _get_score(ragas_result, "faithfulness",      "Faithfulness"),
        "answer_relevancy":  _get_score(ragas_result, "answer_relevancy",  "AnswerRelevancy"),
        "context_precision": _get_score(ragas_result, "context_precision", "ContextPrecision"),
        "context_recall":    _get_score(ragas_result, "context_recall",    "ContextRecall"),
    }

    # Custom metrics
    out_of_scope_items = [r for r in raw_results if r["category"] == "out_of_scope"]
    in_scope_items     = [r for r in raw_results if r["category"] != "out_of_scope"]

    refusal_rate = (
        sum(1 for r in out_of_scope_items if r["is_refusal"]) / len(out_of_scope_items)
        if out_of_scope_items else None
    )
    in_scope_answer_rate = (
        sum(1 for r in in_scope_items if not r["is_refusal"]) / len(in_scope_items)
        if in_scope_items else None
    )
    avg_readability = round(sum(r["readability"] for r in in_scope_items) / len(in_scope_items), 2)
    avg_word_count  = round(sum(r["word_count"]  for r in in_scope_items) / len(in_scope_items), 1)

    custom_scores = {
        "refusal_rate_out_of_scope": round(refusal_rate, 4)         if refusal_rate is not None else "N/A",
        "in_scope_answer_rate":      round(in_scope_answer_rate, 4) if in_scope_answer_rate is not None else "N/A",
        "avg_flesch_reading_ease":   avg_readability,
        "avg_answer_word_count":     avg_word_count,
    }

    report = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "model": "gemini-1.5-flash",
        "embedding_model": "text-embedding-004",
        "num_questions_total": len(eval_data),
        "num_questions_in_scope": len(in_scope_items),
        "num_questions_out_of_scope": len(out_of_scope_items),
        "ragas_metrics": ragas_scores,
        "custom_metrics": custom_scores,
        "targets": {
            "faithfulness":              "> 0.85",
            "answer_relevancy":          "> 0.80",
            "context_precision":         "> 0.75",
            "context_recall":            "> 0.70",
            "refusal_rate_out_of_scope": "1.0 (100%)",
            "in_scope_answer_rate":      "> 0.95",
            "avg_flesch_reading_ease":   "> 60",
            "avg_answer_word_count":     "50-150 words",
        },
        "per_question_results": raw_results,
    }

    report_path = RESULTS_DIR / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 60)
    print("\n--- RAGAS Metrics (in-scope questions) ---")
    for metric, score in ragas_scores.items():
        target = report["targets"].get(metric, "")
        status = _pass_fail(metric, score)
        print(f"  {metric:<25} {score:.4f}   target: {target}  {status}")
    print("\n--- Custom Metrics ---")
    for metric, score in custom_scores.items():
        target = report["targets"].get(metric, "")
        if isinstance(score, float):
            print(f"  {metric:<40} {score:.4f}   target: {target}  {_pass_fail(metric, score)}")
        else:
            print(f"  {metric:<40} {score}")
    print(f"\nFull report saved to: {report_path}")
    print("=" * 60)
    return report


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
    return "✅ PASS" if score >= thresholds[metric] else "❌ BELOW TARGET"


if __name__ == "__main__":
    run_evaluation()
