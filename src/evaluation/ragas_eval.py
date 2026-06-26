"""
Evaluation suite using RAGAS framework.

Metrics evaluated:
- Faithfulness: Is the answer grounded in retrieved context?
- Answer Relevancy: Is the answer on-topic with the question?
- Context Precision: Are retrieved docs actually relevant?
- Context Recall: Did retrieval miss any important info?
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from loguru import logger
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)


class RAGEvaluator:
    """
    Automated evaluation pipeline using RAGAS.
    Generates a detailed report with scores for each metric.
    """

    METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        results_dir: str = "./evaluation_results",
    ):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # RAGAS uses OpenAI internally for evaluation
        self.judge_llm = ChatOpenAI(model=llm_model, temperature=0)
        self.judge_embeddings = OpenAIEmbeddings()
        logger.info("RAG Evaluator initialized")

    def build_eval_dataset(
        self,
        rag_chain,
        test_questions: List[str],
        ground_truths: Optional[List[str]] = None,
    ) -> Dataset:
        """
        Run test questions through the RAG chain and collect
        all data needed for RAGAS evaluation.
        """
        logger.info(f"Running {len(test_questions)} test questions...")

        eval_data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }

        for i, question in enumerate(test_questions):
            logger.debug(f"[{i+1}/{len(test_questions)}] {question[:60]}...")
            result = rag_chain.query(question)

            eval_data["question"].append(question)
            eval_data["answer"].append(result["answer"])
            eval_data["contexts"].append(
                [s["content"] for s in result["sources"]]
            )
            eval_data["ground_truth"].append(
                ground_truths[i] if ground_truths else ""
            )

        return Dataset.from_dict(eval_data)

    def evaluate(
        self,
        rag_chain,
        test_questions: List[str],
        ground_truths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Full evaluation pipeline. Returns scores dict and saves report.
        """
        dataset = self.build_eval_dataset(rag_chain, test_questions, ground_truths)

        logger.info("Running RAGAS evaluation...")
        metrics = self.METRICS
        if not ground_truths:
            # context_recall needs ground truth
            metrics = [faithfulness, answer_relevancy, context_precision]
            logger.warning("No ground truths provided — skipping context_recall")

        results = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=self.judge_llm,
            embeddings=self.judge_embeddings,
        )

        scores = results.to_pandas()
        summary = self._generate_summary(scores)
        self._save_report(scores, summary)

        return summary

    def _generate_summary(self, scores: pd.DataFrame) -> Dict[str, Any]:
        metric_cols = [
            c for c in scores.columns
            if c not in ("question", "answer", "contexts", "ground_truth")
        ]
        summary = {
            "timestamp": datetime.now().isoformat(),
            "num_questions": len(scores),
            "metrics": {},
        }
        for col in metric_cols:
            mean_val = float(scores[col].mean())
            summary["metrics"][col] = {
                "mean": round(mean_val, 4),
                "min": round(float(scores[col].min()), 4),
                "max": round(float(scores[col].max()), 4),
                "grade": self._grade(mean_val),
            }
        logger.success(f"Evaluation complete: {summary['metrics']}")
        return summary

    def _grade(self, score: float) -> str:
        if score >= 0.85:
            return "Excellent"
        elif score >= 0.70:
            return "Good"
        elif score >= 0.50:
            return "Fair"
        return "Needs improvement"

    def _save_report(self, scores: pd.DataFrame, summary: Dict) -> None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = self.results_dir / f"eval_{ts}.csv"
        json_path = self.results_dir / f"eval_{ts}_summary.json"

        scores.to_csv(csv_path, index=False)
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Report saved: {csv_path}")
        logger.info(f"Summary saved: {json_path}")
