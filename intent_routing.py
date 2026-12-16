"""Fit supported intent classifiers and calibrate an unsupported-query gate."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from clinc150 import UNKNOWN

MAX_TOKENS = 128


def linear_head() -> LinearSVC:
    return LinearSVC(C=1, max_iter=4000, dual="auto", random_state=42)


def lexical_classifier():
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    return make_pipeline(FeatureUnion([("word", word), ("char", char)]), linear_head())


class MiniLMEncoder:
    def __init__(self, path: Path, threads: int, batch_size: int):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        options = {"local_files_only": True, "trust_remote_code": False}
        self._tokenizer = AutoTokenizer.from_pretrained(path, **options)
        self._model = AutoModel.from_pretrained(path, use_safetensors=True, **options).eval()
        self._batch_size = batch_size
        self._torch = torch

    def encode(self, texts: list[str]) -> np.ndarray:
        batches = []
        with self._torch.inference_mode():
            for start in range(0, len(texts), self._batch_size):
                inputs = self._tokenizer(
                    texts[start : start + self._batch_size],
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                )
                hidden = self._model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                normalized = self._torch.nn.functional.normalize(pooled, p=2, dim=1)
                batches.append(normalized.numpy())
        return np.concatenate(batches)


@dataclass(frozen=True)
class Scores:
    labels: np.ndarray
    margins: np.ndarray

    @classmethod
    def from_classifier(cls, classifier, features):
        decision = classifier.decision_function(features)
        if decision.ndim == 1:
            decision = np.column_stack((-decision, decision))
        best = decision.argmax(axis=1)
        runner_up = np.partition(decision, -2, axis=1)[:, -2]
        return cls(classifier.classes_[best], decision[np.arange(len(best)), best] - runner_up)


def calibrate_gate(unsupported_scores: np.ndarray, budget: float) -> float:
    """Pick the least restrictive observed threshold that honors the validation budget."""
    if (
        not 0 <= budget < 1
        or unsupported_scores.size == 0
        or not np.isfinite(unsupported_scores).all()
    ):
        raise ValueError(
            "Expected finite unsupported validation margins and a budget in [0, 1)."
        )
    allowed = math.floor(budget * unsupported_scores.size)
    return float(np.sort(unsupported_scores)[-1 - allowed])


def routing_metrics(truth: np.ndarray, scores: Scores, threshold: float) -> dict:
    supported = truth != UNKNOWN
    accepted = scores.margins > threshold
    correct = scores.labels == truth
    n_supported, n_unsupported = int(supported.sum()), int((~supported).sum())
    if not n_supported or not n_unsupported:
        raise ValueError("Evaluation requires both supported and unsupported queries.")
    supported_top1 = int((supported & correct).sum())
    correctly_routed = int((supported & correct & accepted).sum())
    wrong_supported = int((supported & ~correct & accepted).sum())
    false_routes = int((~supported & accepted).sum())
    return {
        "supported": n_supported,
        "unsupported": n_unsupported,
        "supported_top1_correct": supported_top1,
        "supported_top1_accuracy": supported_top1 / n_supported,
        "supported_correctly_routed": correctly_routed,
        "supported_correct_route_rate": correctly_routed / n_supported,
        "supported_routed_to_wrong_intent": wrong_supported,
        "supported_abstained": n_supported - correctly_routed - wrong_supported,
        "unsupported_false_routes": false_routes,
        "unsupported_false_route_rate": false_routes / n_unsupported,
        "unsupported_false_route_wilson95": wilson_interval(false_routes, n_unsupported),
        "supported_vs_unsupported_auroc": float(roc_auc_score(supported, scores.margins)),
    }


def wilson_interval(accepted: int, total: int) -> list[float]:
    """A Wilson 95% interval for a fixed gate on one evaluated split."""
    z = 1.959963984540054
    rate = accepted / total
    fixed = z * z / total
    midpoint = (rate + fixed / 2) / (1 + fixed)
    half_width = z * math.sqrt((rate * (1 - rate) + fixed / 4) / total) / (1 + fixed)
    low = 0.0 if accepted == 0 else midpoint - half_width
    high = 1.0 if accepted == total else midpoint + half_width
    return [low, high]


def routing_curve(truth: np.ndarray, scores: Scores) -> dict[str, list[float]]:
    """Sweep all distinct test thresholds descriptively, grouping tied margins."""
    order = np.argsort(-scores.margins, kind="stable")
    margins = scores.margins[order]
    endpoints = np.r_[np.flatnonzero(margins[1:] != margins[:-1]), len(order) - 1]
    supported = truth[order] != UNKNOWN
    correct = supported & (scores.labels[order] == truth[order])
    return {
        "unsupported_false_route_rate": np.r_[
            0.0, (~supported).cumsum()[endpoints] / (~supported).sum()
        ].tolist(),
        "supported_correct_route_rate": np.r_[
            0.0, correct.cumsum()[endpoints] / supported.sum()
        ].tolist(),
    }
