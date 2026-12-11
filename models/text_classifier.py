from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_FILE = ARTIFACT_DIR / "cora_text_model.npz"
METADATA_FILE = ARTIFACT_DIR / "cora_text_model.json"


def deterministic_split(
    labels: np.ndarray,
    seed: int = 42,
    train_per_class: int = 20,
    validation_count: int = 500,
    test_count: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train: list[int] = []
    remaining: list[int] = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        rng.shuffle(members)
        if len(members) < train_per_class:
            raise ValueError(f"Topic {label} has fewer than {train_per_class} training examples")
        train.extend(members[:train_per_class].tolist())
        remaining.extend(members[train_per_class:].tolist())
    rng.shuffle(remaining)
    if len(remaining) < validation_count + test_count:
        raise ValueError("Cora does not contain enough non-training examples for the requested split")
    return (
        np.asarray(train, dtype=np.int64),
        np.asarray(remaining[:validation_count], dtype=np.int64),
        np.asarray(remaining[validation_count : validation_count + test_count], dtype=np.int64),
    )


def signatures(content_bytes: bytes, paper_ids: list[str], train_idx: np.ndarray) -> dict[str, Any]:
    training_ids = "\n".join(paper_ids[int(i)] for i in train_idx).encode("utf-8")
    return {
        "content_sha256": hashlib.sha256(content_bytes).hexdigest(),
        "training_ids_sha256": hashlib.sha256(training_ids).hexdigest(),
        "seed": 42,
        "train_count": int(len(train_idx)),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


class TextClassifier:
    """Multiclass logistic regression trained with regularized Adam updates."""

    def __init__(self, weights: np.ndarray, bias: np.ndarray, metadata: dict[str, Any]):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = np.asarray(bias, dtype=np.float64)
        self.metadata = metadata

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: np.ndarray,
        train_idx: np.ndarray,
        class_count: int,
        metadata: dict[str, Any],
        epochs: int = 1200,
        learning_rate: float = 0.03,
        l2: float = 0.001,
    ) -> "TextClassifier":
        x = np.asarray(features[train_idx], dtype=np.float64)
        y = np.asarray(labels[train_idx], dtype=np.int64)
        examples, feature_count = x.shape
        target = np.eye(class_count, dtype=np.float64)[y]
        weights = np.zeros((feature_count, class_count), dtype=np.float64)
        bias = np.zeros(class_count, dtype=np.float64)
        first_w = np.zeros_like(weights)
        second_w = np.zeros_like(weights)
        first_b = np.zeros_like(bias)
        second_b = np.zeros_like(bias)
        beta1, beta2 = 0.9, 0.999
        epsilon = 1e-8

        for step in range(1, epochs + 1):
            probabilities = _softmax(x @ weights + bias)
            error = (probabilities - target) / examples
            grad_w = x.T @ error + l2 * weights
            grad_b = error.sum(axis=0)

            first_w = beta1 * first_w + (1 - beta1) * grad_w
            second_w = beta2 * second_w + (1 - beta2) * (grad_w * grad_w)
            first_b = beta1 * first_b + (1 - beta1) * grad_b
            second_b = beta2 * second_b + (1 - beta2) * (grad_b * grad_b)
            corrected_first_w = first_w / (1 - beta1**step)
            corrected_second_w = second_w / (1 - beta2**step)
            corrected_first_b = first_b / (1 - beta1**step)
            corrected_second_b = second_b / (1 - beta2**step)
            weights -= learning_rate * corrected_first_w / (np.sqrt(corrected_second_w) + epsilon)
            bias -= learning_rate * corrected_first_b / (np.sqrt(corrected_second_b) + epsilon)

        metadata = {
            **metadata,
            "algorithm": "multiclass_logistic_regression",
            "optimizer": "Adam",
            "epochs": epochs,
            "learning_rate": learning_rate,
            "l2": l2,
            "feature_count": int(feature_count),
            "class_count": int(class_count),
        }
        return cls(weights, bias, metadata)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        return _softmax(x @ self.weights + self.bias)

    def save(self, model_file: Path = MODEL_FILE, metadata_file: Path = METADATA_FILE) -> None:
        model_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(model_file, weights=self.weights, bias=self.bias)
        metadata_file.write_text(json.dumps(self.metadata, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_if_current(
        cls,
        expected: dict[str, Any],
        model_file: Path = MODEL_FILE,
        metadata_file: Path = METADATA_FILE,
    ) -> "TextClassifier | None":
        if not model_file.is_file() or not metadata_file.is_file():
            return None
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            if any(metadata.get(key) != value for key, value in expected.items()):
                return None
            with np.load(model_file, allow_pickle=False) as stored:
                weights = stored["weights"]
                bias = stored["bias"]
            if weights.shape != (expected["feature_count"], expected["class_count"]):
                return None
            return cls(weights, bias, metadata)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return None


def load_or_train(
    features: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    class_count: int,
    source_metadata: dict[str, Any],
    force_retrain: bool = False,
) -> tuple[TextClassifier, bool]:
    expected = {
        **source_metadata,
        "feature_count": int(features.shape[1]),
        "class_count": int(class_count),
    }
    if not force_retrain:
        stored = TextClassifier.load_if_current(expected)
        if stored is not None:
            return stored, True
    model = TextClassifier.fit(features, labels, train_idx, class_count, source_metadata)
    model.save()
    return model, False
