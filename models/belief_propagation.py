from __future__ import annotations

from typing import Any

import numpy as np


def _logsumexp(values: np.ndarray, axis: int, keepdims: bool = False) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    stable_maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    result = stable_maximum + np.log(np.sum(np.exp(values - stable_maximum), axis=axis, keepdims=True))
    if keepdims:
        return result
    return np.squeeze(result, axis=axis)


def infer_graph(
    probabilities: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    adjacency: list[list[int]],
    target_idx: int,
    beta: float,
    iterations: int,
) -> dict[str, Any]:
    """Run damped loopy belief propagation on a pairwise Potts MRF."""
    n, class_count = probabilities.shape
    sources: list[int] = []
    destinations: list[int] = []
    edge_index: dict[tuple[int, int], int] = {}
    for source, neighbors in enumerate(adjacency):
        for destination in neighbors:
            edge_index[(source, destination)] = len(sources)
            sources.append(source)
            destinations.append(destination)
    if not sources:
        return {
            "trace": [],
            "posterior": probabilities.copy(),
            "graph_test_predictions": probabilities.argmax(axis=1),
        }

    source_array = np.asarray(sources, dtype=np.int64)
    destination_array = np.asarray(destinations, dtype=np.int64)
    reverse = np.asarray([edge_index[(v, u)] for u, v in zip(sources, destinations)], dtype=np.int64)
    unary = np.log(np.clip(probabilities, 1e-12, 1.0))
    unary = unary.copy()
    unary[train_idx] = -1e6
    unary[train_idx, labels[train_idx]] = 0.0
    messages = np.full((len(sources), class_count), -np.log(class_count), dtype=np.float64)
    trace: list[dict[str, Any]] = []

    for step in range(1, iterations + 1):
        incoming = np.zeros((n, class_count), dtype=np.float64)
        np.add.at(incoming, destination_array, messages)
        cavity = unary[source_array] + incoming[source_array] - messages[reverse]
        updated = np.empty_like(messages)
        for label in range(class_count):
            other = cavity.copy()
            other[:, label] = -np.inf
            updated[:, label] = np.logaddexp(cavity[:, label] + beta, _logsumexp(other, axis=1))
        updated -= _logsumexp(updated, axis=1, keepdims=True)
        updated = np.logaddexp(messages + np.log(0.55), updated + np.log(0.45))
        updated -= _logsumexp(updated, axis=1, keepdims=True)
        messages = updated

        aggregate = np.zeros((n, class_count), dtype=np.float64)
        np.add.at(aggregate, destination_array, messages)
        target_log_belief = unary[target_idx] + aggregate[target_idx]
        target_log_belief -= _logsumexp(target_log_belief, axis=0)
        belief = np.exp(target_log_belief)
        trace.append({
            "iteration": step,
            "probabilities": [float(value) for value in belief],
            "predicted_index": int(belief.argmax()),
        })

    all_log_beliefs = unary + aggregate
    all_log_beliefs -= _logsumexp(all_log_beliefs, axis=1, keepdims=True)
    return {
        "trace": trace,
        "posterior": np.exp(all_log_beliefs),
        "graph_test_predictions": all_log_beliefs.argmax(axis=1),
    }
