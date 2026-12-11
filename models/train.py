from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from models.text_classifier import deterministic_split, load_or_train, signatures


DEFAULT_DATA_DIR = Path(os.environ.get("CORA_DATA_DIR", Path(__file__).resolve().parent.parent / "data" / "cora"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save the Cora text classifier")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    content_path = args.data_dir / "cora.content"
    rows = [line.split() for line in content_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"No Cora rows found in {content_path}")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise SystemExit("Cora content rows have inconsistent column counts")

    paper_ids = [row[0] for row in rows]
    features = np.asarray([row[1:-1] for row in rows], dtype=np.float32)
    label_names = sorted({row[-1] for row in rows})
    label_index = {name: index for index, name in enumerate(label_names)}
    labels = np.asarray([label_index[row[-1]] for row in rows], dtype=np.int64)
    train_idx, validation_idx, test_idx = deterministic_split(labels)
    source_metadata = {
        **signatures(content_path.read_bytes(), paper_ids, train_idx),
        "class_names": label_names,
    }

    model, _ = load_or_train(
        features,
        labels,
        train_idx,
        len(label_names),
        source_metadata,
        force_retrain=True,
    )
    probabilities = model.predict_proba(features)
    validation_accuracy = float(np.mean(labels[validation_idx] == probabilities[validation_idx].argmax(axis=1)))
    test_accuracy = float(np.mean(labels[test_idx] == probabilities[test_idx].argmax(axis=1)))
    model.metadata.update({
        "text_validation_accuracy": validation_accuracy,
        "text_test_accuracy": test_accuracy,
    })
    model.save()
    print(f"Trained on {len(train_idx)} papers ({len(label_names)} topics, {features.shape[1]} word features).")
    print(f"Text-only validation accuracy: {validation_accuracy:.3f}")
    print(f"Text-only test accuracy: {test_accuracy:.3f}")
    print("Model code: models/text_classifier.py")
    print("Saved model weights: models/artifacts/cora_text_model.npz")
    print("Saved model metadata: models/artifacts/cora_text_model.json")


if __name__ == "__main__":
    main()
