from __future__ import annotations

import os
import logging
import tarfile
import urllib.request
from contextlib import asynccontextmanager
from collections import deque
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from models.belief_propagation import infer_graph
from models.text_classifier import TextClassifier, deterministic_split, load_or_train, signatures


ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CORA_DATA_DIR", ROOT.parent / "data" / "cora"))
DATA_URL = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"
SEED = 42
MAX_GRAPH_NODES = 140
logger = logging.getLogger(__name__)


class CoraData:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self.id_to_idx: dict[str, int] = {}
        self.features = np.empty((0, 0), dtype=np.float32)
        self.labels = np.empty(0, dtype=np.int64)
        self.label_names: list[str] = []
        self.adj: list[list[int]] = []
        self.train_idx = np.empty(0, dtype=np.int64)
        self.val_idx = np.empty(0, dtype=np.int64)
        self.test_idx = np.empty(0, dtype=np.int64)
        self.probabilities = np.empty((0, 0), dtype=np.float64)
        self.model: TextClassifier | None = None
        self.model_reused = False
        self.metrics: dict[str, float] = {}
        self.loaded_from = ""

    def load(self) -> None:
        self._ensure_files()
        content = DATA_DIR / "cora.content"
        cites = DATA_DIR / "cora.cites"
        rows: list[list[str]] = []
        with content.open(encoding="utf-8") as file:
            for line_no, line in enumerate(file, start=1):
                parts = line.split()
                if len(parts) < 3:
                    raise ValueError(f"Malformed cora.content row {line_no}")
                rows.append(parts)

        feature_count = len(rows[0]) - 2
        if feature_count < 1 or any(len(row) != feature_count + 2 for row in rows):
            raise ValueError("Cora content rows must have a consistent number of features")
        self.ids = [row[0] for row in rows]
        self.id_to_idx = {paper_id: i for i, paper_id in enumerate(self.ids)}
        if len(self.id_to_idx) != len(self.ids):
            raise ValueError("Cora content contains duplicate paper IDs")
        self.features = np.asarray([row[1:-1] for row in rows], dtype=np.float32)
        raw_labels = [row[-1] for row in rows]
        self.label_names = sorted(set(raw_labels))
        label_to_idx = {label: i for i, label in enumerate(self.label_names)}
        self.labels = np.asarray([label_to_idx[label] for label in raw_labels], dtype=np.int64)

        neighbor_sets: list[set[int]] = [set() for _ in self.ids]
        with cites.open(encoding="utf-8") as file:
            for line_no, line in enumerate(file, start=1):
                parts = line.split()
                if len(parts) != 2:
                    continue
                left, right = parts
                if left not in self.id_to_idx or right not in self.id_to_idx:
                    continue
                u, v = self.id_to_idx[left], self.id_to_idx[right]
                if u != v:
                    neighbor_sets[u].add(v)
                    neighbor_sets[v].add(u)
        self.adj = [sorted(neighbors) for neighbors in neighbor_sets]
        self.train_idx, self.val_idx, self.test_idx = deterministic_split(self.labels, seed=SEED)
        self._train_text_model()
        self.loaded_from = str(DATA_DIR)

    def _ensure_files(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if (DATA_DIR / "cora.content").exists() and (DATA_DIR / "cora.cites").exists():
            return
        archive = DATA_DIR / "cora.tgz"
        try:
            with urllib.request.urlopen(DATA_URL, timeout=30) as response:
                archive.write_bytes(response.read())
            with tarfile.open(fileobj=BytesIO(archive.read_bytes()), mode="r:gz") as tar:
                members = {Path(member.name).name: member for member in tar.getmembers()}
                for filename in ("cora.content", "cora.cites"):
                    member = members.get(filename)
                    if member is None:
                        raise ValueError(f"Dataset archive is missing {filename}")
                    source = tar.extractfile(member)
                    if source is None:
                        raise ValueError(f"Could not read {filename} from dataset archive")
                    (DATA_DIR / filename).write_bytes(source.read())
        except Exception as exc:
            raise RuntimeError(
                f"Could not download Cora into {DATA_DIR}. Put cora.content and cora.cites "
                "there, or set CORA_DATA_DIR to the folder containing them. "
                f"Download source: {DATA_URL}. Error: {exc}"
            ) from exc

    def _train_text_model(self) -> None:
        content_bytes = (DATA_DIR / "cora.content").read_bytes()
        source_metadata = {
            **signatures(content_bytes, self.ids, self.train_idx),
            "class_names": self.label_names,
        }
        self.model, self.model_reused = load_or_train(
            self.features,
            self.labels,
            self.train_idx,
            len(self.label_names),
            source_metadata,
        )
        if self.model_reused:
            logger.info("Loaded trained classifier from models/artifacts/cora_text_model.npz")
        else:
            logger.info("Trained classifier and saved it to models/artifacts/cora_text_model.npz")
        self.probabilities = self.model.predict_proba(self.features)
        self.metrics = {
            "text_validation_accuracy": float(np.mean(self.labels[self.val_idx] == self.probabilities[self.val_idx].argmax(1))),
            "text_test_accuracy": float(np.mean(self.labels[self.test_idx] == self.probabilities[self.test_idx].argmax(1))),
        }
        self.model.metadata.update(self.metrics)
        self.model.save()

    @property
    def edge_count(self) -> int:
        return sum(map(len, self.adj)) // 2

    def _prediction(self, idx: int) -> dict[str, Any]:
        probs = self.probabilities[idx]
        return {
            "paper_id": self.ids[idx],
            "predicted_topic": self.label_names[int(probs.argmax())],
            "probabilities": [float(value) for value in probs],
        }

    def graph(self, center_id: str, hops: int = 1) -> dict[str, Any]:
        if center_id not in self.id_to_idx:
            raise KeyError(center_id)
        center = self.id_to_idx[center_id]
        hops = min(max(hops, 1), 2)
        included = {center}
        frontier = deque([(center, 0)])
        while frontier and len(included) < MAX_GRAPH_NODES:
            node, depth = frontier.popleft()
            if depth >= hops:
                continue
            neighbors = sorted(self.adj[node], key=lambda n: (-len(self.adj[n]), self.ids[n]))
            for neighbor in neighbors:
                if neighbor not in included:
                    included.add(neighbor)
                    frontier.append((neighbor, depth + 1))
                    if len(included) >= MAX_GRAPH_NODES:
                        break
        ordered = sorted(included, key=lambda n: self.ids[n])
        node_items = []
        for idx in ordered:
            pred = self._prediction(idx)
            node_items.append({
                "id": self.ids[idx],
                "topic": pred["predicted_topic"],
                "confidence": max(pred["probabilities"]),
                "is_center": idx == center,
                "is_training_label": idx in set(self.train_idx.tolist()),
                "known_topic": self.label_names[int(self.labels[idx])] if idx in set(self.train_idx.tolist()) else None,
            })
        node_set = set(ordered)
        edges = [
            {"source": self.ids[u], "target": self.ids[v]}
            for u in ordered for v in self.adj[u]
            if v in node_set and u < v
        ]
        return {"center_id": center_id, "nodes": node_items, "edges": edges, "truncated": len(included) >= MAX_GRAPH_NODES}

    def infer(self, center_id: str, beta: float, iterations: int) -> dict[str, Any]:
        if center_id not in self.id_to_idx:
            raise KeyError(center_id)
        beta = min(max(float(beta), 0.0), 2.0)
        iterations = min(max(int(iterations), 1), 20)
        target = self.id_to_idx[center_id]
        result = infer_graph(
            probabilities=self.probabilities,
            labels=self.labels,
            train_idx=self.train_idx,
            adjacency=self.adj,
            target_idx=target,
            beta=beta,
            iterations=iterations,
        )
        trace = result["trace"]
        if not trace:
            return self._empty_inference(center_id, iterations)
        for point in trace:
            point["predicted_topic"] = self.label_names[point.pop("predicted_index")]
        final = np.asarray(trace[-1]["probabilities"])
        graph_predictions = result["graph_test_predictions"]
        graph_test_accuracy = float(np.mean(self.labels[self.test_idx] == graph_predictions[self.test_idx]))
        neighbors = sorted(self.adj[target], key=lambda idx: (-self.probabilities[idx].max(), self.ids[idx]))[:12]
        return {
            "paper_id": center_id,
            "text_probabilities": [float(value) for value in self.probabilities[target]],
            "trace": trace,
            "predicted_topic": self.label_names[int(final.argmax())],
            "known_topic": self.label_names[int(self.labels[target])] if target in set(self.test_idx.tolist()) else None,
            "neighbors": [self._prediction(idx) for idx in neighbors],
            "beta": beta,
            "iterations": iterations,
            "graph_test_accuracy": graph_test_accuracy,
        }

    def _empty_inference(self, center_id: str, iterations: int) -> dict[str, Any]:
        pred = self._prediction(self.id_to_idx[center_id])
        return {"paper_id": center_id, "text_probabilities": pred["probabilities"], "trace": [], "predicted_topic": pred["predicted_topic"], "known_topic": None, "neighbors": [], "beta": 0.0, "iterations": iterations}


data = CoraData()


@asynccontextmanager
async def lifespan(_: FastAPI):
    data.load()
    yield


app = FastAPI(title="Cora Graphical Model Lab", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8080", "http://127.0.0.1:8080"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class InferenceRequest(BaseModel):
    paper_id: str
    beta: float = Field(default=0.8, ge=0.0, le=2.0)
    iterations: int = Field(default=8, ge=1, le=20)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/state")
def state() -> dict[str, Any]:
    if not data.ids:
        raise HTTPException(status_code=503, detail="Dataset is loading")
    return {
        "dataset": "Cora",
        "paper_count": len(data.ids),
        "edge_count": data.edge_count,
        "feature_count": int(data.features.shape[1]),
        "topics": data.label_names,
        "train_count": len(data.train_idx),
        "validation_count": len(data.val_idx),
        "test_count": len(data.test_idx),
        "metrics": data.metrics,
        "default_paper_id": data.ids[int(data.test_idx[0])],
        "model": "Multiclass logistic regression (word features) + pairwise Potts MRF (loopy BP)",
        "model_artifact": "models/artifacts/cora_text_model.npz",
        "model_reused": data.model_reused,
    }


@app.get("/api/papers/search")
def search_papers(q: str = "") -> dict[str, list[dict[str, Any]]]:
    query = q.strip()
    if not query:
        indices = data.test_idx[:30]
    else:
        matches = [i for i, paper_id in enumerate(data.ids) if query.lower() in paper_id.lower()]
        indices = np.asarray(matches[:30], dtype=np.int64)
    items = []
    for idx in indices:
        item = data._prediction(int(idx))
        item["known_topic"] = data.label_names[int(data.labels[idx])] if idx in set(data.test_idx.tolist()) else None
        items.append(item)
    return {"papers": items}


@app.get("/api/graph")
def graph(paper_id: str, hops: int = 1) -> dict[str, Any]:
    try:
        return data.graph(paper_id, hops)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown Cora paper ID") from None


@app.post("/api/infer")
def infer(request: InferenceRequest) -> dict[str, Any]:
    try:
        return data.infer(request.paper_id, request.beta, request.iterations)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown Cora paper ID") from None
