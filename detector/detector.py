"""Inference: load trained artifacts, score flows, explain alerts.

    det = Detector.load()
    results = det.score(df)   # df has the 41 NSL-KDD feature columns
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from detector.features import CATEGORICAL, FEATURES, transform
from detector.model import Autoencoder, reconstruction_errors

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def _source_feature(encoded_name: str) -> str:
    """'cat__service_http' -> 'service', 'log__src_bytes' -> 'src_bytes'."""
    name = encoded_name.split("__", 1)[1]
    for c in CATEGORICAL:
        if name.startswith(c + "_"):
            return c
    return name


@dataclass
class Score:
    score: float
    is_anomaly: bool
    # Original feature -> share of the reconstruction error it caused (top few, sums to <= 1).
    top_features: dict[str, float] = field(default_factory=dict)


class Detector:
    def __init__(self, model: Autoencoder, preprocessor, meta: dict):
        self.model, self.pre, self.meta = model, preprocessor, meta
        self.threshold: float = meta["threshold"]
        names = meta["feature_names"]
        sources = [_source_feature(n) for n in names]
        self._groups = sorted(set(sources), key=sources.index)
        # (n_encoded, n_groups) 0/1 matrix: sums one-hot columns back into their source feature.
        self._group_matrix = np.zeros((len(names), len(self._groups)), dtype=np.float32)
        for i, s in enumerate(sources):
            self._group_matrix[i, self._groups.index(s)] = 1.0

    @classmethod
    def load(cls, path: Path = ARTIFACTS) -> "Detector":
        meta = json.loads((path / "detector.json").read_text())
        model = Autoencoder(meta["n_features"])
        model.load_state_dict(torch.load(path / "autoencoder.pt", weights_only=True))
        model.eval()
        return cls(model, joblib.load(path / "preprocessor.joblib"), meta)

    def errors(self, df: pd.DataFrame) -> np.ndarray:
        """Per-encoded-feature squared error, shape (n, n_features)."""
        x = torch.from_numpy(transform(self.pre, df))
        return reconstruction_errors(self.model, x).numpy()

    def score(self, df: pd.DataFrame, top_k: int = 5) -> list[Score]:
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")
        err = self.errors(df)
        scores = err.mean(1)
        by_feature = err @ self._group_matrix  # (n, n_groups)
        shares = by_feature / np.maximum(by_feature.sum(1, keepdims=True), 1e-12)
        out = []
        for s, row in zip(scores, shares):
            top = np.argsort(row)[::-1][:top_k]
            out.append(Score(float(s), bool(s > self.threshold),
                             {self._groups[j]: round(float(row[j]), 3) for j in top}))
        return out
