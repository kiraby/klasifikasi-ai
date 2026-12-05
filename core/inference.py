"""Prediksi, penentuan label, dan konsensus empat model."""

import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.config import AMBIGU_CONFIDENCE, LABEL_AI, LABEL_AMBIGU, LABEL_REAL, Scenario


@dataclass
class Prediction:
    scenario: Scenario
    prob_ai: float
    latency_ms: float
    model_file: str

    @property
    def prob_real(self) -> float:
        return 1.0 - self.prob_ai

    @property
    def label(self) -> str:
        return decide_label(self.prob_ai, self.scenario.threshold)


def decide_label(prob_ai: float, threshold: float) -> str:
    if max(prob_ai, 1.0 - prob_ai) < AMBIGU_CONFIDENCE:
        return LABEL_AMBIGU
    return LABEL_AI if prob_ai >= threshold else LABEL_REAL


def predict(model, batch: np.ndarray, scenario: Scenario, model_file: str) -> Prediction:
    """Waktu inferensi hanya mengukur model.predict."""
    start = time.perf_counter()
    prob_ai = float(model.predict(batch, verbose=0)[0][0])
    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    return Prediction(scenario, prob_ai, latency_ms, model_file)


def consensus(predictions: list[Prediction]) -> tuple[str | None, dict[str, int]]:
    """Mengembalikan (label mayoritas, jumlah per label). Label None jika seri, mis. 2 lawan 2."""
    counts = Counter(p.label for p in predictions)
    ranked = counts.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None, dict(counts)
    return ranked[0][0], dict(counts)


def to_dataframe(predictions: list[Prediction], image_name: str, condition: str) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Nama Berkas": image_name,
            "Kondisi Citra": condition,
            "Skenario": p.scenario.name,
            "Threshold": p.scenario.threshold,
            "Keputusan": p.label,
            "Probabilitas AI (%)": round(p.prob_ai * 100, 2),
            "Probabilitas Real (%)": round(p.prob_real * 100, 2),
            "Waktu Inferensi (ms)": p.latency_ms,
            "Berkas Model": p.model_file,
        }
        for p in predictions
    ])
