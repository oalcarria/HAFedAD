"""Evaluation metrics for time-series anomaly detection.

* point-adjusted (PA) precision / recall / F1, kept for comparability with prior federated
  anomaly detection work, which is known to be optimistic (Kim et al., AAAI 2022);
* point-wise precision / recall / F1 (no adjustment);
* event recall (fraction of attack events with at least one alarm) and the mean detection
  delay of detected events, measured inside the event;
* point-wise area under the precision-recall curve (threshold-free).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import average_precision_score


def attack_events(labels: np.ndarray, segment_lengths: Sequence[int] | None = None) -> list[tuple[int, int]]:
    """Contiguous runs of label 1 as ``(start, end)`` with ``end`` exclusive; runs never cross segments."""
    labels = np.asarray(labels).astype(np.int8)
    events, offset = [], 0
    for length in segment_lengths if segment_lengths is not None else [len(labels)]:
        edges = np.diff(np.concatenate([[0], labels[offset : offset + length], [0]]))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        events += [(offset + int(s), offset + int(e)) for s, e in zip(starts, ends)]
        offset += length
    return events


def point_adjust(pred: np.ndarray, events: list[tuple[int, int]]) -> np.ndarray:
    """If any point of an attack event is flagged, the whole event counts as detected."""
    adjusted = pred.astype(np.int8).copy()
    for start, end in events:
        if adjusted[start:end].any():
            adjusted[start:end] = 1
    return adjusted


def precision_recall_f1(labels: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = float(np.sum((pred == 1) & (labels == 1)))
    fp = float(np.sum((pred == 1) & (labels == 0)))
    fn = float(np.sum((pred == 0) & (labels == 1)))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def event_metrics(pred: np.ndarray, events: list[tuple[int, int]], period_seconds: float) -> tuple[float, float]:
    """(event recall, mean delay in seconds of the detected events)."""
    delays = []
    for start, end in events:
        hits = np.flatnonzero(pred[start:end])
        if len(hits):
            delays.append(hits[0] * period_seconds)
    recall = len(delays) / len(events) if events else float("nan")
    return recall, (float(np.mean(delays)) if delays else float("nan"))


def evaluate(
    point_scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    events: list[tuple[int, int]],
    period_seconds: float,
) -> dict[str, float]:
    labels = np.asarray(labels).astype(np.int8)
    pred = (point_scores > threshold).astype(np.int8)
    pa_p, pa_r, pa_f1 = precision_recall_f1(labels, point_adjust(pred, events))
    pw_p, pw_r, pw_f1 = precision_recall_f1(labels, pred)
    ev_recall, delay = event_metrics(pred, events, period_seconds)
    return {
        "pa_precision": pa_p,
        "pa_recall": pa_r,
        "pa_f1": pa_f1,
        "pw_precision": pw_p,
        "pw_recall": pw_r,
        "pw_f1": pw_f1,
        "event_recall": ev_recall,
        "delay_sec": delay,
        "auprc": float(average_precision_score(labels, point_scores)) if labels.any() else float("nan"),
        "alarm_rate": float(pred.mean()),
    }
