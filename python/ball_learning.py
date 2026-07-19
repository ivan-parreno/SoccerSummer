"""Helpers mínimos para marcar pelotas (usados por el postproceso)."""

from __future__ import annotations


def is_ball(d: dict) -> bool:
    return d.get("klass") == "ball" or d.get("team") == "ball"


def ball_priority(d: dict) -> int:
    order = {"manual": 4, "corrected": 3, "learned": 2, "auto": 1}
    return order.get(d.get("source", "auto"), 0)


def enforce_single_ball(detections: list[dict]) -> list[dict]:
    balls = [d for d in detections if is_ball(d)]
    others = [d for d in detections if not is_ball(d)]
    if len(balls) <= 1:
        return detections
    return others + [max(balls, key=ball_priority)]
