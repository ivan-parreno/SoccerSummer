"""Utilidades mínimas de anotación / dibujo de detecciones."""

from __future__ import annotations

import copy
from typing import Any


def tag_auto_detections(detections: list[dict]) -> list[dict]:
    tagged = []
    for i, d in enumerate(detections):
        item = copy.deepcopy(d)
        item["id"] = f"auto_{i}"
        item["source"] = "auto"
        item["klass"] = "player"
        tagged.append(item)
    return tagged


def draw_annotations_overlay(
    bgr,
    detections: list[dict],
    highlight_id: str | None = None,
):
    import cv2

    out = bgr.copy()
    colors = {
        ("fluorescent", "player"): (0, 255, 0),
        ("white_black", "player"): (255, 255, 0),
        ("ball", "ball"): (0, 140, 255),
    }
    for d in detections:
        team = d.get("team", "white_black")
        klass = d.get("klass", "player")
        key = (team, klass) if klass == "ball" else (team, "player")
        color = colors.get(key, (200, 200, 200))
        if klass == "ball" or team == "ball":
            color = colors[("ball", "ball")]
        if d.get("source") == "interpolated":
            color = (0, 255, 255)
        x, y, w, h = int(d["x"]), int(d["y"]), int(d["w"]), int(d["h"])
        thickness = 3 if d.get("id") == highlight_id else 2
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        cx, cy = int(d["cx"]), int(d["cy"])
        cv2.circle(out, (cx, cy), 5, color, -1)
    return out
