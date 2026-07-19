"""Límites de campo (líneas top/bottom) para filtrar y dibujar detecciones."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def side_of_line(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def passes_field_boundaries(
    det: dict,
    boundaries: dict | None,
    h_img: int,
    p: dict,
) -> bool:
    if not boundaries:
        return True

    top = boundaries.get("top")
    bottom = boundaries.get("bottom")
    signs = boundaries.get("signs", {})

    if top:
        x1, y1, x2, y2 = top["x1"], top["y1"], top["x2"], top["y2"]
        sign = float(signs.get("top", 1.0))
        x, y, w, h = int(det["x"]), int(det["y"]), int(det["w"]), int(det["h"])
        corners = [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
        wrong = all(sign * side_of_line(px, py, x1, y1, x2, y2) < 0 for px, py in corners)
        if wrong:
            return False
    elif p.get("line_exclude_top") is not None:
        top_y = float(p.get("line_exclude_top", 0.12)) * h_img
        if (int(det["y"]) + int(det["h"])) <= top_y:
            return False

    if bottom:
        x1, y1, x2, y2 = bottom["x1"], bottom["y1"], bottom["x2"], bottom["y2"]
        sign = float(signs.get("bottom", 1.0))
        cx, cy = float(det["cx"]), float(det["cy"])
        if sign * side_of_line(cx, cy, x1, y1, x2, y2) < 0:
            return False
    elif p.get("line_exclude_bottom") is not None:
        bottom_y = float(p.get("line_exclude_bottom", 0.93)) * h_img
        cy = float(det["cy"])
        if cy >= bottom_y or int(det["y"]) >= bottom_y:
            return False

    return True


def draw_field_boundary_lines(bgr: np.ndarray, boundaries: dict | None) -> np.ndarray:
    out = bgr.copy()
    if not boundaries:
        return out
    h, _w = bgr.shape[:2]
    top = boundaries.get("top")
    if top:
        cv2.line(out, (top["x1"], top["y1"]), (top["x2"], top["y2"]), (0, 180, 255), 2)
    bottom = boundaries.get("bottom")
    if bottom:
        cv2.line(
            out,
            (bottom["x1"], bottom["y1"]),
            (bottom["x2"], bottom["y2"]),
            (0, 0, 255),
            2,
        )
    return out
