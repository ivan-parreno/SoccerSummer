"""Carga parámetros HSV desde JSON exportado por la app."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


DEFAULT_PARAMS: dict = {
    "hsv_opencv": {
        "grass_dark": {"h": [0, 179], "s": [40, 217], "v": [0, 187]},
        "grass_light": {"h": [0, 179], "s": [0, 103], "v": [0, 119]},
        "fluorescent": {"h": [0, 179], "s": [58, 255], "v": [193, 255]},
        "white": {"h": [0, 179], "s": [0, 77], "v": [0, 255]},
        "black": {"h": [0, 179], "s": [239, 255], "v": [0, 255]},
    },
    "postprocess": {
        "top_band": 0.15,
        "fluo_wb_near_dist": 95,
        "grass_dilate": 1,
        "morph_open": 1,
        "morph_open_fluo": 1,
        "morph_close": 9,
        "morph_open_wb": 0,
        "morph_close_wb": 11,
        "min_area": 40,
        "min_area_fluo": 40,
        "min_area_wb": 35,
        "max_area": 14987,
        "max_aspect": 4.0,
        "max_aspect_wb": 6.0,
        "min_hole_area": 40,
        "min_fluo_ratio": 0.12,
        "min_white_ratio": 0.06,
        "field_dilate": 5,
        "line_hough_threshold": 60,
        "line_min_length": 50,
        "line_thickness": 12,
        "line_aspect_min": 6.0,
        "line_overlap_reject": 0.22,
        "line_white_ratio": 0.88,
        "line_white_area_max": 700,
        "hole_line_aspect_min": 4.0,
        "line_exclude_dilate": 2,
        "min_extent": 0.10,
        "max_player_w": 95,
        "max_player_h": 130,
        "fluo_anchor_min_area": 350,
        "wb_satellite_max_area": 450,
        "merge_near_dist": 55,
        "merge_near_iou": 0.02,
        "merge_edge_gap": 18,
        "merge_vertical_gap": 40,
        "merge_vertical_x_shift": 22,
        "leg_drop_vertical_gap": 36,
        "leg_drop_x_shift": 24,
        "leg_drop_area_ratio": 0.55,
        "leg_fragment_max_area": 520,
        "leg_fragment_max_h": 22,
        "leg_min_width_ratio": 1.35,
        "cross_team_overlap": 0.22,
        "min_cross_area_ratio": 2.0,
    },
}


def load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def merge_export_data(data: dict) -> dict:
    merged = copy.deepcopy(DEFAULT_PARAMS)
    if "hsv_opencv" in data:
        for name, ranges in data["hsv_opencv"].items():
            if name in merged["hsv_opencv"]:
                for ch in ("h", "s", "v"):
                    if ch in ranges:
                        merged["hsv_opencv"][name][ch] = list(ranges[ch])
    if "postprocess" in data:
        merged["postprocess"].update(data["postprocess"])
    return merged


def build_pipeline_params(
    export_data: dict,
    field_boundaries: dict | None = None,
) -> dict[str, Any]:
    merged = merge_export_data(export_data)
    hsv = merged["hsv_opencv"]
    post = merged["postprocess"]
    p: dict[str, Any] = {}
    for name in ("grass_dark", "grass_light", "fluorescent", "white", "black"):
        block = hsv[name]
        p[name] = {
            ch: (int(block[ch][0]), int(block[ch][1])) for ch in ("h", "s", "v")
        }
    p.update(post)
    if field_boundaries is not None:
        p["_field_boundaries"] = field_boundaries
    return p
