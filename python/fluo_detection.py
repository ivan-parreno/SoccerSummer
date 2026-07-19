"""Detección fluorescente por HSV (OpenCV) — núcleo usado por el batch."""

from __future__ import annotations

import copy

import cv2
import numpy as np

from detection_postprocess import (
    attach_player_size_scores,
    classify_hole_team,
    clip_detections_to_holes,
    drop_hollow_overlaps,
    drop_legs_under_upper_body,
    filter_by_size_prior,
    merge_nearby_same_team,
    merge_stacked_player_fragments,
)
from field_boundary import passes_field_boundaries
from team_temporal_prior import TeamTemporalPrior
from ball_learning import is_ball

FLUO_FREEZE_HSV_KEYS = (
    "grass_dark",
    "grass_light",
    "fluorescent",
    "white",
    "black",
)
FLUO_FREEZE_POST_KEYS = (
    "top_band",
    "field_dilate",
    "min_hole_area",
    "min_area",
    "max_area",
    "max_aspect",
    "min_fluo_ratio",
    "min_white_ratio",
    "max_player_w",
    "max_player_h",
    "line_thickness",
    "line_hough_threshold",
    "line_min_length",
    "line_overlap_reject",
    "line_white_area_max",
    "min_extent",
    "merge_near_dist",
    "merge_near_iou",
    "merge_edge_gap",
    "merge_vertical_gap",
    "merge_vertical_x_shift",
    "leg_drop_vertical_gap",
    "leg_drop_x_shift",
    "leg_drop_area_ratio",
)


def apply_fluo_freeze(p_live: dict, snapshot: dict) -> dict:
    out = copy.deepcopy(p_live)
    for key in FLUO_FREEZE_HSV_KEYS:
        if key not in snapshot:
            continue
        block = snapshot[key]
        out[key] = {ch: tuple(block[ch]) for ch in "hsv"}
    for k, v in snapshot.get("postprocess", {}).items():
        out[k] = copy.deepcopy(v)
    return out


def hsv_range(
    hsv: np.ndarray,
    h: tuple[int, int],
    s: tuple[int, int],
    v: tuple[int, int],
) -> np.ndarray:
    lower = np.array([h[0], s[0], v[0]], dtype=np.uint8)
    upper = np.array([h[1], s[1], v[1]], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)


def exclude_top_band(mask: np.ndarray, frac: float = 0.15) -> np.ndarray:
    out = mask.copy()
    out[: int(mask.shape[0] * frac), :] = 0
    return out


def grass_silhouettes_mask(
    grass: np.ndarray,
    top_band: float,
    field_dilate: int = 3,
) -> np.ndarray:
    not_grass = cv2.bitwise_not(grass)
    not_grass = exclude_top_band(not_grass, frac=top_band)
    if field_dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        field_zone = cv2.dilate(grass, k, iterations=field_dilate)
        not_grass = cv2.bitwise_and(not_grass, field_zone)
    return not_grass


def build_field_line_mask(white: np.ndarray, grass: np.ndarray, p: dict) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    field = cv2.dilate(grass, k, iterations=int(p.get("field_dilate", 3)))
    white_field = cv2.bitwise_and(white, field)

    line_mask = np.zeros_like(white)
    thickness = int(p.get("line_thickness", 12))
    min_len = int(p.get("line_min_length", 50))
    hough_thr = int(p.get("line_hough_threshold", 60))

    edges = cv2.Canny(white_field, 40, 120)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_thr,
        minLineLength=min_len,
        maxLineGap=25,
    )
    if lines is not None:
        for seg in lines:
            x1, y1, x2, y2 = (int(v) for v in np.asarray(seg).ravel()[:4])
            cv2.line(line_mask, (x1, y1), (x2, y2), 255, max(2, thickness // 2))

    line_aspect = float(p.get("line_aspect_min", 6.0))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white_field, connectivity=8)
    for i in range(1, n):
        bbox_w = int(stats[i, cv2.CC_STAT_WIDTH])
        bbox_h = int(stats[i, cv2.CC_STAT_HEIGHT])
        asp = max(bbox_w, bbox_h) / max(1, min(bbox_w, bbox_h))
        if asp >= line_aspect and max(bbox_w, bbox_h) >= min_len:
            line_mask[labels == i] = 255

    if thickness > 1:
        dk = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (thickness | 1, thickness | 1)
        )
        line_mask = cv2.dilate(line_mask, dk, iterations=1)
    return line_mask


def is_likely_field_line_hole(
    area: int,
    bbox_w: int,
    bbox_h: int,
    white_ratio: float,
    line_overlap: float,
    team: str,
    p: dict,
) -> bool:
    aspect = max(bbox_w, bbox_h) / max(1, min(bbox_w, bbox_h))
    min_len = int(p.get("line_min_length", 50))
    if aspect >= float(p.get("hole_line_aspect_min", 4.0)) and max(bbox_w, bbox_h) >= int(
        min_len * 0.75
    ):
        return True
    if line_overlap >= float(p.get("line_overlap_reject", 0.22)):
        return True
    if (
        white_ratio >= float(p.get("line_white_ratio", 0.88))
        and aspect >= float(p.get("hole_line_aspect_min", 4.0))
    ):
        return True
    if team != "white_black":
        return False
    extent = area / max(1, bbox_w * bbox_h)
    if extent < float(p.get("min_extent", 0.18)):
        return True
    if (
        white_ratio >= float(p.get("line_white_ratio", 0.92))
        and area >= int(p.get("line_white_area_max", 700))
    ):
        return True
    max_w = int(p.get("max_player_w", 95))
    max_h = int(p.get("max_player_h", 130))
    return bbox_w > max_w or bbox_h > max_h


def _hole_components_to_detections(
    silhouettes: np.ndarray,
    fluo_raw: np.ndarray,
    white: np.ndarray,
    black: np.ndarray,
    p: dict,
    line_mask: np.ndarray | None,
    *,
    team_filter: str | None = None,
) -> list[dict]:
    min_area = int(p.get("min_hole_area", p.get("min_area", 80)))
    max_area = int(p["max_area"])
    max_aspect = float(p.get("max_aspect", p["max_aspect"]))
    h_img = silhouettes.shape[0]

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        silhouettes, connectivity=8
    )
    detections: list[dict] = []
    fluo_bool = fluo_raw > 0
    white_bool = white > 0
    black_bool = black > 0
    line_bool = line_mask > 0 if line_mask is not None else None

    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        bbox_w = int(stats[i, cv2.CC_STAT_WIDTH])
        bbox_h = int(stats[i, cv2.CC_STAT_HEIGHT])
        aspect = max(bbox_w, bbox_h) / max(1, min(bbox_w, bbox_h))
        if aspect > max_aspect:
            continue

        comp = labels == i
        fluo_ratio = float(np.count_nonzero(comp & fluo_bool)) / area
        white_ratio = float(np.count_nonzero(comp & white_bool)) / area
        black_ratio = float(np.count_nonzero(comp & black_bool)) / area
        team = classify_hole_team(area, fluo_ratio, white_ratio, black_ratio, p)
        if team is None:
            continue
        if team_filter and team != team_filter:
            continue

        line_overlap = 0.0
        if line_bool is not None:
            line_overlap = float(np.count_nonzero(comp & line_bool)) / area
        if is_likely_field_line_hole(
            area, bbox_w, bbox_h, white_ratio, line_overlap, team, p
        ):
            continue

        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        det = {
            "team": team,
            "hole_id": i,
            "x": x,
            "y": y,
            "w": bbox_w,
            "h": bbox_h,
            "cx": float(centroids[i][0]),
            "cy": float(centroids[i][1]),
            "area": area,
            "fluo_ratio": round(fluo_ratio, 3),
            "white_ratio": round(white_ratio, 3),
            "black_ratio": round(black_ratio, 3),
            "line_overlap": round(line_overlap, 3),
            "extent": round(area / max(1, bbox_w * bbox_h), 3),
            "source": "grass",
        }
        if not passes_field_boundaries(
            det, p.get("_field_boundaries"), h_img, p
        ):
            continue
        detections.append(det)
    return detections


def _postprocess_fluo_detections(
    detections: list[dict],
    silhouettes: np.ndarray,
    p: dict,
) -> list[dict]:
    max_pw = int(p.get("max_player_w", 95))
    max_ph = int(p.get("max_player_h", 130))
    min_area = int(p.get("min_hole_area", p.get("min_area", 80)))

    detections = merge_stacked_player_fragments(
        detections,
        max_v_gap=float(p.get("merge_vertical_gap", 40)),
        max_x_shift=float(p.get("merge_vertical_x_shift", 22)),
        holes=silhouettes,
        max_player_w=max_pw,
        max_player_h=max_ph,
    )
    detections = merge_nearby_same_team(
        detections,
        max_centroid_dist=float(p.get("merge_near_dist", 55)),
        min_iou=float(p.get("merge_near_iou", 0.02)),
        max_edge_gap=float(p.get("merge_edge_gap", 18)),
        holes=silhouettes,
        max_player_w=max_pw,
        max_player_h=max_ph,
    )
    detections = drop_legs_under_upper_body(
        detections,
        max_v_gap=float(p.get("leg_drop_vertical_gap", 36)),
        max_x_shift=float(p.get("leg_drop_x_shift", 24)),
        max_leg_area_ratio=float(p.get("leg_drop_area_ratio", 0.62)),
    )
    detections = drop_hollow_overlaps(
        detections,
        max_extent=float(p.get("hollow_extent_max", 0.16)),
    )
    detections = clip_detections_to_holes(detections, silhouettes)
    return [
        d
        for d in detections
        if is_ball(d) or int(d.get("area", d["w"] * d["h"])) >= min_area
    ]


def detect_fluorescent(
    grass: np.ndarray,
    fluo_raw: np.ndarray,
    white: np.ndarray,
    black: np.ndarray,
    p: dict,
    line_mask: np.ndarray | None = None,
    temporal_prior: TeamTemporalPrior | None = None,
) -> list[dict]:
    silhouettes = grass_silhouettes_mask(
        grass,
        top_band=p["top_band"],
        field_dilate=int(p.get("field_dilate", 3)),
    )
    prior = temporal_prior or TeamTemporalPrior()
    p_fluo = prior.params_for_team("fluorescent", p)

    dets = _hole_components_to_detections(
        silhouettes,
        fluo_raw,
        white,
        black,
        p_fluo,
        line_mask,
        team_filter="fluorescent",
    )
    dets = attach_player_size_scores(dets, p_fluo, grass.shape[0])
    dets = filter_by_size_prior(dets, p_fluo)
    dets = _postprocess_fluo_detections(dets, silhouettes, p_fluo)
    return prior.apply_to_detections(dets, p)


def build_all_masks(
    hsv: np.ndarray,
    p: dict,
    temporal_prior: TeamTemporalPrior | None = None,
    *,
    p_fluo: dict | None = None,
) -> dict:
    """Compatibilidad con el batch: solo rellena `_detections_fluo`."""
    pf = p_fluo if p_fluo is not None else p
    grass = cv2.bitwise_or(
        hsv_range(hsv, **pf["grass_dark"]),
        hsv_range(hsv, **pf["grass_light"]),
    )
    fluo_raw = hsv_range(hsv, **pf["fluorescent"])
    white = hsv_range(hsv, **pf["white"])
    black = hsv_range(hsv, **pf["black"])
    line_mask = build_field_line_mask(white, grass, pf)
    fluo_dets = detect_fluorescent(
        grass, fluo_raw, white, black, pf, line_mask, temporal_prior
    )
    return {"_detections_fluo": fluo_dets, "_detections": fluo_dets}
