"""Post-proceso de detecciones automáticas: fusionar cajas duplicadas cercanas."""

from __future__ import annotations

import copy

import cv2
import numpy as np

from ball_learning import enforce_single_ball, is_ball

DEFAULT_SIZE_PRIOR_A = 0.056
DEFAULT_SIZE_PRIOR_B = 30.0
DEFAULT_SIZE_PRIOR_SIGMA_LOG = 0.35
DEFAULT_SIZE_PRIOR_ASPECT = 0.75
DEFAULT_SIZE_PRIOR_FILL = 0.35
DEFAULT_SIZE_PRIOR_MIN_SCORE = 0.05


def expected_player_height(cy: float, p: dict) -> float:
    a = float(p.get("size_prior_a", DEFAULT_SIZE_PRIOR_A))
    b = float(p.get("size_prior_b", DEFAULT_SIZE_PRIOR_B))
    return float(np.clip(a * cy + b, 10.0, None))


def expected_player_area(cy: float, p: dict, w: int | None = None, h: int | None = None) -> float:
    if h is not None and h > 0:
        exp_h = float(h)
    else:
        exp_h = expected_player_height(cy, p)
    aspect = float(p.get("size_prior_aspect", DEFAULT_SIZE_PRIOR_ASPECT))
    if w is not None and h is not None and h > 0:
        aspect = max(0.35, min(2.5, w / h))
    return exp_h * exp_h * aspect


def player_size_prior(
    cy: float,
    area: float | int,
    p: dict,
    *,
    w: int | None = None,
    h: int | None = None,
) -> float:
    """Score P(tamaño | jugador, cy) con log-normal sobre altura o área."""
    if not p.get("size_prior_enabled", True):
        return 1.0
    sigma = float(p.get("size_prior_sigma_log", DEFAULT_SIZE_PRIOR_SIGMA_LOG))
    if h is not None and int(h) > 0:
        exp_h = expected_player_height(cy, p)
        log_ratio = np.log(max(1.0, float(h)) / max(1.0, exp_h))
        return float(np.exp(-0.5 * (log_ratio / max(0.05, sigma)) ** 2))
    fill = float(p.get("size_prior_fill", DEFAULT_SIZE_PRIOR_FILL))
    exp_area = expected_player_area(cy, p, w=w, h=h)
    log_ratio = np.log(max(1.0, float(area)) / max(1.0, exp_area))
    return float(np.exp(-0.5 * (log_ratio / max(0.05, sigma)) ** 2) * fill)


def attach_player_size_scores(
    detections: list[dict],
    p: dict,
    frame_h: int,
) -> list[dict]:
    del frame_h
    out: list[dict] = []
    for d in detections:
        det = copy.deepcopy(d)
        if is_ball(det):
            out.append(det)
            continue
        det["player_size_score"] = round(
            player_size_prior(
                float(det["cy"]),
                int(det.get("area", det["w"] * det["h"])),
                p,
                w=int(det["w"]),
                h=int(det["h"]),
            ),
            3,
        )
        out.append(det)
    return out


def filter_by_size_prior(
    detections: list[dict],
    p: dict,
) -> list[dict]:
    if not p.get("size_prior_enabled", True):
        return detections
    min_score = float(p.get("size_prior_min_score", DEFAULT_SIZE_PRIOR_MIN_SCORE))
    out: list[dict] = []
    for d in detections:
        if is_ball(d):
            out.append(d)
            continue
        score = float(
            d.get(
                "player_size_score",
                player_size_prior(
                    float(d["cy"]),
                    int(d.get("area", d["w"] * d["h"])),
                    p,
                    w=int(d["w"]),
                    h=int(d["h"]),
                ),
            )
        )
        if score >= min_score:
            out.append(d)
    return out


def mask_without_field_lines(
    mask: np.ndarray,
    line_mask: np.ndarray | None,
    dilate_iters: int = 2,
) -> np.ndarray:
    if line_mask is None or not np.any(line_mask):
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    lines = cv2.dilate(line_mask, k, iterations=max(1, int(dilate_iters)))
    return cv2.bitwise_and(mask, cv2.bitwise_not(lines))


def build_wb_color_blob_mask(
    holes: np.ndarray,
    fluo_raw: np.ndarray,
    white: np.ndarray,
    black: np.ndarray,
    line_mask: np.ndarray | None,
    p: dict,
) -> np.ndarray:
    """WB = blanco/negro en campo, sin fluo; morph close une torso+piernas."""
    fluo_bool = fluo_raw > 0
    wb_bool = (white > 0) | (black > 0)
    hole_bool = holes > 0
    mask = np.zeros_like(holes)
    mask[hole_bool & wb_bool & ~fluo_bool] = 255
    mask = mask_without_field_lines(
        mask, line_mask, int(p.get("line_exclude_dilate", 2))
    )
    close_k = int(p.get("morph_close_wb", 11))
    if close_k > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k | 1, close_k | 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    open_k = int(p.get("morph_open_wb", 0))
    if open_k > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k | 1, open_k | 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def _area(d: dict) -> int:
    return int(d.get("area", d["w"] * d["h"]))


def clip_detection_to_holes(det: dict, holes: np.ndarray) -> dict:
    """Recorta la caja a los píxeles reales del agujero en grass_combined."""
    x, y, w, h = int(det["x"]), int(det["y"]), int(det["w"]), int(det["h"])
    img_h, img_w = holes.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)
    if x2 <= x1 or y2 <= y1:
        return copy.deepcopy(det)

    roi = holes[y1:y2, x1:x2]
    if not np.any(roi):
        return copy.deepcopy(det)

    ys, xs = np.where(roi > 0)
    nx1 = int(xs.min()) + x1
    ny1 = int(ys.min()) + y1
    nx2 = int(xs.max()) + x1 + 1
    ny2 = int(ys.max()) + y1 + 1
    nw, nh = nx2 - nx1, ny2 - ny1
    pixel_area = int(np.count_nonzero(roi))

    out = copy.deepcopy(det)
    out.update(
        {
            "x": nx1,
            "y": ny1,
            "w": nw,
            "h": nh,
            "cx": nx1 + nw / 2.0,
            "cy": ny1 + nh / 2.0,
            "area": pixel_area,
            "extent": round(pixel_area / max(1, nw * nh), 3),
        }
    )
    return out


def clip_detections_to_holes(
    detections: list[dict],
    holes: np.ndarray,
) -> list[dict]:
    players = [clip_detection_to_holes(d, holes) for d in detections if not is_ball(d)]
    balls = [copy.deepcopy(d) for d in detections if is_ball(d)]
    return players + balls


def classify_hole_team(
    area: int,
    fluo_ratio: float,
    white_ratio: float,
    black_ratio: float,
    p: dict,
) -> str | None:
    """Clasifica un agujero de grass_combined por voto de color (post-proceso)."""
    del area
    min_fluo = float(p.get("min_fluo_ratio", 0.12))
    min_white = float(p.get("min_white_ratio", 0.08))
    wb_ratio = max(white_ratio, white_ratio * 0.6 + black_ratio * 0.4)
    if fluo_ratio >= min_fluo and fluo_ratio >= wb_ratio:
        return "fluorescent"
    if wb_ratio >= min_white and wb_ratio > fluo_ratio:
        return "white_black"
    if fluo_ratio >= min_fluo:
        return "fluorescent"
    if wb_ratio >= min_white:
        return "white_black"
    return None


def paint_classified_hole_masks(
    holes: np.ndarray,
    detections: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Pinta siluetas reales (grass_holes) coloreadas por equipo clasificado."""
    fluo = np.zeros_like(holes)
    wb = np.zeros_like(holes)
    img_h, img_w = holes.shape[:2]
    for d in detections:
        if is_ball(d):
            continue
        x1 = max(0, int(d["x"]))
        y1 = max(0, int(d["y"]))
        x2 = min(img_w, x1 + int(d["w"]))
        y2 = min(img_h, y1 + int(d["h"]))
        if x2 <= x1 or y2 <= y1:
            continue
        roi = holes[y1:y2, x1:x2]
        if not np.any(roi):
            continue
        target = fluo if d.get("team") == "fluorescent" else wb
        patch = target[y1:y2, x1:x2]
        patch[roi > 0] = 255
        target[y1:y2, x1:x2] = patch
    return fluo, wb


def color_votes_inside_holes(
    holes: np.ndarray,
    fluo_raw: np.ndarray,
    white: np.ndarray,
    black: np.ndarray,
    p: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Debug: píxeles de color HSV que caen dentro de siluetas grass_holes."""
    fluo_bool = fluo_raw > 0
    white_bool = white > 0
    black_bool = black > 0
    hole_bool = holes > 0
    fluo_vote = np.zeros_like(holes)
    wb_vote = np.zeros_like(holes)
    comp = hole_bool
    if not np.any(comp):
        return fluo_vote, wb_vote
    fluo_in = comp & fluo_bool
    white_in = comp & white_bool
    black_in = comp & black_bool
    # Prioridad fluo donde hay verde; si no, blanco/negro
    wb_in = (white_in | black_in) & ~fluo_in
    fluo_vote[fluo_in] = 255
    wb_vote[wb_in] = 255
    return fluo_vote, wb_vote


def _union_bbox_clipped(group: list[dict], holes: np.ndarray | None) -> dict:
    merged = _union_bbox(group)
    if holes is None:
        return merged
    return clip_detection_to_holes(merged, holes)


def _merge_respects_silhouette(
    a: dict,
    b: dict,
    holes: np.ndarray | None,
    max_player_w: int,
    max_player_h: int,
    merge_test,
) -> bool:
    if not merge_test(a, b):
        return False
    if holes is None:
        return True
    clipped = clip_detection_to_holes(_union_bbox([a, b]), holes)
    return clipped["w"] <= max_player_w and clipped["h"] <= max_player_h


def _bbox_iou(a: dict, b: dict) -> float:
    inter = _intersection_area(a, b)
    if inter <= 0:
        return 0.0
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / max(1, union)


def _intersection_area(a: dict, b: dict) -> int:
    ax2, ay2 = a["x"] + a["w"], a["y"] + a["h"]
    bx2, by2 = b["x"] + b["w"], b["y"] + b["h"]
    ix1, iy1 = max(a["x"], b["x"]), max(a["y"], b["y"])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _centroid_dist(a: dict, b: dict) -> float:
    return ((a["cx"] - b["cx"]) ** 2 + (a["cy"] - b["cy"]) ** 2) ** 0.5


def _centroid_inside(inner: dict, outer: dict) -> bool:
    cx, cy = float(inner["cx"]), float(inner["cy"])
    return (
        outer["x"] <= cx <= outer["x"] + outer["w"]
        and outer["y"] <= cy <= outer["y"] + outer["h"]
    )


def _edge_gap(a: dict, b: dict) -> float:
    ax2, ay2 = a["x"] + a["w"], a["y"] + a["h"]
    bx2, by2 = b["x"] + b["w"], b["y"] + b["h"]
    dx = max(0, max(a["x"] - bx2, b["x"] - ax2))
    dy = max(0, max(a["y"] - by2, b["y"] - ay2))
    return (dx * dx + dy * dy) ** 0.5


def _union_bbox(dets: list[dict]) -> dict:
    """Una sola caja = envolvente mínima que cubre todas las cajas del grupo."""
    x1 = min(d["x"] for d in dets)
    y1 = min(d["y"] for d in dets)
    x2 = max(d["x"] + d["w"] for d in dets)
    y2 = max(d["y"] + d["h"] for d in dets)
    w, h = x2 - x1, y2 - y1

    def wavg(key: str):
        vals = [(float(d[key]), int(d.get("area", d["w"] * d["h"]))) for d in dets if d.get(key) is not None]
        if not vals:
            return None
        total = sum(a for _, a in vals)
        return sum(v * a for v, a in vals) / max(1, total)

    base = max(dets, key=lambda d: int(d.get("area", d["w"] * d["h"])))
    out = copy.deepcopy(base)
    out.update(
        {
            "x": x1,
            "y": y1,
            "w": w,
            "h": h,
            "cx": x1 + w / 2.0,
            "cy": y1 + h / 2.0,
            "area": w * h,
            "fluo_ratio": wavg("fluo_ratio"),
            "white_ratio": wavg("white_ratio"),
            "black_ratio": wavg("black_ratio"),
            "merged": True,
            "merged_from": len(dets),
            "source": _merged_source(dets),
        }
    )
    return out


def _merged_source(group: list[dict]) -> str:
    return max(group, key=lambda d: _area(d)).get("source", "auto")


def _should_merge(
    a: dict,
    b: dict,
    max_centroid_dist: float,
    min_iou: float,
    max_edge_gap: float,
) -> bool:
    if a.get("team") != b.get("team"):
        return False
    if a.get("klass") == "ball" or b.get("klass") == "ball":
        return False
    if _intersection_area(a, b) > 0:
        return True
    if _centroid_inside(a, b) or _centroid_inside(b, a):
        return True
    if _bbox_iou(a, b) >= min_iou:
        return True
    if _centroid_dist(a, b) <= max_centroid_dist:
        return True
    return _edge_gap(a, b) <= max_edge_gap


def _cluster_indices(n: int, dets: list[dict], merge_fn) -> list[list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if merge_fn(dets[i], dets[j]):
                union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    return list(clusters.values())


def _x_overlap_frac(a: dict, b: dict) -> float:
    x1 = max(a["x"], b["x"])
    x2 = min(a["x"] + a["w"], b["x"] + b["w"])
    if x2 <= x1:
        return 0.0
    return (x2 - x1) / max(1, min(a["w"], b["w"]))


def _should_merge_stacked(
    a: dict,
    b: dict,
    max_v_gap: float,
    max_x_shift: float,
) -> bool:
    """Torso arriba + piernas abajo (mismo equipo), típico en WB fragmentado."""
    if a.get("team") != b.get("team"):
        return False
    if a.get("klass") == "ball" or b.get("klass") == "ball":
        return False
    top, bottom = (a, b) if float(a["cy"]) <= float(b["cy"]) else (b, a)
    if float(bottom["cy"]) < float(top["cy"]):
        return False
    vertical_gap = float(bottom["y"]) - float(top["y"] + top["h"])
    if vertical_gap > max_v_gap:
        return False
    if (
        _x_overlap_frac(top, bottom) < 0.28
        and abs(float(top["cx"]) - float(bottom["cx"])) > max_x_shift
    ):
        return False
    if _area(bottom) > _area(top) * 1.15:
        return False
    return True


def merge_stacked_player_fragments(
    detections: list[dict],
    max_v_gap: float = 32.0,
    max_x_shift: float = 22.0,
    holes: np.ndarray | None = None,
    max_player_w: int = 95,
    max_player_h: int = 130,
) -> list[dict]:
    """Une fragmentos verticales del mismo jugador (piernas + torso)."""
    if len(detections) < 2:
        return [copy.deepcopy(d) for d in detections]

    dets = [copy.deepcopy(d) for d in detections]

    def merge_pair(a: dict, b: dict) -> bool:
        return _merge_respects_silhouette(
            a,
            b,
            holes,
            max_player_w,
            max_player_h,
            lambda x, y: _should_merge_stacked(x, y, max_v_gap, max_x_shift),
        )

    clusters = _cluster_indices(len(dets), dets, merge_pair)
    out: list[dict] = []
    for idxs in clusters:
        group = [dets[i] for i in idxs]
        out.append(
            _union_bbox_clipped(group, holes) if len(group) > 1 else group[0]
        )
    return out


def drop_legs_under_upper_body(
    detections: list[dict],
    max_v_gap: float = 36.0,
    max_x_shift: float = 24.0,
    max_leg_area_ratio: float = 0.62,
) -> list[dict]:
    """Si hay torso arriba, quita la caja pequeña de piernas debajo."""
    if len(detections) < 2:
        return [copy.deepcopy(d) for d in detections]

    dets = sorted(
        [copy.deepcopy(d) for d in detections],
        key=_area,
        reverse=True,
    )
    drop: set[int] = set()
    for i, upper in enumerate(dets):
        if i in drop:
            continue
        for j, lower in enumerate(dets):
            if i == j or j in drop:
                continue
            if upper.get("team") != lower.get("team"):
                continue
            if _area(lower) >= _area(upper) * max_leg_area_ratio:
                continue
            if float(lower["cy"]) <= float(upper["cy"]):
                continue
            if float(lower["y"]) - float(upper["y"] + upper["h"]) > max_v_gap:
                continue
            if (
                _x_overlap_frac(upper, lower) < 0.25
                and abs(float(upper["cx"]) - float(lower["cx"])) > max_x_shift
            ):
                continue
            drop.add(j)
    return [d for idx, d in enumerate(dets) if idx not in drop]


def merge_nearby_same_team(
    detections: list[dict],
    max_centroid_dist: float = 55.0,
    min_iou: float = 0.02,
    max_edge_gap: float = 18.0,
    holes: np.ndarray | None = None,
    max_player_w: int = 95,
    max_player_h: int = 130,
) -> list[dict]:
    """
    Agrupa cajas del mismo equipo que se solapan o están pegadas y devuelve
    UNA caja por grupo (unión geométrica). Las cajas originales desaparecen.
    """
    if len(detections) < 2:
        return [copy.deepcopy(d) for d in detections]

    dets = [copy.deepcopy(d) for d in detections]

    def merge_pair(a: dict, b: dict) -> bool:
        return _merge_respects_silhouette(
            a,
            b,
            holes,
            max_player_w,
            max_player_h,
            lambda x, y: _should_merge(
                x, y, max_centroid_dist, min_iou, max_edge_gap
            ),
        )

    clusters = _cluster_indices(len(dets), dets, merge_pair)
    out: list[dict] = []
    for idxs in clusters:
        group = [dets[i] for i in idxs]
        if len(group) == 1:
            out.append(group[0])
        else:
            out.append(_union_bbox_clipped(group, holes))
    return out


def _same_player_overlap(a: dict, b: dict, min_overlap_frac: float) -> bool:
    """Dos cajas que probablemente son el mismo jugador (distinto color)."""
    if a.get("team") == b.get("team"):
        return False
    if a.get("klass") == "ball" or b.get("klass") == "ball":
        return False
    inter = _intersection_area(a, b)
    if inter <= 0:
        return False
    area_a = max(1, int(a.get("area", a["w"] * a["h"])))
    area_b = max(1, int(b.get("area", b["w"] * b["h"])))
    smaller = min(area_a, area_b)
    if inter / smaller >= min_overlap_frac:
        return True
    if _centroid_inside(a, b) or _centroid_inside(b, a):
        return True
    return _bbox_iou(a, b) >= 0.06


def drop_wb_overlapping_fluorescent(
    wb_dets: list[dict],
    fluo_dets: list[dict],
    min_overlap_frac: float = 0.10,
) -> list[dict]:
    """Quita blobs WB que caigan sobre un jugador fluorescente (verde manda)."""
    if not fluo_dets:
        return [copy.deepcopy(d) for d in wb_dets]
    fluos = [
        d for d in fluo_dets
        if d.get("team") == "fluorescent" and not is_ball(d)
    ]
    if not fluos:
        return [copy.deepcopy(d) for d in wb_dets]

    out: list[dict] = []
    for wb in wb_dets:
        if wb.get("team") != "white_black" or is_ball(wb):
            out.append(copy.deepcopy(wb))
            continue
        conflict = any(
            _same_player_overlap(wb, fluo, min_overlap_frac) for fluo in fluos
        )
        if not conflict:
            out.append(copy.deepcopy(wb))
    return out


def resolve_cross_team_overlaps(
    detections: list[dict],
    min_overlap_frac: float = 0.22,
    min_area_ratio: float = 2.0,
) -> list[dict]:
    """
    Cian+verde solapados: solo elimina el pequeño si el grande es ≥2× su área.
    """
    return _resolve_cross_team_only(
        detections, min_overlap_frac, min_area_ratio
    )


def _resolve_cross_team_only(
    detections: list[dict],
    min_overlap_frac: float,
    min_area_ratio: float,
) -> list[dict]:
    if len(detections) < 2:
        return [copy.deepcopy(d) for d in detections]

    dets = sorted(
        [copy.deepcopy(d) for d in detections],
        key=_area,
        reverse=True,
    )
    keep: list[dict] = []
    for d in dets:
        dominated = False
        for k in keep:
            if not _cross_team_drop_small(d, k, min_overlap_frac, min_area_ratio):
                continue
            if _area(d) < _area(k):
                dominated = True
                break
        if not dominated:
            keep = [
                k
                for k in keep
                if not _cross_team_drop_small(k, d, min_overlap_frac, min_area_ratio)
            ]
            keep.append(d)
    return keep


def _cross_team_drop_small(
    smaller: dict,
    larger: dict,
    min_overlap_frac: float,
    min_area_ratio: float,
) -> bool:
    if smaller.get("team") == larger.get("team"):
        return False
    if is_ball(smaller) or is_ball(larger):
        return False
    if _area(smaller) > _area(larger):
        return False
    if not _same_player_overlap(smaller, larger, min_overlap_frac):
        return False
    return _area(larger) / max(1, _area(smaller)) >= min_area_ratio


def drop_hollow_overlaps(detections: list[dict], max_extent: float = 0.16) -> list[dict]:
    """Quita agujeros vacíos en césped junto a una detección sólida del mismo color."""
    if len(detections) < 2:
        return [copy.deepcopy(d) for d in detections]

    dets = sorted(
        [copy.deepcopy(d) for d in detections],
        key=lambda d: float(d.get("extent", 0.25)),
        reverse=True,
    )
    keep: list[dict] = []
    for d in dets:
        ext_d = float(d.get("extent", 0.25))
        dominated = False
        for k in keep:
            if d.get("team") != k.get("team"):
                continue
            if _intersection_area(d, k) <= 0:
                continue
            ext_k = float(k.get("extent", 0.25))
            if ext_d < max_extent and ext_k >= max_extent:
                dominated = True
                break
            if ext_d < max_extent and _is_nested(d, k):
                dominated = True
                break
        if not dominated:
            keep.append(d)
    return keep


def _is_nested(inner: dict, outer: dict, frac: float = 0.55) -> bool:
    return _intersection_area(inner, outer) / max(1, _area(inner)) >= frac


def consolidate_player_overlaps(
    detections: list[dict],
    min_overlap_frac: float = 0.22,
    min_cross_area_ratio: float = 2.0,
    max_centroid_dist: float = 55.0,
    max_edge_gap: float = 18.0,
) -> list[dict]:
    """
    Reglas unificadas (auto + manual + tracked):
    - Mismo color solapado → una caja unión que cubre ambas.
    - Azul+verde solapados → solo quita el pequeño si el grande es ≥2× su área.
    """
    players = [copy.deepcopy(d) for d in detections if not is_ball(d)]
    balls = [copy.deepcopy(d) for d in detections if is_ball(d)]
    if len(players) < 2:
        return enforce_single_ball(players + balls)

    def same_team_merge(a: dict, b: dict) -> bool:
        if a.get("team") != b.get("team"):
            return False
        return _should_merge(a, b, max_centroid_dist, 0.02, max_edge_gap)

    clusters = _cluster_indices(len(players), players, same_team_merge)
    united: list[dict] = []
    for idxs in clusters:
        group = [players[i] for i in idxs]
        united.append(_union_bbox(group) if len(group) > 1 else group[0])

    resolved = _resolve_cross_team_only(united, min_overlap_frac, min_cross_area_ratio)
    return enforce_single_ball(resolved + balls)


def cleanup_final_detections(
    detections: list[dict],
    min_overlap_frac: float = 0.22,
    min_cross_area_ratio: float = 2.0,
) -> list[dict]:
    """Limpia solapes en capa final (manual + auto + tracked)."""
    return consolidate_player_overlaps(
        detections,
        min_overlap_frac=min_overlap_frac,
        min_cross_area_ratio=min_cross_area_ratio,
    )


def sync_manual_after_cleanup(frame_ann: dict, cleaned: list[dict]) -> None:
    """Sincroniza manual con el resultado limpio (incluye uniones)."""
    frame_ann["manual"] = [
        copy.deepcopy(d)
        for d in cleaned
        if d.get("source") == "manual" and not is_ball(d)
    ]
