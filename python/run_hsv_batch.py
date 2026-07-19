#!/usr/bin/env python3
"""
Detección fluorescente por lote (OpenCV), un frame independiente del siguiente.

Uso:
  cd python && source .venv/bin/activate
  python run_hsv_batch.py \\
    --params "../hsv_tuned_params (6).json" \\
    --frames ../data/frames/chunk_001_30fps_5s \\
    --out ../output/fluo_detect \\
    --fluo-only --no-track
"""

from __future__ import annotations

import argparse
import copy
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PYTHON_DIR = Path(__file__).resolve().parent
ROOT = PYTHON_DIR.parent
sys.path.insert(0, str(PYTHON_DIR))

from annotation_utils import draw_annotations_overlay, tag_auto_detections
from field_boundary import draw_field_boundary_lines
from fluo_detection import apply_fluo_freeze, build_all_masks
from hsv_config import build_pipeline_params, load_json


def _p_fluo_from_export(export_data: dict, p: dict) -> dict | None:
    snap = export_data.get("fluo_freeze_snapshot")
    if not snap:
        return None
    return apply_fluo_freeze(p, snap)


def detect_frame(
    bgr: np.ndarray,
    p: dict,
    *,
    p_fluo: dict | None = None,
) -> list[dict]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    masks = build_all_masks(hsv, p, p_fluo=p_fluo)
    return tag_auto_detections(masks.get("_detections_fluo", []))


def frame_dets_to_rows(frame_name: str, detections: list[dict]) -> list[dict]:
    rows = []
    for d in detections:
        row = copy.deepcopy(d)
        row["frame"] = frame_name
        if "track_id" not in row:
            row["track_id"] = row.get("id", "")
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        print(f"  aviso: sin detecciones — no se escribe {path}")
        return
    keys = [
        "frame",
        "id",
        "track_id",
        "team",
        "klass",
        "x",
        "y",
        "w",
        "h",
        "cx",
        "cy",
        "area",
        "source",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def save_overlay(
    bgr: np.ndarray,
    detections: list[dict],
    out_path: Path,
    boundaries: dict | None,
) -> None:
    base = draw_field_boundary_lines(bgr, boundaries)
    overlay = draw_annotations_overlay(base, detections)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def assemble_video(
    overlay_dir: Path,
    out_mp4: Path,
    *,
    fps: float = 30.0,
    pattern: str = "image_%06d_tracked.png",
) -> None:
    pngs = sorted(overlay_dir.glob("*.png"))
    if not pngs:
        print(f"  aviso: sin PNG en {overlay_dir} — no se genera vídeo")
        return
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(overlay_dir / pattern),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    print("Vídeo:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Vídeo: {out_mp4}")


def run_fluo_detect_only(
    params_path: Path,
    frames_dir: Path,
    out_dir: Path,
    *,
    fps: float = 30.0,
    make_video: bool = False,
) -> None:
    export_data = load_json(params_path)
    p = build_pipeline_params(export_data)
    boundaries = export_data.get("field_boundary_lines")
    if boundaries:
        p["_field_boundaries"] = boundaries
    p_fluo = _p_fluo_from_export(export_data, p)

    frames = sorted(frames_dir.glob("image_*.jpg"))
    if not frames:
        raise SystemExit(f"No hay frames en {frames_dir}")

    overlay_dir = out_dir / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    if p_fluo is not None:
        print("Usando fluo_freeze_snapshot del JSON")
    print("Modo: detect-only (fluorescente) — sin dx/dy\n")

    for fpath in frames:
        frame_name = fpath.name
        bgr = cv2.imread(str(fpath))
        if bgr is None:
            print(f"  skip (no read): {frame_name}")
            continue

        frame_out = detect_frame(bgr, p, p_fluo=p_fluo)
        print(f"  {frame_name}: {len(frame_out)} cajas")
        all_rows.extend(frame_dets_to_rows(frame_name, frame_out))
        save_overlay(
            bgr,
            frame_out,
            overlay_dir / f"{fpath.stem}_tracked.png",
            boundaries,
        )

    write_csv(out_dir / "detections_all.csv", all_rows)
    print(f"\nCSV: {out_dir / 'detections_all.csv'}")
    n_png = len(list(overlay_dir.glob("*.png")))
    print(f"Overlays: {overlay_dir}/ ({n_png} png)")

    if make_video:
        assemble_video(overlay_dir, out_dir / "fluo_detect.mp4", fps=fps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch HSV fluorescente Soccewr")
    parser.add_argument(
        "--params",
        type=Path,
        default=ROOT / "hsv_tuned_params (6).json",
    )
    parser.add_argument(
        "--frames",
        type=Path,
        default=ROOT / "data" / "frames" / "chunk_001_30fps_5s",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "fluo_detect")
    parser.add_argument(
        "--fluo-only",
        action="store_true",
        help="Compatibilidad con el orquestador R (siempre fluorescente)",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Compatibilidad con el orquestador R (siempre detect-only)",
    )
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    print(f"Params: {args.params}")
    print(f"Frames: {args.frames}")
    print(f"Out: {args.out}")
    run_fluo_detect_only(
        args.params,
        args.frames,
        args.out,
        fps=args.fps,
        make_video=args.video,
    )


if __name__ == "__main__":
    main()
