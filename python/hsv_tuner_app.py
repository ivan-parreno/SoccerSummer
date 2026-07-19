#!/usr/bin/env python3
"""
Tuner HSV simple: lee/edita el JSON de umbrales y previsualiza detecciones.

Uso:
  cd python
  source .venv/bin/activate
  pip install -r requirements.txt
  streamlit run hsv_tuner_app.py
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from annotation_utils import draw_annotations_overlay, tag_auto_detections
from fluo_detection import build_all_masks
from hsv_config import build_pipeline_params, load_json

PYTHON_DIR = Path(__file__).resolve().parent
ROOT = PYTHON_DIR.parent
DEFAULT_JSON = ROOT / "hsv_tuned_params (6).json"
DEFAULT_FRAMES = ROOT / "data" / "frames" / "chunk_001_30fps_5s"

HSV_TEAMS = ("grass_dark", "grass_light", "fluorescent")
POST_KEYS = (
    ("min_fluo_ratio", 0.0, 1.0, 0.01),
    ("min_area_fluo", 1, 500, 1),
    ("min_hole_area", 1, 500, 1),
    ("max_area", 100, 50000, 50),
    ("max_aspect", 1.0, 10.0, 0.1),
    ("min_extent", 0.0, 1.0, 0.01),
    ("max_player_w", 20, 300, 1),
    ("max_player_h", 20, 400, 1),
)


def list_frames(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(folder.glob("image_*.jpg"))


def hsv_slider(label: str, ch: str, lo: int, hi: int, vmax: int) -> tuple[int, int]:
    a, b = st.slider(
        f"{label} · {ch.upper()}",
        0,
        vmax,
        (int(lo), int(hi)),
        key=f"{label}_{ch}",
    )
    return int(a), int(b)


def apply_ui_to_export(base: dict, hsv_ui: dict, post_ui: dict) -> dict:
    out = copy.deepcopy(base)
    out.setdefault("hsv_opencv", {})
    for name, ranges in hsv_ui.items():
        out["hsv_opencv"][name] = {
            "h": list(ranges["h"]),
            "s": list(ranges["s"]),
            "v": list(ranges["v"]),
        }
    out.setdefault("postprocess", {})
    out["postprocess"].update(post_ui)
    return out


def main() -> None:
    st.set_page_config(page_title="HSV Tuner — Soccewr", layout="wide")
    st.title("HSV Tuner")
    st.caption("Edita el JSON de umbrales y mira la detección fluorescente.")

    with st.sidebar:
        st.header("Archivos")
        json_path = Path(
            st.text_input("JSON", str(DEFAULT_JSON))
        ).expanduser()
        frames_dir = Path(
            st.text_input("Carpeta frames", str(DEFAULT_FRAMES))
        ).expanduser()

        if not json_path.is_file():
            st.error(f"No existe el JSON: {json_path}")
            return

        if "export_data" not in st.session_state or st.button("Recargar JSON"):
            st.session_state.export_data = load_json(json_path)

        frames = list_frames(frames_dir)
        if not frames:
            st.error(f"Sin frames en {frames_dir}")
            return

        names = [f.name for f in frames]
        default_idx = 0
        saved_frame = st.session_state.export_data.get("frame")
        if saved_frame in names:
            default_idx = names.index(saved_frame)
        frame_name = st.selectbox("Frame", names, index=default_idx)
        frame_path = frames_dir / frame_name

    export = st.session_state.export_data
    hsv_src = export.get("hsv_opencv", {})
    post_src = export.get("postprocess", {})

    col_img, col_ctrls = st.columns([1.4, 1])

    with col_ctrls:
        st.subheader("HSV (OpenCV)")
        hsv_ui: dict = {}
        for team in HSV_TEAMS:
            block = hsv_src.get(team, {"h": [0, 179], "s": [0, 255], "v": [0, 255]})
            with st.expander(team, expanded=(team == "fluorescent")):
                h = hsv_slider(team, "h", block["h"][0], block["h"][1], 179)
                s = hsv_slider(team, "s", block["s"][0], block["s"][1], 255)
                v = hsv_slider(team, "v", block["v"][0], block["v"][1], 255)
                hsv_ui[team] = {"h": h, "s": s, "v": v}

        st.subheader("Postproceso (clave)")
        post_ui: dict = {}
        for key, lo, hi, step in POST_KEYS:
            cur = post_src.get(key, lo)
            if isinstance(step, float) or isinstance(cur, float):
                post_ui[key] = float(
                    st.slider(key, float(lo), float(hi), float(cur), float(step))
                )
            else:
                post_ui[key] = int(
                    st.slider(key, int(lo), int(hi), int(cur), int(step))
                )

        draft = apply_ui_to_export(export, hsv_ui, post_ui)
        # conservar white/black del JSON aunque no se editen aquí
        for keep in ("white", "black"):
            if keep in hsv_src:
                draft["hsv_opencv"][keep] = copy.deepcopy(hsv_src[keep])
        draft["frame"] = frame_name

        if st.button("Guardar JSON", type="primary"):
            json_path.write_text(
                json.dumps(draft, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            st.session_state.export_data = draft
            st.success(f"Guardado: {json_path}")

    with col_img:
        bgr = cv2.imread(str(frame_path))
        if bgr is None:
            st.error(f"No se pudo leer {frame_path}")
            return
        p = build_pipeline_params(draft)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        masks = build_all_masks(hsv, p)
        dets = tag_auto_detections(masks.get("_detections_fluo", []))
        overlay = draw_annotations_overlay(bgr, dets)
        rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        st.image(rgb, caption=f"{frame_name} — {len(dets)} cajas fluo", use_container_width=True)

        grass = masks.get("grass")
        fluo = masks.get("fluorescent")
        if grass is not None and fluo is not None:
            m1, m2 = st.columns(2)
            m1.image(grass, caption="Máscara césped", clamp=True, use_container_width=True)
            m2.image(fluo, caption="Máscara fluo", clamp=True, use_container_width=True)


if __name__ == "__main__":
    main()
