#!/usr/bin/env python3
"""Extrae frames del vídeo piloto (por defecto: 5 s @ 30 fps → 150 JPG)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data/frames/chunk_001_30fps_5s"
DEFAULT_DURATION_SEC = 5.0
DEFAULT_FPS = 30  # mitad de 60 fps


def extract_frames(
    video_path: Path,
    out_dir: Path,
    *,
    duration_sec: float = DEFAULT_DURATION_SEC,
    fps: int = DEFAULT_FPS,
    start_number: int = 1,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "image_%06d.jpg")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-t",
        str(duration_sec),
        "-vf",
        f"fps={fps}",
        "-start_number",
        str(start_number),
        pattern,
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("image_*.jpg"))


def main() -> None:
    if len(sys.argv) < 2:
        print(
            "Uso: python extract_frames_60fps.py VIDEO "
            "[OUT_DIR] [DURACION_SEG] [FPS]",
            file=sys.stderr,
        )
        sys.exit(2)
    video = Path(sys.argv[1]).expanduser()
    if not video.is_file():
        print(f"Vídeo no encontrado: {video}", file=sys.stderr)
        sys.exit(1)
    out = DEFAULT_OUT
    duration = DEFAULT_DURATION_SEC
    fps = DEFAULT_FPS
    if len(sys.argv) > 2:
        out = Path(sys.argv[2])
    if len(sys.argv) > 3:
        duration = float(sys.argv[3])
    if len(sys.argv) > 4:
        fps = int(sys.argv[4])
    frames = extract_frames(video, out, duration_sec=duration, fps=fps)
    print(
        f"OK: {len(frames)} frames en {out} "
        f"({duration}s @ {fps} fps, esperado ~{int(duration * fps)})"
    )


if __name__ == "__main__":
    main()
