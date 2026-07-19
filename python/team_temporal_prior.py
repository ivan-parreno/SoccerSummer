"""Priors de tamaño por equipo que se actualizan entre frames (EMA suave)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from ball_learning import is_ball
from detection_postprocess import (
    DEFAULT_SIZE_PRIOR_A,
    DEFAULT_SIZE_PRIOR_B,
    DEFAULT_SIZE_PRIOR_SIGMA_LOG,
    filter_by_size_prior,
    player_size_prior,
)

TEAMS = ("fluorescent", "white_black")
EMA_ALPHA = 0.18


def _fit_ab(samples: list[tuple[float, float]]) -> tuple[float, float]:
    if not samples:
        return DEFAULT_SIZE_PRIOR_A, DEFAULT_SIZE_PRIOR_B
    pts = sorted(samples, key=lambda x: x[0])
    if len(pts) == 1:
        cy, h = pts[0]
        return DEFAULT_SIZE_PRIOR_A, round(h - DEFAULT_SIZE_PRIOR_A * cy, 2)
    cy_top, h_top = pts[0]
    cy_bot, h_bot = pts[-1]
    if abs(cy_bot - cy_top) >= 12.0:
        a = (h_bot - h_top) / (cy_bot - cy_top)
        b = h_top - a * cy_top
        return round(float(a), 5), round(float(b), 2)
    cys = np.array([p[0] for p in pts], dtype=float)
    hs = np.array([p[1] for p in pts], dtype=float)
    a, b = np.polyfit(cys, hs, 1)
    return round(float(a), 5), round(float(b), 2)


class TeamTemporalPrior:
    def __init__(self) -> None:
        self.a: dict[str, float] = {t: DEFAULT_SIZE_PRIOR_A for t in TEAMS}
        self.b: dict[str, float] = {t: DEFAULT_SIZE_PRIOR_B for t in TEAMS}
        self.sigma_log: dict[str, float] = {
            t: DEFAULT_SIZE_PRIOR_SIGMA_LOG for t in TEAMS
        }
        self.frame_count = 0
        self.last_frame: str | None = None

    def params_for_team(self, team: str, base: dict) -> dict:
        out = copy.deepcopy(base)
        out["size_prior_enabled"] = True
        out["size_prior_a"] = self.a.get(team, DEFAULT_SIZE_PRIOR_A)
        out["size_prior_b"] = self.b.get(team, DEFAULT_SIZE_PRIOR_B)
        out["size_prior_sigma_log"] = self.sigma_log.get(
            team, DEFAULT_SIZE_PRIOR_SIGMA_LOG
        )
        return out

    def score_detection(self, det: dict, base_p: dict) -> float:
        team = det.get("team", "")
        p = self.params_for_team(team, base_p) if team in TEAMS else base_p
        return player_size_prior(
            float(det["cy"]),
            int(det.get("area", det["w"] * det["h"])),
            p,
            w=int(det["w"]),
            h=int(det["h"]),
        )

    def update_from_detections(
        self,
        detections: list[dict],
        frame_name: str,
        *,
        alpha: float = EMA_ALPHA,
        min_score: float = 0.35,
    ) -> None:
        """Aprende curva altura(cy) por equipo a partir de detecciones fiables."""
        if self.last_frame == frame_name:
            return
        self.last_frame = frame_name
        self.frame_count += 1

        by_team: dict[str, list[tuple[float, float]]] = {t: [] for t in TEAMS}
        for d in detections:
            if is_ball(d):
                continue
            team = d.get("team")
            if team not in TEAMS:
                continue
            score = float(d.get("player_size_score", 0.0))
            if score < min_score and self.frame_count > 1:
                score = self.score_detection(d, {})
            if score < min_score and self.frame_count > 2:
                continue
            by_team[team].append((float(d["cy"]), float(d["h"])))

        for team in TEAMS:
            samples = by_team[team]
            if len(samples) < 2:
                continue
            na, nb = _fit_ab(samples)
            self.a[team] = round((1 - alpha) * self.a[team] + alpha * na, 5)
            self.b[team] = round((1 - alpha) * self.b[team] + alpha * nb, 2)

    def apply_to_detections(
        self,
        detections: list[dict],
        base_p: dict,
    ) -> list[dict]:
        out: list[dict] = []
        for d in detections:
            if is_ball(d):
                out.append(copy.deepcopy(d))
                continue
            team = d.get("team", "")
            p_team = (
                self.params_for_team(team, base_p)
                if team in TEAMS
                else base_p
            )
            det = copy.deepcopy(d)
            det["player_size_score"] = round(
                player_size_prior(
                    float(det["cy"]),
                    int(det.get("area", det["w"] * det["h"])),
                    p_team,
                    w=int(det["w"]),
                    h=int(det["h"]),
                ),
                3,
            )
            out.append(det)
        return filter_by_size_prior(out, {**base_p, "size_prior_enabled": True})

    def summary(self) -> dict[str, Any]:
        return {
            "frames_seen": self.frame_count,
            "fluorescent": {"a": self.a["fluorescent"], "b": self.b["fluorescent"]},
            "white_black": {"a": self.a["white_black"], "b": self.b["white_black"]},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "a": dict(self.a),
            "b": dict(self.b),
            "sigma_log": dict(self.sigma_log),
            "frame_count": self.frame_count,
            "last_frame": self.last_frame,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TeamTemporalPrior:
        obj = cls()
        if not data:
            return obj
        for team in TEAMS:
            if team in data.get("a", {}):
                obj.a[team] = float(data["a"][team])
            if team in data.get("b", {}):
                obj.b[team] = float(data["b"][team])
            if team in data.get("sigma_log", {}):
                obj.sigma_log[team] = float(data["sigma_log"][team])
        obj.frame_count = int(data.get("frame_count", 0))
        obj.last_frame = data.get("last_frame")
        return obj


def init_temporal_prior_state(session_state: Any) -> TeamTemporalPrior:
    if "team_temporal_prior" not in session_state:
        session_state.team_temporal_prior = TeamTemporalPrior().to_dict()
    return TeamTemporalPrior.from_dict(session_state.team_temporal_prior)


def save_temporal_prior_state(session_state: Any, prior: TeamTemporalPrior) -> None:
    session_state.team_temporal_prior = prior.to_dict()
