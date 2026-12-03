"""An experimental team-news adjustment for Premier League forecasts, kept apart from the official model.

epl/tune_availability.py found that knowing which regulars miss a match is worth something on the
held-out seasons (a team without its regulars mostly concedes more), but only when the absences
are known exactly; what a forecaster could infer from past minutes alone didn't help. Real team
news (FPL's injury and suspension flags) is in between, and there's no history of it to test on.
So this version is computed alongside the official forecast, recorded before kickoff in its own
file (records/epl_news_predictions.csv), and shown on match pages as an experiment. Once the live
record shows whether it beats the official forecast, it can replace it or be dropped.
"""

import math
from pathlib import Path

import pandas as pd

from epl.model import scoreline_grid

NEWS_NAME, NEWS_VERSION = "poisson_xg_news", "v1"
RECORD_PATH = Path("records/epl_news_predictions.csv")
# fitted on 2016/17-2020/21 with the regulars who actually missed each match (epl/tune_availability.py)
ATTACK = 0.092      # a team's expected goals shrink by exp(-ATTACK x its missing regulars / 11)
DEFENSE = 0.594     # and its opponent's grow by exp(DEFENSE x its missing regulars / 11)
REGULAR_STARTS = 0.6
OUT = {"injured", "suspended", "unavailable", "not eligible"}
UNLIKELY = 25       # FPL's chance of playing this round, at or below which a player counts as out


def regulars_out(snapshot: pd.DataFrame, team: str) -> list[str]:
    """Regulars (started at least 60% of the team's games so far) that FPL rules out or rates 25% or less to play."""
    if snapshot.empty:
        return []
    squad = snapshot[snapshot["team"] == team]
    if squad.empty:
        return []
    games = max(int(squad["starts"].max()), 1)
    chance = pd.to_numeric(squad["chance_this_round"], errors="coerce")
    out = squad["status"].isin(OUT) | (chance.notna() & (chance <= UNLIKELY))
    return squad[(squad["starts"] >= REGULAR_STARTS * games) & out]["name"].tolist()


def adjust(exp_home: float, exp_away: float, out_home: int, out_away: int) -> tuple[float, float]:
    """Expected goals after each side's missing regulars."""
    home = exp_home * math.exp(-ATTACK * out_home / 11 + DEFENSE * out_away / 11)
    away = exp_away * math.exp(-ATTACK * out_away / 11 + DEFENSE * out_home / 11)
    return home, away


def chances(exp_home: float, exp_away: float) -> dict:
    grid = scoreline_grid(exp_home, exp_away)
    home = sum(grid[i, j] for i in range(grid.shape[0]) for j in range(grid.shape[1]) if i > j)
    draw = sum(grid[i, i] for i in range(grid.shape[0]))
    total = grid.sum()
    return {"home": home / total, "draw": draw / total, "away": (total - home - draw) / total}
