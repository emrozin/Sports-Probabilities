"""Would knowing which players are missing improve college basketball predictions? (December 2026)

Usage:
    python -m cbb.players_test      # needs data/raw/cbb_box/box_<espn season>.pkl (fetched once, below)

ESPN's player box scores (from sportsdataverse-data) list every player in every game, with his minutes
and whether he didn't play. For each team in each game:
  regulars       players who averaged 20+ minutes over the team's earlier games this season (3 or more)
  importance     a regular's share of the team's points in those games
  missed last    regulars who didn't play in the team's previous game: a forecaster knows this before
                 tip-off (college injury reports are thin, so this is the usable signal)
  actually out   regulars who didn't play in this game: known only once the game starts (an upper bound)
The backtest's expected margin (cbb_points_backtest v3) moves by k points per unit of importance
missing (a regular with 20% of the points is 0.2), k fitted on 2010-11 to 2017-18 and checked once on
2018-19 to 2025-26, as the model itself was.
"""

import io
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from cbb.model import MARGIN_SD

DB_PATH = Path("data/sports.db")
BOX_DIR = Path("data/raw/cbb_box")
URL = ("https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
       "espn_mens_college_basketball_player_boxscores/player_box_{espn_season}.csv")
COLUMNS = ["game_id", "game_date", "team_id", "athlete_id", "athlete_display_name", "minutes", "points", "did_not_play", "home_away"]
REGULAR_MINUTES = 20
MIN_GAMES = 3
HELD_OUT_FROM = 2018


def box(espn_season: int) -> pd.DataFrame:
    path = BOX_DIR / f"box_{espn_season}.pkl"
    if not path.exists():
        BOX_DIR.mkdir(parents=True, exist_ok=True)
        r = requests.get(URL.format(espn_season=espn_season), timeout=600)
        r.raise_for_status()
        pd.read_csv(io.BytesIO(r.content), usecols=lambda c: c in COLUMNS, low_memory=False).to_pickle(path)
    return pd.read_pickle(path)


def absences(df: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game: the importance of its regulars who missed its previous game, and of
    those who missed this one."""
    df = df.copy()
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
    df.loc[df["did_not_play"].astype(str).str.lower() == "true", "minutes"] = 0
    df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0)
    out = []
    for team, part in df.groupby("team_id"):
        order = part.drop_duplicates("game_id")[["game_id", "game_date", "home_away"]].sort_values(["game_date", "game_id"])
        mins = part.pivot_table(index="game_id", columns="athlete_id", values="minutes", aggfunc="sum").reindex(order["game_id"]).fillna(0)
        pts = part.pivot_table(index="game_id", columns="athlete_id", values="points", aggfunc="sum").reindex(order["game_id"]).fillna(0)
        cum_min, cum_pts = mins.cumsum().shift().fillna(0), pts.cumsum().shift().fillna(0)
        team_pts = pts.sum(axis=1).cumsum().shift().fillna(0)
        for i in range(MIN_GAMES, len(order)):
            regular = cum_min.iloc[i] / i >= REGULAR_MINUTES
            if not regular.any() or team_pts.iloc[i] <= 0:
                continue
            importance = (cum_pts.iloc[i] / team_pts.iloc[i])[regular]
            missed_last = (mins.iloc[i - 1][regular] == 0)
            missed_now = (mins.iloc[i][regular] == 0)
            out.append({"game_id": order["game_id"].iloc[i], "home_away": order["home_away"].iloc[i],
                        "missed_last": float(importance[missed_last].sum()), "actually_out": float(importance[missed_now].sum()),
                        "n_last": int(missed_last.sum()), "n_now": int(missed_now.sum())})
    return pd.DataFrame(out)


def load(conn) -> pd.DataFrame:
    preds = pd.read_sql("""
        SELECT g.id, g.season, g.home_score, g.away_score, i.source_game_id,
               MAX(CASE WHEN p.outcome = 'home' THEN p.probability END) AS p_home, pg.exp_home - pg.exp_away AS margin
        FROM predictions p
        JOIN games g ON g.id = p.game_id
        JOIN cbb_game_info i ON i.game_id = g.id
        JOIN prediction_goals pg ON pg.game_id = g.id AND pg.model_name = p.model_name AND pg.model_version = p.model_version
        WHERE p.model_name = 'cbb_points_backtest' AND p.model_version = 'v3' AND g.status = 'final' AND g.season <= 2025
        GROUP BY g.id""", conn)
    preds["source_game_id"] = pd.to_numeric(preds["source_game_id"], errors="coerce")
    frames = []
    for season in sorted(preds["season"].unique()):
        a = absences(box(int(season) + 1))
        if a.empty:
            continue
        wide = a.pivot_table(index="game_id", columns="home_away", values=["missed_last", "actually_out", "n_last", "n_now"])
        wide.columns = [f"{side}_{col}" for col, side in wide.columns]
        frames.append(wide.reset_index())
        print(f"  {season}-{(season + 1) % 100:02d}: {len(wide):,} games with box scores", flush=True)
    feats = pd.concat(frames, ignore_index=True).rename(columns={"game_id": "source_game_id"})
    df = preds.merge(feats, on="source_game_id").dropna(subset=["home_missed_last", "away_missed_last"])
    return df[df["home_score"] != df["away_score"]]


def loss(df: pd.DataFrame, k: float, column: str) -> float:
    margin = df["margin"] - k * (df[f"home_{column}"] - df[f"away_{column}"])
    p = norm.cdf(margin / MARGIN_SD).clip(1e-6, 1 - 1e-6)
    won = df["home_score"] > df["away_score"]
    return float(-np.where(won, np.log(p), np.log(1 - p)).mean())


def main(argv=None) -> None:
    conn = sqlite3.connect(DB_PATH)
    df = load(conn)
    tune, held = df[df["season"] < HELD_OUT_FROM], df[df["season"] >= HELD_OUT_FROM]
    print(f"\n{len(df):,} games: {len(tune):,} to fit on, {len(held):,} held out. "
          f"Regulars who missed their team's previous game, per team-game: "
          f"{df[['home_n_last', 'away_n_last']].stack().mean():.2f}; out of the game itself: "
          f"{df[['home_n_now', 'away_n_now']].stack().mean():.2f}.\n")
    print(f"{'Version':<44}{'k (points)':>11}{'tuning':>9}{'held out':>10}")
    print(f"{'The model as it is':<44}{'':>11}{loss(tune, 0, 'missed_last'):>9.4f}{loss(held, 0, 'missed_last'):>10.4f}")
    for column, label in (("missed_last", "Regulars who missed the previous game"), ("actually_out", "Regulars actually out (upper bound)")):
        k = minimize_scalar(lambda x: loss(tune, x, column), bounds=(0, 60), method="bounded").x
        print(f"{label:<44}{k:>11.1f}{loss(tune, k, column):>9.4f}{loss(held, k, column):>10.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
