"""Is any model systematically over- or underconfident? A calibration check for every sport.

Usage:
    python -m calibration

For each model, the saved walk-forward backtest predictions (every game predicted from earlier games
only) are compared with what happened. A correction is fitted on that sport's tuning seasons and
checked once on its held-out seasons, the same split each model was built with:

  two outcomes (NFL, NBA, college football and basketball):
      p' = logistic(a * logit(p) + b)       a > 1: the model was too timid; a < 1: overconfident;
                                            b: a home-side bias
  three outcomes (Premier League, La Liga, Bundesliga, Serie A, Ligue 1):
      draw only   p'(draw) scaled by e^d, then renormalized (Poisson models often misjudge draws)
      full        log p'(o) = a * log p(o) + c(o), renormalized (temperature, home and draw terms)

A correction is worth using only if it improves the held-out log loss by a meaningful amount;
otherwise the model was already calibrated and the extra step isn't worth having.
The cups (Champions, Europa and Conference League) are left out: their knockout games count extra
time and penalties in the score, and the league games are the same model.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

DB_PATH = Path("data/sports.db")
# league code: (backtest model, version, first held-out season, last season to score)
MODELS = {
    "NFL": ("nfl_points_qb_backtest", "v3", 2018, 2025),
    "NBA": ("nba_players_backtest", "v2", 2014, 2025),
    "CFB": ("cfb_points_backtest", "v3", 2018, 2025),
    "CBB": ("cbb_points_backtest", "v3", 2018, 2025),
    "EPL": ("poisson_xg_backtest", "v3", 2021, 2025),
    "ESP": ("europe_goals_backtest", "v3", 2021, 2025),
    "GER": ("europe_goals_backtest", "v3", 2021, 2025),
    "ITA": ("europe_goals_backtest", "v3", 2021, 2025),
    "FRA": ("europe_goals_backtest", "v3", 2021, 2025),
}
NAMES = {"NFL": "NFL", "NBA": "NBA", "CFB": "College football", "CBB": "College basketball", "EPL": "Premier League",
         "ESP": "La Liga", "GER": "Bundesliga", "ITA": "Serie A", "FRA": "Ligue 1"}
MEANINGFUL = 0.0005     # held-out log loss gain worth an extra step


def load(conn, league: str) -> pd.DataFrame:
    name, version, _, last = MODELS[league]
    df = pd.read_sql("""
        SELECT g.id, g.season, g.home_score, g.away_score,
               MAX(CASE WHEN p.outcome = 'home' THEN p.probability END) AS home,
               MAX(CASE WHEN p.outcome = 'draw' THEN p.probability END) AS draw,
               MAX(CASE WHEN p.outcome = 'away' THEN p.probability END) AS away
        FROM predictions p JOIN games g ON g.id = p.game_id JOIN leagues l ON l.id = g.league_id
        WHERE l.code = ? AND p.model_name = ? AND p.model_version = ? AND g.status = 'final' AND g.season <= ?
        GROUP BY g.id""", conn, params=(league, name, version, last))
    return df.dropna(subset=["home_score", "away_score", "home"])


# ---------------------------------------------------------------- two outcomes

def two_way_loss(p_home, home_won, a=1.0, b=0.0) -> float:
    p = np.clip(p_home, 1e-6, 1 - 1e-6)
    q = 1 / (1 + np.exp(-(a * np.log(p / (1 - p)) + b)))
    return float(-np.mean(np.where(home_won, np.log(q), np.log(1 - q))))


def two_way(df: pd.DataFrame, held_from: int) -> dict:
    df = df[df["home_score"] != df["away_score"]]
    won = (df["home_score"] > df["away_score"]).to_numpy()
    tune, held = (df["season"] < held_from).to_numpy(), (df["season"] >= held_from).to_numpy()
    p = df["home"].to_numpy()
    a, b = minimize(lambda x: two_way_loss(p[tune], won[tune], *x), [1.0, 0.0], method="Nelder-Mead").x
    return {"games": int(held.sum()), "a": a, "b": b,
            "before": two_way_loss(p[held], won[held]), "after": two_way_loss(p[held], won[held], a, b),
            "tune_before": two_way_loss(p[tune], won[tune]), "tune_after": two_way_loss(p[tune], won[tune], a, b)}


# ---------------------------------------------------------------- three outcomes

def three_way_probs(df: pd.DataFrame, a=1.0, c_home=0.0, c_draw=0.0) -> np.ndarray:
    logs = np.log(np.clip(df[["home", "draw", "away"]].to_numpy(float), 1e-9, 1))
    z = a * logs + np.array([c_home, c_draw, 0.0])
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def outcome(df: pd.DataFrame) -> np.ndarray:
    return np.select([df["home_score"] > df["away_score"], df["home_score"] == df["away_score"]], [0, 1], 2)


def three_way_loss(df, y, a=1.0, c_home=0.0, c_draw=0.0) -> float:
    p = three_way_probs(df, a, c_home, c_draw)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def three_way(df: pd.DataFrame, held_from: int) -> dict:
    y = outcome(df)
    tune, held = df["season"] < held_from, df["season"] >= held_from
    yt, yh = y[tune.to_numpy()], y[held.to_numpy()]
    d = minimize(lambda x: three_way_loss(df[tune], yt, 1.0, 0.0, x[0]), [0.0], method="Nelder-Mead").x[0]
    a, ch, cd = minimize(lambda x: three_way_loss(df[tune], yt, *x), [1.0, 0.0, 0.0], method="Nelder-Mead").x
    draws = three_way_probs(df[held])[:, 1]
    return {"games": int(held.sum()), "draw": d, "a": a, "c_home": ch, "c_draw": cd,
            "before": three_way_loss(df[held], yh), "after_draw": three_way_loss(df[held], yh, 1.0, 0.0, d),
            "after": three_way_loss(df[held], yh, a, ch, cd),
            "draws_predicted": float(draws.mean()), "draws_happened": float((yh == 1).mean())}


def bands(p_given: np.ndarray, happened: np.ndarray, edges=(0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1)) -> pd.DataFrame:
    cut = pd.cut(p_given, edges, include_lowest=True)
    return pd.DataFrame({"given": p_given, "happened": happened}).groupby(cut, observed=True).agg(
        given=("given", "mean"), happened=("happened", "mean"), n=("given", "size"))


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    print(f"{'Model':<20}{'held-out games':>15}{'before':>9}{'after':>9}{'gain':>9}   correction (fitted on the tuning seasons)")
    for league, (_, _, held_from, _) in MODELS.items():
        df = load(conn, league)
        if df.empty:
            continue
        if df["draw"].isna().all():
            r = two_way(df, held_from)
            print(f"{NAMES[league]:<20}{r['games']:>15,}{r['before']:>9.4f}{r['after']:>9.4f}{r['before'] - r['after']:>9.4f}"
                  f"   a {r['a']:.3f}, home {r['b']:+.3f}")
        else:
            r = three_way(df, held_from)
            print(f"{NAMES[league]:<20}{r['games']:>15,}{r['before']:>9.4f}{r['after_draw']:>9.4f}{r['before'] - r['after_draw']:>9.4f}"
                  f"   draws only: x{np.exp(r['draw']):.3f} (predicted {r['draws_predicted']:.1%}, happened {r['draws_happened']:.1%})")
            print(f"{'':<20}{'':>15}{'':>9}{r['after']:>9.4f}{r['before'] - r['after']:>9.4f}"
                  f"   full: a {r['a']:.3f}, home {r['c_home']:+.3f}, draw {r['c_draw']:+.3f}")
    conn.close()


if __name__ == "__main__":
    main()
