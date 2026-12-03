"""Does adjusting for missing players improve the Premier League model? Fit on 2016/17-2020/21, check once on
2021/22 onward, the way every other change to the model was tested.

Usage:
    python -m epl.tune_availability

There's no free history of pre-match team news (FPL's injury flags only show the present; the
snapshots in records/availability/ start in October 2026). So history is approximated with what
the Fantasy Premier League data does have, every player's minutes in every match:

  regular       played at least 60% of his team's minutes in its previous 6 league matches
  likely out    a regular who played no minutes in either of his team's previous 2 matches (a
                forecaster knew this before kickoff: it catches injuries and suspensions that
                last more than a match, which is most of what team news reports)
  actually out  a regular who didn't play in this match (known only after the teams are named:
                an upper bound on what perfect team news could be worth)

Two ways of counting a team's absences were tried: missing regulars weighted by FPL price (price above a
replacement level, as a share of the team's 11 most expensive regulars) and simply the number of missing
regulars out of 11. Each team's expected goals are multiplied by exp(-attack x its own absences) and
exp(+defense x the opponent's), and the two weights are fitted by maximum likelihood on the backtest's
expected goals.

Result (December 2026; 1,597 matches to fit on, 1,599 held out): only the upper bound helped, and
only counted by number (held-out log loss 0.9766 -> 0.9736; price-weighted: 0.9776). What could be
inferred before kickoff from past minutes didn't help either way (0.9770 and 0.9775): long injuries
drop out of the "regulars" window, and the weekly refits already absorb them. The count version's
weights (attack 0.092, defense 0.594: missing regulars mostly mean conceding more) are what the
live experiment uses. The count version was tried after seeing the price version's held-out
result, so treat its gain as a little optimistic.

Live, "likely out" is replaced by the real thing: regulars that FPL flags injured, suspended or
unavailable, or gives a 25% chance or less of playing (epl/availability.py).
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from epl.import_fpl_values import FIRST_SEASON, load_season, team_mapping
from epl.model import load_games
from epl.run_backtest import BACKTEST_NAME, BACKTEST_VERSION

DB_PATH = Path("data/sports.db")
REGULAR_SHARE = 0.6        # share of the team's minutes over the window to count as a regular
WINDOW = 6                 # matches looked back on to find regulars
OUT_RUN = 2                # matches in a row without minutes before a regular counts as likely out
REPLACEMENT_PRICE = 4.5    # £m: an FPL price any squad's reserves have
TOP_REGULARS = 11
TUNING_LAST_SEASON = 2020  # fit on 2016/17-2020/21; 2021/22 onward is the held-out check


def player_matches(seasons=range(FIRST_SEASON, 2027)) -> pd.DataFrame:
    """One row per player per league match: season, date, team, opponent, minutes, price."""
    frames = []
    for season in seasons:
        df = load_season(season)
        home = df["was_home"].astype(str).str.lower() == "true"
        home_team = df[~home].groupby("fixture")["opponent_team"].first().rename("home_id")
        away_team = df[home].groupby("fixture")["opponent_team"].first().rename("away_id")
        rows = df.join(home_team, on="fixture").join(away_team, on="fixture").dropna(subset=["home_id", "away_id"]).copy()
        rows["team_id"] = np.where(home[rows.index], rows["home_id"], rows["away_id"]).astype(int)
        rows["kickoff"] = pd.to_datetime(rows["kickoff_time"], utc=True)
        rows["date"] = rows["kickoff"].dt.tz_convert("Europe/London").dt.strftime("%Y-%m-%d")
        rows["price"] = rows["value"] / 10
        frames.append(rows[["season", "fixture", "element", "team_id", "home_id", "away_id", "date", "kickoff",
                            "minutes", "price", "team_h_score", "team_a_score"]])
    return pd.concat(frames, ignore_index=True)


def missing_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """For every team in every match: the share of its regulars' value that was likely out and actually out."""
    rows = rows.sort_values("kickoff")
    out = []
    for (season, team), part in rows.groupby(["season", "team"], sort=False):
        matches = part.drop_duplicates("fixture")[["fixture", "date", "kickoff"]].sort_values("kickoff").reset_index(drop=True)
        mins = part.pivot_table(index="fixture", columns="element", values="minutes", aggfunc="sum").reindex(matches["fixture"]).fillna(0)
        price = part.pivot_table(index="fixture", columns="element", values="price", aggfunc="last").reindex(matches["fixture"]).ffill()
        for i in range(WINDOW, len(matches)):
            window = mins.iloc[i - WINDOW:i]
            share = window.sum() / (90 * WINDOW)
            regulars = share[share >= REGULAR_SHARE].index
            if len(regulars) == 0:
                continue
            value = (price.iloc[i - 1][regulars] - REPLACEMENT_PRICE).clip(lower=0.1)
            total = value.sort_values(ascending=False).head(TOP_REGULARS).sum()
            likely = [p for p in regulars if (mins.iloc[i - OUT_RUN:i][p] == 0).all()]
            actual = [p for p in regulars if mins.iloc[i][p] == 0]
            out.append({"season": season, "team": team, "date": matches["date"][i],
                        "likely_out": value[likely].sum() / total, "actually_out": value[actual].sum() / total,
                        "n_likely": len(likely), "n_actual": len(actual)})
    return pd.DataFrame(out)


def log_loss(df: pd.DataFrame, attack: float, defense: float, column: str) -> float:
    """Mean 1X2 log loss after adjusting each side's expected goals for its own and its opponent's absences."""
    lam_h = df["exp_home"] * np.exp(-attack * df[f"home_{column}"] + defense * df[f"away_{column}"])
    lam_a = df["exp_away"] * np.exp(-attack * df[f"away_{column}"] + defense * df[f"home_{column}"])
    goals = np.arange(11)
    ph = poisson.pmf(goals[None, :], lam_h.to_numpy()[:, None])
    pa = poisson.pmf(goals[None, :], lam_a.to_numpy()[:, None])
    grid = ph[:, :, None] * pa[:, None, :]
    home = np.tril(np.ones((11, 11)), -1)
    p = {"H": (grid * home).sum((1, 2)), "D": np.trace(grid, axis1=1, axis2=2), "A": (grid * home.T).sum((1, 2))}
    actual = np.where(df["home_score"] > df["away_score"], "H", np.where(df["home_score"] < df["away_score"], "A", "D"))
    chosen = np.select([actual == "H", actual == "D", actual == "A"], [p["H"], p["D"], p["A"]])
    return float(-np.log(chosen / (p["H"] + p["D"] + p["A"])).mean())


def fit(df: pd.DataFrame, column: str) -> tuple[float, float]:
    result = minimize(lambda w: log_loss(df, w[0], w[1], column), x0=[0.3, 0.3], method="Nelder-Mead",
                      options={"xatol": 1e-3, "fatol": 1e-6})
    return float(result.x[0]), float(result.x[1])


def load_frame(conn) -> pd.DataFrame:
    games = load_games(conn)
    goals = pd.read_sql("""SELECT game_id AS id, exp_home, exp_away FROM prediction_goals
                           WHERE model_name = ? AND model_version = ?""", conn, params=(BACKTEST_NAME, BACKTEST_VERSION))
    games = games.merge(goals, on="id")
    rows = player_matches()
    mapping = team_mapping(rows.rename(columns={}), games[["date", "home", "away", "home_score", "away_score"]])
    rows["team"] = [mapping.get((s, t)) for s, t in zip(rows["season"], rows["team_id"])]
    shares = missing_shares(rows.dropna(subset=["team"]))
    shares["count_likely"], shares["count_actual"] = shares["n_likely"] / 11, shares["n_actual"] / 11
    for side in ("home", "away"):
        part = shares.rename(columns={c: f"{side}_{c}" for c in ("likely_out", "actually_out", "n_likely", "n_actual",
                                                                  "count_likely", "count_actual")})
        games = games.merge(part.drop(columns="season").rename(columns={"team": side}), on=["date", side], how="left")
    return games.dropna(subset=["home_likely_out", "away_likely_out"])


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    df = load_frame(conn)
    tune, held = df[df["season"] <= TUNING_LAST_SEASON], df[df["season"] > TUNING_LAST_SEASON]
    print(f"{len(df):,} matches with player data: {len(tune):,} to fit on, {len(held):,} held out.")
    print(f"Regulars likely out per team-match: {df[['home_n_likely', 'away_n_likely']].stack().mean():.2f} "
          f"(actually out: {df[['home_n_actual', 'away_n_actual']].stack().mean():.2f})\n")
    print(f"{'Version':<44}{'attack':>8}{'defense':>9}{'tuning':>9}{'held out':>10}")
    print(f"{'The model as it is':<44}{'':>17}{log_loss(tune, 0, 0, 'likely_out'):>9.4f}{log_loss(held, 0, 0, 'likely_out'):>10.4f}")
    for column, label in (("likely_out", "By price: likely out (before kickoff)"),
                          ("actually_out", "By price: actually out (upper bound)"),
                          ("count_likely", "By number: likely out (before kickoff)"),
                          ("count_actual", "By number: actually out (upper bound)")):
        attack, defense = fit(tune, column)
        print(f"{label:<44}{attack:>8.3f}{defense:>9.3f}{log_loss(tune, attack, defense, column):>9.4f}"
              f"{log_loss(held, attack, defense, column):>10.4f}")
    conn.close()


if __name__ == "__main__":
    main()
