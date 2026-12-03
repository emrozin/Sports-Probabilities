"""Three ideas for the Premier League model that were tested in December 2026 and didn't make it in.

Usage:
    python -m epl.experiments          # all three (a few minutes)

Each is fitted or chosen on 2016/17-2020/21 and checked once on 2021/22-2025/26, against the current
model's walk-forward backtest (with Championship matches rating promoted teams). Log loss:

                                                 tuning    held out
    The current model                            0.9507    0.9757
    1. Squad value, fading (weight 3, shr. 4)    0.9526    0.9769
    2. Elo blended in (20% Elo, K 15)            0.9505    0.9754
    3. Short rest (3 days or fewer)              0.9484    0.9776    (0.9500 / 0.9760 on these matches)
       Coming off a European game                0.9500    0.9764

1. Squad value helped before the Championship matches were added (epl/tune_value_fade.py), but both
   fix the same thing, newly promoted teams, and on top of the Championship data no squad-value
   setting tried (weights 0.5-3, shrinkage 0.5-4, fading every 6 or 12 rounds) beat the model on the
   tuning seasons.
2. Unlike the cross-league European model (ucl/elo.py), the Premier League model is far ahead of a
   plain Elo rating (0.9834 held out), so mixing Elo in barely moves it: 0.0003, not worth the parts.
3. Days since each club's previous Premier League or European match (ESPN's cup schedules; the FA
   Cup and League Cup aren't in the data): short rest fitted well on the tuning seasons and then
   made the held-out ones worse, the sign of fitting noise. A European game midweek did nothing.
   The NFL (nfl/experiments.py) found the same for byes and short weeks.
"""

import glob
import sqlite3

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from epl.import_espn_fixtures import our_name
from epl.model import backtest, load_games, load_squad_values, load_with_championship
from ucl.elo import chances as elo_chances, ordered_logit

DB_PATH = "data/sports.db"
TUNING_LAST = 2020
OUTCOME = {"away": 0, "draw": 1, "home": 2}


def log_loss(home, draw, away, y) -> float:
    p = np.choose(y, [away, draw, home])
    return float(-np.log(p).mean())


def squad_value(games, values, base) -> None:
    bt = backtest(games, 2016, squad_values_by_week=values, value_weight=3, shrinkage=4, value_fade_rounds=12)
    both = base[["id", "season", "result"]].merge(bt[["id", "model_home", "model_draw", "model_away"]], on="id")
    for label, part in (("tuning", both[both["season"] <= TUNING_LAST]), ("held out", both[both["season"] > TUNING_LAST])):
        y = part["result"].map(OUTCOME).to_numpy()
        print(f"  squad value {label}: {log_loss(part.model_home, part.model_draw, part.model_away, y):.4f}")


def elo_diffs(games: pd.DataFrame, k: float, home_adv: float) -> dict:
    rating, out = {}, {}
    for g in games.sort_values(["date", "id"]).itertuples():
        rh, ra = rating.get(g.home, 1500.0), rating.get(g.away, 1500.0)
        d = rh - ra + home_adv
        out[g.id] = d
        expected = 1 / (1 + 10 ** (-d / 400))
        actual = 1.0 if g.home_score > g.away_score else 0.0 if g.home_score < g.away_score else 0.5
        margin = abs(g.home_score - g.away_score)
        change = k * (1 if margin <= 1 else 1.5 if margin == 2 else (11 + margin) / 8) * (actual - expected)
        rating[g.home], rating[g.away] = rh + change, ra - change
    return out


def elo_blend(games, base) -> None:
    y = base["result"].map(OUTCOME).to_numpy()
    tune, held = (base["season"] <= TUNING_LAST).to_numpy(), (base["season"] > TUNING_LAST).to_numpy()
    rows = []
    for k in (15, 20, 30):
        for home_adv in (50, 65):
            diff = base["id"].map(elo_diffs(games, k, home_adv)).to_numpy(float)
            q = elo_chances(diff, ordered_logit(diff[tune], y[tune]))
            for share in (0, 0.2, 0.3, 0.4, 0.5, 1.0):
                p = [(1 - share) * base[f"model_{o}"].to_numpy() + share * q[o] for o in ("home", "draw", "away")]
                rows.append((k, home_adv, share, log_loss(*[x[tune] for x in p], y[tune]), log_loss(*[x[held] for x in p], y[held])))
    table = pd.DataFrame(rows, columns=["K", "home", "elo_share", "tuning", "held_out"])
    best = table.sort_values("tuning").iloc[0]
    print("  Elo, chosen on the tuning seasons:", best.round(4).to_dict())


def rest_days(conn, games) -> pd.DataFrame:
    """Each club's days since its previous Premier League or European match, and whether that was European."""
    known = set(games["home"]) | set(games["away"])
    teams = pd.read_csv("data/raw/espn_soccer/teams.csv", dtype=str).drop_duplicates("team_id", keep="last")
    names = dict(zip(teams["team_id"], teams["name"]))
    cups = []
    for path in glob.glob("data/raw/espn_soccer/uefa.*.csv"):
        d = pd.read_csv(path, dtype={"home_id": str, "away_id": str})
        d = d[d["status"] == "final"]
        for side in ("home", "away"):
            club = d[f"{side}_id"].map(names).map(lambda n: our_name(n, known) if isinstance(n, str) else None)
            cups.append(pd.DataFrame({"team": club, "date": d["date"], "europe": 1}).dropna())
    league = pd.concat([games[[s, "date"]].rename(columns={s: "team"}) for s in ("home", "away")]).assign(europe=0)
    every = pd.concat([league] + cups).drop_duplicates(["team", "date"]).sort_values(["team", "date"])
    when = pd.to_datetime(every["date"])
    every["rest"] = (when - when.groupby(every["team"]).shift()).dt.days
    every["after_europe"] = every.groupby("team")["europe"].shift()
    return every[every["europe"] == 0].set_index(["team", "date"])[["rest", "after_europe"]]


def rest(conn, games, base) -> None:
    table = rest_days(conn, games)
    df = base.merge(games[["id", "date", "home", "away"]], on="id")
    for side in ("home", "away"):
        r = table.reindex(pd.MultiIndex.from_arrays([df[side], df["date"]])).reset_index(drop=True)
        df[f"{side}_short"] = (r["rest"] <= 3).astype(float).to_numpy()
        df[f"{side}_europe"] = ((r["after_europe"] == 1) & (r["rest"] <= 4)).astype(float).to_numpy()
        df = df[r["rest"].notna().to_numpy()] if side == "away" else df
    goals = np.arange(11)
    lower = np.tril(np.ones((11, 11)), -1)

    def loss(part, attack, defense, column):
        lh = part["exp_home"] * np.exp(-attack * part[f"home_{column}"] + defense * part[f"away_{column}"])
        la = part["exp_away"] * np.exp(-attack * part[f"away_{column}"] + defense * part[f"home_{column}"])
        grid = poisson.pmf(goals[None, :], lh.to_numpy()[:, None])[:, :, None] * poisson.pmf(goals[None, :], la.to_numpy()[:, None])[:, None, :]
        p = np.stack([(grid * lower.T).sum((1, 2)), np.trace(grid, axis1=1, axis2=2), (grid * lower).sum((1, 2))], 1)
        p /= p.sum(1, keepdims=True)
        y = part["result"].map(OUTCOME).to_numpy()
        return float(-np.log(p[np.arange(len(y)), y]).mean())

    tune, held = df[df["season"] <= TUNING_LAST], df[df["season"] > TUNING_LAST]
    for column in ("short", "europe"):
        w = minimize(lambda x: loss(tune, x[0], x[1], column), [0, 0], method="Nelder-Mead").x
        print(f"  {column}: tuning {loss(tune, 0, 0, column):.4f} -> {loss(tune, *w, column):.4f}, "
              f"held out {loss(held, 0, 0, column):.4f} -> {loss(held, *w, column):.4f}")


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    games = load_with_championship(conn)
    base = backtest(games, 2016)
    y = base["result"].map(OUTCOME).to_numpy()
    for label, mask in (("tuning", base["season"] <= TUNING_LAST), ("held out", base["season"] > TUNING_LAST)):
        print(f"Current model, {label}: {log_loss(base.model_home[mask], base.model_draw[mask], base.model_away[mask], y[mask.to_numpy()]):.4f}")
    print("1. Squad value, fading"); squad_value(games, load_squad_values(conn, source="fpl_preseason"), base)
    print("2. Elo blended in"); elo_blend(games, base)
    print("3. Rest and European games"); rest(conn, load_games(conn), base)


if __name__ == "__main__":
    main()
