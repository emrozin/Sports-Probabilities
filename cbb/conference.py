"""Conference tournaments: each team's chance of winning its conference tournament (and the automatic NCAA bid).

Usage:
    python -m cbb.conference            # this season's odds, saved for the site
    python -m cbb.conference --record   # ...and added to records/cbb_conference_odds.csv
    python -m cbb.conference --test     # the backtest: odds on 1 February and 1 March of past seasons

How it works:
- Formats differ (how many teams qualify, who gets byes), so each conference's bracket is learned
  from its own tournament last season: the games ESPN labels as that conference's tournament are rebuilt
  into a bracket (cbb.tournament.tree_from_games), and each team in it is replaced by its seed (its
  place in that season's conference standings). That bracket of seeds is this season's format. A
  conference whose format changed (new members, a new number of qualifiers) is adjusted: seeds
  beyond its membership are dropped. A conference without a tournament last season (a new or
  re-formed one) gets a standard bracket: every team qualifies, top seeds get the byes.
- The rest of the regular season is played out SIMULATIONS times with the model (cbb/model.py),
  conference games decide the standings (ties broken by conference point margin, then at random),
  the standings fill the bracket, and the bracket is played out on neutral courts (most conference
  tournaments are; a few play early rounds at the higher seed's arena, which this ignores).
- Each simulated season also shifts every team's rating at random (RATING_SD points), since a
  rating in February is itself uncertain. Tested on 2015-16 to 2018-19, it didn't help, so it's off.

Backtest (python -m cbb.conference --test; formats from each season's own tournament, ratings and
results from before the date): held out, 2020-21 to 2025-26 (376 tournaments, odds on 1 February
and 1 March), log loss 1.53 for the champion against 2.42 for giving every team the same chance
(1.58 on 1 February, 1.47 on 1 March). Calibrated: teams given 5-15% won 11% of the time, 15-30%
won 19%, 30-50% won 42%, over 50% won 67% (given 61%); the favorite won 44% (given 41%).
"""

import sqlite3
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from cbb.model import MARGIN_SD, NON_D1, current_fit, load_games
from cbb.tournament import leaves, tree_from_games

DB_PATH = Path("data/sports.db")
RECORD_PATH = Path("records/cbb_conference_odds.csv")
SIMULATIONS = 5_000
RATING_SD = 0.0      # tested 0, 2 and 4 points on 2015-16 to 2018-19: no shift was best (2 tied, 4 worse)
EXCLUDE = "Men's Basketball Championship|NIT|CBI|CIT|Crown|Invitational|Classic"


def tournament_games(games: pd.DataFrame, season: int, conference: str | None = None) -> pd.DataFrame:
    """A season's conference tournament games: same-conference games in February or March that ESPN labels
    '... Tournament', '... Championship' or '... Playoffs' (each conference words it its own way)."""
    notes = games["notes"].fillna("")
    part = games[(games["season"] == season) & (games["home_conference"] == games["away_conference"])
                 & notes.str.contains("tournament|championship|playoffs", case=False)
                 & ~notes.str.contains(EXCLUDE, case=False)
                 & (pd.to_datetime(games["date"]).dt.month.isin([2, 3]))]
    if conference is not None:
        part = part[part["home_conference"] == conference]
    return part.sort_values(["date", "id"])


def regular_conference_games(games: pd.DataFrame, season: int) -> pd.DataFrame:
    part = games[(games["season"] == season) & (games["home_conference"] == games["away_conference"])
                 & games["home_conference"].notna() & (games["conference_game"] == 1)]
    return part.drop(tournament_games(games, season).index, errors="ignore")


def standings(conf_games: pd.DataFrame) -> list[str]:
    """Teams in order: conference win percentage, then conference point margin."""
    played = conf_games[conf_games["status"] == "final"]
    rows = {}
    for g in played.itertuples():
        margin = g.home_score - g.away_score
        for team, m in ((g.home_team, margin), (g.away_team, -margin)):
            w, l, pm = rows.get(team, (0, 0, 0.0))
            rows[team] = (w + (m > 0), l + (m < 0), pm + m)
    for team in set(conf_games["home_team"]) | set(conf_games["away_team"]):
        rows.setdefault(team, (0, 0, 0.0))
    table = pd.DataFrame([(t, w, l, pm) for t, (w, l, pm) in rows.items()], columns=["team", "w", "l", "pm"])
    table["pct"] = table["w"] / (table["w"] + table["l"]).clip(lower=1)
    return table.sort_values(["pct", "pm", "team"], ascending=[False, False, True])["team"].tolist()


def seed_tree(tree, order: list[str]):
    """A bracket of teams -> the same bracket of seeds (1 = top of the standings)."""
    if isinstance(tree, str):
        return order.index(tree) + 1
    return (seed_tree(tree[0], order), seed_tree(tree[1], order))


def templates(games: pd.DataFrame, season: int) -> dict:
    """{conference: bracket of seeds} from that season's tournaments."""
    out = {}
    regular = regular_conference_games(games, season)
    for conf, tour in tournament_games(games, season).groupby("home_conference"):
        order = standings(regular[regular["home_conference"] == conf])
        tree = tree_from_games(tour, "home_team", "away_team")
        if tree is None or any(t not in order for t in leaves(tree)):
            continue
        out[conf] = seed_tree(tree, order)
    return out


def fit_template(tree, n_teams: int):
    """Drop seeds a smaller conference doesn't have: a game against a missing seed becomes a bye."""
    if isinstance(tree, int):
        return tree if tree <= n_teams else None
    left, right = fit_template(tree[0], n_teams), fit_template(tree[1], n_teams)
    if left is None or right is None:
        return left if right is None else right
    return (left, right)


def standard_template(n_teams: int):
    """The usual bracket for n teams: 1 v 16, 8 v 9, ... in a field of the next power of two, the top seeds
    getting byes where there aren't enough teams."""
    order = [1]
    while len(order) < n_teams:
        size = 2 * len(order)
        order = [x for s in order for x in (s, size + 1 - s)]
    slots = order
    while len(slots) > 1:
        slots = [(slots[i], slots[i + 1]) for i in range(0, len(slots), 2)]
    return fit_template(slots[0], n_teams)


def strength(model: dict) -> pd.Series:
    r = model["ratings"]
    return r["offense"] + r["defense"]


def simulate(games: pd.DataFrame, season: int, as_of: str, model: dict, formats: dict,
             n: int = SIMULATIONS, rating_sd: float = RATING_SD, seed: int = 0) -> pd.DataFrame:
    """One row per conference team: its chance of being the top seed and of winning the tournament."""
    rng = np.random.default_rng(seed)
    rating = strength(model)
    home_adv = model["home_adv"]
    conf_games = regular_conference_games(games, season)
    rows = []
    for conf, part in conf_games.groupby("home_conference"):
        teams = sorted(set(part["home_team"]) | set(part["away_team"]))
        if len(teams) < 4:
            continue
        idx = {t: i for i, t in enumerate(teams)}
        r = np.array([rating.get(t, rating.mean()) for t in teams])
        shift = rng.normal(0, rating_sd, (n, len(teams)))
        known = part[(part["status"] == "final") & (part["date"] < as_of)]
        left = part[~part.index.isin(known.index)]
        wins = np.zeros((n, len(teams)))
        margin_sum = np.zeros((n, len(teams)))
        for g in known.itertuples():
            m = g.home_score - g.away_score
            wins[:, idx[g.home_team]] += m > 0
            wins[:, idx[g.away_team]] += m < 0
            margin_sum[:, idx[g.home_team]] += m
            margin_sum[:, idx[g.away_team]] -= m
        if len(left):
            h = np.array([idx[t] for t in left["home_team"]])
            a = np.array([idx[t] for t in left["away_team"]])
            edge = np.where(left["neutral_site"].to_numpy() == 1, 0.0, home_adv)
            m = (r[h] - r[a] + edge) + shift[:, h] - shift[:, a] + rng.normal(0, MARGIN_SD, (n, len(h)))
            for k in range(len(h)):
                wins[:, h[k]] += m[:, k] > 0
                wins[:, a[k]] += m[:, k] < 0
                margin_sum[:, h[k]] += m[:, k]
                margin_sum[:, a[k]] -= m[:, k]
        bracket = fit_template(formats[conf], len(teams)) if conf in formats else standard_template(len(teams))
        champs = np.zeros(len(teams))
        top = np.zeros(len(teams))
        strength_sim = r[None, :] + shift
        # order: wins, then margin, then a random tiebreak
        keys = wins * 1e6 + margin_sum + rng.random((n, len(teams))) * 1e-3
        orders = np.argsort(-keys, axis=1)                       # n x teams: seed k -> team orders[:, k-1]
        top += np.bincount(orders[:, 0], minlength=len(teams))

        def play(node, sim):
            if isinstance(node, int):
                return orders[sim, node - 1]
            a, b = play(node[0], sim), play(node[1], sim)
            p = norm.cdf((strength_sim[sim, a] - strength_sim[sim, b]) / MARGIN_SD)
            return a if rng.random() < p else b
        for sim in range(n):
            champs[play(bracket, sim)] += 1
        qualifiers = len(leaves_of(bracket))
        for t, i in idx.items():
            rows.append({"conference": conf, "team": t, "wins": wins[:, i].mean(),
                         "games": len(part[(part["home_team"] == t) | (part["away_team"] == t)]),
                         "top_seed": top[i] / n, "qualify": float((np.argsort(orders, axis=1)[:, i] < qualifiers).mean()),
                         "champion": champs[i] / n})
    return pd.DataFrame(rows)


def leaves_of(tree) -> list:
    return [tree] if isinstance(tree, int) else leaves_of(tree[0]) + leaves_of(tree[1])


# ---------------------------------------------------------------- the backtest

def season_test(games: pd.DataFrame, seasons, dates=("02-01", "03-01"), n: int = 1000,
                rating_sd: float = RATING_SD) -> pd.DataFrame:
    """For past seasons: the odds on each date (format from that season's own tournament, known in
    advance; ratings and results only from before the date), next to who won."""
    rows = []
    for season in seasons:
        formats = templates(games, season)
        winners = {}
        for conf, tour in tournament_games(games, season).groupby("home_conference"):
            final = tour.iloc[-1]
            winners[conf] = final["home_team"] if final["home_score"] > final["away_score"] else final["away_team"]
        for d in dates:
            as_of = f"{season + 1}-{d}"
            model = current_fit(games, as_of, season)
            odds = simulate(games, season, as_of, model, formats, n=n, rating_sd=rating_sd)
            odds["season"], odds["as_of"] = season, as_of
            odds["won"] = [winners.get(c) == t for c, t in zip(odds["conference"], odds["team"])]
            rows.append(odds[odds["conference"].isin(winners)])
    return pd.concat(rows, ignore_index=True)


def score(test: pd.DataFrame) -> dict:
    """Log loss of the champion's chance (per conference), against giving every team the same chance."""
    p = test.loc[test["won"], "champion"].clip(lower=1e-4)
    teams = test.groupby(["season", "as_of", "conference"])["team"].transform("size")
    flat = 1 / teams[test["won"]]
    bins = pd.cut(test["champion"], [0, 0.05, 0.15, 0.3, 0.5, 1.0], include_lowest=True)
    calibration = test.groupby(bins, observed=True).agg(given=("champion", "mean"), happened=("won", "mean"), teams=("won", "size"))
    return {"tournaments": int(test["won"].sum()), "log_loss": float(-np.log(p).mean()),
            "flat": float(-np.log(flat).mean()), "calibration": calibration}


# ---------------------------------------------------------------- this season

def current_season(games: pd.DataFrame) -> int:
    return int(games["season"].max())


def save(conn, odds: pd.DataFrame, as_of: str) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS cbb_conference_odds (
                        season INTEGER, as_of TEXT, conference TEXT, team TEXT, wins REAL, games INTEGER,
                        top_seed REAL, qualify REAL, champion REAL, PRIMARY KEY (season, as_of, conference, team))""")
    conn.executemany("INSERT OR REPLACE INTO cbb_conference_odds VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     [(int(r.season), as_of, r.conference, r.team, float(r.wins), int(r.games), float(r.top_seed),
                       float(r.qualify), float(r.champion)) for r in odds.itertuples()])
    conn.commit()


def export(odds: pd.DataFrame) -> None:
    """Add today's odds to the public record (one row per team per day)."""
    old = pd.read_csv(RECORD_PATH) if RECORD_PATH.exists() else pd.DataFrame()
    new = odds[["season", "as_of", "conference", "team", "top_seed", "qualify", "champion"]].round(4)
    both = pd.concat([old, new], ignore_index=True).drop_duplicates(["season", "as_of", "conference", "team"], keep="last")
    RECORD_PATH.parent.mkdir(exist_ok=True)
    both.sort_values(["as_of", "conference", "champion"], ascending=[True, True, False]).to_csv(RECORD_PATH, index=False)


def main(argv: list[str] | None = None, today: str | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    conn = sqlite3.connect(DB_PATH)
    games = load_games(conn)
    if "--test" in argv:
        tune = season_test(games, range(2015, 2019))       # 2015-16 to 2018-19
        held = season_test(games, range(2020, 2025 + 1))   # 2020-21 onward (COVID cut 2019-20's tournaments short)
        for label, test in (("Tuning (2015-16 to 2018-19)", tune), ("Held out (2020-21 on)", held)):
            s = score(test)
            print(f"{label}: {s['tournaments']} tournaments, log loss {s['log_loss']:.3f} "
                  f"(every team the same chance: {s['flat']:.3f})")
            print(s["calibration"].round(3).to_string(), "\n")
        return
    today = today or date.today().isoformat()
    season = current_season(games)
    played = games[(games["season"] == season) & (games["status"] == "final")]
    if played.empty or today[5:7] in ("04", "05", "06", "07", "08", "09", "10"):
        print("No college basketball season under way; no conference tournament odds.")
        return
    formats = templates(games, season - 1)
    model = current_fit(games, today, season)
    odds = simulate(games, season, today, model, formats)
    odds["season"] = season
    save(conn, odds, today)
    if "--record" in argv:
        export(odds.assign(as_of=today))
    standard = sorted(set(odds["conference"]) - set(formats))
    print(f"Conference tournament odds for {odds['conference'].nunique()} conferences ({SIMULATIONS:,} simulations)."
          + (f" No tournament last season, so a standard bracket for: {', '.join(standard)}." if standard else ""))
    for conf, part in odds.sort_values("champion", ascending=False).groupby("conference"):
        best = part.head(3)
        print(f"  {conf:<18}" + ", ".join(f"{r.team} {r.champion:.0%}" for r in best.itertuples()))
    conn.close()


if __name__ == "__main__":
    main()
