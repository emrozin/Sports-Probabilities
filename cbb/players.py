"""Missing players for live college basketball forecasts (version 4 of the live model).

cbb/players_test.py found that regulars who missed their team's previous game tend to miss the next
one too, and that allowing for them improves the forecasts: each unit of "importance" missing (a
regular's share of his team's points this season) costs about MISSING_POINTS points of margin.
Fitted on 2010-11 to 2017-18; on the held-out 2018-19 to 2025-26 seasons (39,255 games) log loss
went from 0.5478 to 0.5473, better in 7 of the 8 seasons.

Live: this season's ESPN box scores (sportsdataverse-data, refreshed at most every REFRESH_HOURS),
each team's regulars (20+ minutes a game so far, 3+ games), and the ones who didn't play in its
latest game. College injury reports are thin, so "missed the last game" is the signal: a player who
returns gets counted again as soon as he plays.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from cbb.players_test import BOX_DIR, MIN_GAMES, REGULAR_MINUTES, URL, box

MISSING_POINTS = 10.2       # points of margin per unit of importance missing (cbb/players_test.py)
REFRESH_HOURS = 12


def current_box(espn_season: int) -> pd.DataFrame:
    """This season's box scores, downloaded again when the saved copy is older than REFRESH_HOURS."""
    path = BOX_DIR / f"box_{espn_season}.pkl"
    if path.exists() and time.time() - path.stat().st_mtime > REFRESH_HOURS * 3600:
        path.unlink()
    try:
        return box(espn_season)
    except Exception as err:           # the feed is down: use what's saved, or nothing
        print(f"  Couldn't download this season's box scores ({err}); no missing-player adjustment.")
        return pd.read_pickle(path) if path.exists() else pd.DataFrame()


def missing_now(df: pd.DataFrame) -> dict:
    """{ESPN team id: (importance of regulars who missed its latest game, their names or ids)}."""
    if df.empty:
        return {}
    df = df.copy()
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
    df.loc[df["did_not_play"].astype(str).str.lower() == "true", "minutes"] = 0
    df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0)
    out = {}
    for team, part in df.groupby("team_id"):
        order = part.drop_duplicates("game_id")[["game_id", "game_date"]].sort_values(["game_date", "game_id"])
        if len(order) < MIN_GAMES + 1:
            continue
        mins = part.pivot_table(index="game_id", columns="athlete_id", values="minutes", aggfunc="sum").reindex(order["game_id"]).fillna(0)
        pts = part.pivot_table(index="game_id", columns="athlete_id", values="points", aggfunc="sum").reindex(order["game_id"]).fillna(0)
        regular = mins.mean() >= REGULAR_MINUTES
        total = pts.to_numpy().sum()
        if not regular.any() or total <= 0:
            continue
        importance = (pts.sum() / total)[regular]
        missed = mins.iloc[-1][regular] == 0
        names = part.drop_duplicates("athlete_id").set_index("athlete_id").get("athlete_display_name")
        who = [names.get(p, str(p)) if names is not None else str(p) for p in importance[missed].index]
        out[int(team)] = (float(importance[missed].sum()), who)
    return out


def team_ids(conn) -> dict:
    """Our team name -> ESPN team id, from the box scores of games already in the database."""
    rows = conn.execute("""SELECT i.source_game_id, h.name, a.name FROM games g
                           JOIN cbb_game_info i ON i.game_id = g.id
                           JOIN teams h ON h.id = g.home_team_id JOIN teams a ON a.id = g.away_team_id
                           WHERE g.status = 'final'""").fetchall()
    return {str(game): (home, away) for game, home, away in rows}


def by_name(conn, df: pd.DataFrame) -> dict:
    """{our team name: (importance missing, names)} for this season."""
    if df.empty:
        return {}
    sides = team_ids(conn)
    ids = {}
    for game, team, home_away in df.drop_duplicates(["game_id", "team_id"])[["game_id", "team_id", "home_away"]].itertuples(index=False):
        pair = sides.get(str(int(game))) if pd.notna(game) else None
        if pair:
            ids[int(team)] = pair[0] if home_away == "home" else pair[1]
    return {ids[t]: v for t, v in missing_now(df).items() if t in ids}


def saved(conn, espn_season: int) -> dict:
    """by_name from the box scores already saved (never downloads: for the website)."""
    path = BOX_DIR / f"box_{espn_season}.pkl"
    return by_name(conn, pd.read_pickle(path)) if path.exists() else {}


def why_row(home: str, away: str, missing: dict) -> dict | None:
    """The 'Missing players' bar for a game page, or None when neither side is missing a regular."""
    h, a = missing.get(home, (0.0, [])), missing.get(away, (0.0, []))
    if h[0] <= 0 and a[0] <= 0:
        return None
    who = "; ".join(f"{names}" for names in (", ".join(h[1]) + f" ({home})" if h[1] else "",
                                             ", ".join(a[1]) + f" ({away})" if a[1] else "") if names)
    return {"label": "Missing players", "value": MISSING_POINTS * (a[0] - h[0]),
            "note": f"Regulars who didn't play their team's last game: {who}"}


def adjust(p: dict, home_missing: float, away_missing: float, margin_sd: float) -> dict:
    """A points-model prediction after each side's missing regulars."""
    from scipy.stats import norm
    shift = MISSING_POINTS * (away_missing - home_missing)
    margin = p["home_points"] - p["away_points"] + shift
    return {**p, "home_points": p["home_points"] + shift / 2, "away_points": p["away_points"] - shift / 2,
            "margin": margin, "home_win": float(norm.cdf(margin / margin_sd))}
