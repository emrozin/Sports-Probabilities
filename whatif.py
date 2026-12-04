"""The what-if machine (/whatif/): pick results for upcoming games and see everyone's season odds move.

NFL: playoff, division, top seed and Super Bowl chances (nfl/season.py). Premier League: title, top 4
and relegation chances (epl/simulate.py). Both play the rest of the season out SIMULATIONS times with
the games you picked fixed to your result; every other game is simulated as usual. The "no picks"
version uses the same random draws, so a change in the table comes from your picks, not from noise.
"""

from datetime import date

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from web import day_label, templates

router = APIRouter()
SIMULATIONS = 4000
SEED = 7
SPORTS = {"nfl": "NFL playoffs", "premier-league": "Premier League"}
_cache: dict = {}


def cached(key: str, make):
    today = date.today().isoformat()
    if _cache.get(key + "_day") != today:
        _cache[key], _cache[key + "_day"] = make(), today
    return _cache[key]


# ---------------------------------------------------------------- NFL

def nfl_state() -> dict | None:
    def make():
        import sqlite3
        from nfl import site
        from nfl.elo import load_nfl_games
        from nfl.model import add_qb_changes
        from nfl.season import current_season, setup
        if not site.DB_PATH.exists():
            return None
        with sqlite3.connect(site.DB_PATH) as conn:
            games = add_qb_changes(load_nfl_games(conn))
        today = date.today().isoformat()
        season = current_season(games, today)
        reg = games[(games["season"] == season) & (games["game_type"] == "REG")]
        if reg[reg["status"] == "scheduled"].empty:
            return None
        s = setup(games, season, today)
        left = reg.set_index("id").loc[list(s["remaining_ids"])].reset_index()
        return {"setup": s, "games": left, "season": season}
    return cached("nfl", make)


def nfl_page(picks: dict) -> dict | None:
    from nfl import site
    from nfl.season import simulate
    state = nfl_state()
    if state is None:
        return None
    s, left = state["setup"], state["games"]
    forced = {gid: (1 if side == "h" else -1) for gid, side in picks.items() if side in ("h", "a") and gid in set(left["id"])}
    base = cached("nfl_base", lambda: simulate(s, n=SIMULATIONS, seed=SEED)).set_index("team")
    now = simulate(s, n=SIMULATIONS, seed=SEED, forced=forced).set_index("team") if forced else base
    rows = []
    for team in now.sort_values(["playoffs", "champion", "wins"], ascending=False).index:
        r, b = now.loc[team], base.loc[team]
        rows.append({"team": site.team_name(team), "code": team, "wins": f"{r['wins']:.1f}",
                     "cells": [cell(r[c], b[c]) for c in ("playoffs", "division", "top_seed", "champion")]})
    weeks = []
    for week, part in left.groupby("week", sort=True):
        weeks.append({"label": f"Week {int(week)}", "games": [
            {"id": int(g.id), "away": site.team_name(g.away), "home": site.team_name(g.home), "when": day_label(g.date),
             "pick": picks.get(int(g.id), ""), "choices": [("a", g.away), ("", "Model"), ("h", g.home)]}
            for g in part.sort_values(["date", "home"]).itertuples()]})
    return {"columns": ["Playoffs", "Division", "Top seed", "Super Bowl"], "rows": rows, "weeks": weeks,
            "picked": len(forced), "season": state["season"], "first_open": 1}


# ---------------------------------------------------------------- Premier League

def epl_state() -> dict | None:
    def make():
        import app
        from epl.simulate import remaining_fixtures
        d = app.data()
        finished = d["finished"]
        if finished.empty:
            return None
        season = finished["season"].max()
        season_games = finished[finished["season"] == season]
        model = app.cached_ratings()
        ratings = model["ratings"]

        def expected_goals(home, away):
            attack = lambda t: ratings["attack"].get(t, 1.0)
            defense = lambda t: ratings["defense"].get(t, 1.0)
            return (model["base"] * model["home_adv"] * attack(home) / defense(away),
                    model["base"] * attack(away) / defense(home))
        with app.connect() as conn:
            upcoming = app.load_upcoming(conn, date.today().isoformat())
        return {"table": app.league_table(finished, season), "fixtures": remaining_fixtures(season_games),
                "expected_goals": expected_goals, "upcoming": upcoming, "season": season}
    return cached("epl", make)


def epl_page(picks: dict) -> dict | None:
    from epl.simulate import simulate_season
    state = epl_state()
    if state is None:
        return None
    up = state["upcoming"]
    ids = {int(g.id): (g.home, g.away) for g in up.itertuples()}
    word = {"h": "home", "d": "draw", "a": "away"}
    forced = {ids[gid]: word[side] for gid, side in picks.items() if gid in ids and side in word}

    def run(f):
        sim = simulate_season(state["table"], state["fixtures"], state["expected_goals"], SIMULATIONS, SEED, forced=f)
        p = sim["position_probs"]
        n = len(sim["teams"])
        return pd.DataFrame({"title": p[:, 0], "top4": p[:, :4].sum(1), "relegated": p[:, n - 3:].sum(1),
                             "points": sim["expected_points"]}, index=sim["teams"])
    base = cached("epl_base", lambda: run(None))
    now = run(forced) if forced else base
    rows = [{"team": t, "code": t, "wins": f"{now.at[t, 'points']:.0f}",
             "cells": [cell(now.at[t, c], base.at[t, c]) for c in ("title", "top4", "relegated")]}
            for t in now.sort_values(["points", "title"], ascending=False).index]
    days = []
    for d, part in up.groupby("date", sort=True):
        days.append({"label": day_label(d), "games": [
            {"id": int(g.id), "away": g.away, "home": g.home, "when": "", "pick": picks.get(int(g.id), ""),
             "choices": [("h", g.home), ("d", "Draw"), ("a", g.away), ("", "Model")]}
            for g in part.itertuples()]})
    return {"columns": ["Title", "Top 4", "Relegated"], "rows": rows, "weeks": days, "picked": len(forced),
            "season": f"{state['season']}/{(state['season'] + 1) % 100:02d}", "points": True, "first_open": 3}


# ---------------------------------------------------------------- shared

def cell(p: float, before: float) -> dict:
    from web import odds_text
    change = round((p - before) * 100)
    return {"text": odds_text(p), "value": float(p),
            "change": f"{change:+d}".replace("-", "−") if change else "", "dir": "up" if change > 0 else "down" if change < 0 else ""}


@router.get("/whatif/", response_class=HTMLResponse)
def whatif(request: Request, sport: str = "nfl"):
    if sport not in SPORTS:
        raise HTTPException(status_code=404)
    picks = {}
    for key, value in request.query_params.items():
        if key.startswith("g") and key[1:].isdigit() and value in ("h", "a", "d"):
            picks[int(key[1:])] = value
    try:
        page = nfl_page(picks) if sport == "nfl" else epl_page(picks)
    except Exception:                 # no data for this sport on this computer
        page = None
    return templates.TemplateResponse(request, "whatif.html", {
        "active": "whatif", "sport": "today", "sport_key": sport, "sport_choices": SPORTS, "page": page})
