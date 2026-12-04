"""The matchup calculator (/matchup/): any two teams in a sport, at either team's ground or a neutral one.

Every sport uses the same model its game pages use, as it stands today:
  Premier League      the Premier League goals model (app.cached_ratings)
  European clubs      the Europe-wide model (ucl/model.py): any two clubs from the big five leagues,
                      including clubs from different leagues, as in a European cup tie
  NFL                 points model with each team's current starting quarterback
  NBA                 players model with each team's expected lineup and today's injuries
  College football    points model with each team's latest starting quarterback
  College basketball  points model
A neutral venue: two-outcome sports drop the home edge; the soccer goals models split it evenly.
"""

import math
from datetime import date

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from web import templates

router = APIRouter()

SPORTS = {"premier-league": "Premier League", "europe": "European clubs", "nfl": "NFL", "nba": "NBA",
          "cfb": "College football", "cbb": "College basketball"}
SOCCER = {"premier-league", "europe"}
BIG_FIVE = {"eng.1": "England", "esp.1": "Spain", "ger.1": "Germany", "ita.1": "Italy", "fra.1": "France"}


# ---------------------------------------------------------------- teams

def teams(sport: str) -> list[str]:
    """The teams in a sport's current season, as the calculator lists them."""
    if sport == "premier-league":
        import app
        games = app.data()["games"]
        current = games[games["season"] == games["season"].max()]
        model = app.cached_ratings()
        return sorted(t for t in set(current["home"]) | set(current["away"]) if t in model["ratings"].index)
    if sport == "europe":
        return sorted(europe_clubs())
    if sport == "nfl":
        from nfl import site
        games = site.data()["games"]
        current = games[games["season"] == games["season"].max()]
        return sorted(set(current["home"]) | set(current["away"]))
    if sport == "nba":
        from nba import site
        return sorted(site.data()["teams"].index)
    if sport in ("cfb", "cbb"):
        site = college_site(sport)
        games = site.data()["games"]
        season = games["season"].max()
        if sport == "cbb":
            current = games[(games["season"] == season)]
            sides = pd.concat([current[["home_team", "home_conference"]].set_axis(["team", "conf"], axis=1),
                               current[["away_team", "away_conference"]].set_axis(["team", "conf"], axis=1)])
        else:
            current = games[(games["season"] == season)]
            sides = pd.concat([current[["home", "home_conference"]].set_axis(["team", "conf"], axis=1),
                               current[["away", "away_conference"]].set_axis(["team", "conf"], axis=1)])
        return sorted(set(sides.dropna()["team"]))
    raise HTTPException(status_code=404)


def europe_clubs() -> dict:
    """{club name: (ESPN id, country)} for this season's clubs in the big five leagues."""
    from ucl import site
    soccer = site.data()["soccer"]
    if soccer.empty:
        return {}
    league = soccer[soccer["competition"].isin(BIG_FIVE)]
    current = league[league["season"] == league["season"].max()]
    clubs = {}
    for side in ("home", "away"):
        for club_id, comp in zip(current[f"{side}_id"], current["competition"]):
            clubs[site.name_of(club_id)] = (club_id, BIG_FIVE[comp])
    return clubs


def college_site(sport: str):
    if sport == "cfb":
        from cfb import site
    else:
        from cbb import site
    return site


def label(sport: str, team: str) -> str:
    """How a team is shown: the NFL's are stored by abbreviation."""
    if sport == "nfl":
        from nfl import site
        return site.team_name(team)
    return team


# ---------------------------------------------------------------- predictions

def two_way(p_a: float, a_points: float, b_points: float) -> dict:
    margin = a_points - b_points
    return {"a": p_a, "b": 1 - p_a, "a_points": a_points, "b_points": b_points, "margin": margin,
            "total": a_points + b_points}


def soccer(exp_a: float, exp_b: float, grid: np.ndarray, chances: dict | None = None) -> dict:
    """Chances and goal markets from an expected-goals grid (A's goals down, B's across)."""
    n = grid.shape[0]
    p = {"a": float(sum(grid[i, j] for i in range(n) for j in range(n) if i > j)),
         "draw": float(np.trace(grid)), "b": float(sum(grid[i, j] for i in range(n) for j in range(n) if i < j))}
    total = sum(p.values())
    p = {k: v / total for k, v in p.items()}
    if chances:
        p = chances
    flat = sorted(((grid[i, j], i, j) for i in range(min(n, 7)) for j in range(min(n, 7))), reverse=True)[:5]
    over = float(sum(grid[i, j] for i in range(n) for j in range(n) if i + j > 2.5))
    return {**p, "a_goals": exp_a, "b_goals": exp_b, "over": over,
            "both_score": float(1 - grid[0, :].sum() - grid[:, 0].sum() + grid[0, 0]),
            "scores": [{"a": i, "b": j, "p": float(q)} for q, i, j in flat]}


def predict(sport: str, a: str, b: str, venue: str) -> dict:
    """venue: 'a' (A at home), 'b' (B at home) or 'neutral'."""
    home, away = (b, a) if venue == "b" else (a, b)
    neutral = venue == "neutral"
    flip = venue == "b"

    if sport == "premier-league":
        import app
        from epl.model import scoreline_grid
        model = app.cached_ratings()
        r = model["ratings"]
        edge = math.sqrt(model["home_adv"]) if neutral else model["home_adv"]
        away_edge = math.sqrt(model["home_adv"]) if neutral else 1.0
        exp_h = model["base"] * edge * r.loc[home, "attack"] / r.loc[away, "defense"]
        exp_aw = model["base"] * away_edge * r.loc[away, "attack"] / r.loc[home, "defense"]
        exp_a, exp_b = (exp_aw, exp_h) if flip else (exp_h, exp_aw)
        return soccer(exp_a, exp_b, scoreline_grid(exp_a, exp_b))

    if sport == "europe":
        from ucl import site
        from ucl.model import predict as europe_predict
        model = site.current_model(league=True)
        clubs = europe_clubs()
        same_league = clubs[home][1] == clubs[away][1]
        p = europe_predict(model, clubs[home][0], clubs[away][0], neutral=neutral, europe=not same_league)
        exp_a, exp_b = (p["exp_away"], p["exp_home"]) if flip else (p["exp_home"], p["exp_away"])
        grid = p["grid"].T if flip else p["grid"]
        chances = None
        if same_league:               # a league game: the blended chances the league pages show
            chances = {"a": p["away"] if flip else p["home"], "draw": p["draw"], "b": p["home"] if flip else p["away"]}
        return soccer(exp_a, exp_b, grid, chances)

    if sport == "nfl":
        from nfl import site
        from nfl.model import predict as nfl_predict
        model = site.cached_model()
        qb = {t: nfl_starter(site, t) for t in (home, away)}
        p = nfl_predict(model, home, away, neutral=neutral, home_qb=qb[home][0], away_qb=qb[away][0],
                        home_qb_starts=qb[home][1], away_qb_starts=qb[away][1])
        out = two_way_from(p, flip)
        out["notes"] = [f"Quarterbacks: {qb[a][0]} for {site.team_name(a)}, {qb[b][0]} for {site.team_name(b)}."] if all(isinstance(qb[t][0], str) for t in (a, b)) else []
        return out

    if sport == "nba":
        from nba import live, site
        from nba.model import predict as nba_predict
        cur = site.current()
        today = date.today().isoformat()
        lineup = lambda t: live.expected_lineup(t, cur["latest"], site.data()["rosters"], cur["out"], today)
        p = nba_predict(cur["model"], home, away, lineup(home), lineup(away), neutral=neutral)
        out = two_way_from(p, flip)
        out["notes"] = ["Lineups leave out the players on today's injury report."]
        return out

    if sport in ("cfb", "cbb"):
        site = college_site(sport)
        model = site.current_model()
        if sport == "cfb":
            from cfb.model import predict as cfb_predict
            games = site.data()["games"]
            starters = site.starters_before(games[games["status"] == "final"], date.today().isoformat())
            hq, aq = starters.get(home, (None, np.nan)), starters.get(away, (None, np.nan))
            p = cfb_predict(model, home, away, neutral=neutral, home_qb=hq[0], away_qb=aq[0],
                            home_qb_starts=hq[1], away_qb_starts=aq[1])
        else:
            from cbb.model import predict as cbb_predict
            p = cbb_predict(model, home, away, neutral=neutral)
        return two_way_from(p, flip)

    raise HTTPException(status_code=404)


def nfl_starter(site, team: str) -> tuple:
    games = site.data()["games"]
    own = games[(games["home"] == team) | (games["away"] == team)].sort_values("date")
    if own.empty:
        return None, np.nan
    upcoming = own[own["status"] == "scheduled"]
    g = upcoming.iloc[0] if len(upcoming) else own.iloc[-1]
    side = "home" if g["home"] == team else "away"
    return g.get(f"{side}_qb_expected"), g.get(f"{side}_qb_starts", np.nan)


def two_way_from(p: dict, flip: bool) -> dict:
    """A model's home/away prediction as team A/team B (A is the home side unless flip)."""
    if flip:
        return two_way(1 - p["home_win"], p["away_points"], p["home_points"])
    return two_way(p["home_win"], p["home_points"], p["away_points"])


# ---------------------------------------------------------------- the page

def pct(p: float) -> str:
    v = p * 100
    return "<1" if v < 0.5 else ">99" if v > 99.5 else f"{v:.0f}"


@router.get("/matchup/", response_class=HTMLResponse)
def matchup_page(request: Request, sport: str = "premier-league", a: str | None = None, b: str | None = None,
                 venue: str = "a"):
    if sport not in SPORTS or venue not in ("a", "b", "neutral"):
        raise HTTPException(status_code=404)
    try:
        options = teams(sport)
    except HTTPException:
        raise
    except Exception:           # this sport's data isn't there (a fresh install)
        options = []
    result, error = None, None
    if len(options) >= 2:
        a = a if a in options else options[0]
        b = b if b in options and b != a else next(t for t in options if t != a)
        try:
            result = predict(sport, a, b, venue)
        except Exception:
            error = "The model can't rate one of these teams yet."
    name = lambda t: label(sport, t)
    labels = {"a": f"At {name(a)}", "b": f"At {name(b)}", "neutral": "Neutral venue"} if a and b else {}
    choices = sorted(((t, name(t)) for t in options), key=lambda x: x[1])
    countries = {name: country for name, (_, country) in europe_clubs().items()} if sport == "europe" else {}
    return templates.TemplateResponse(request, "matchup.html", {
        "active": "matchup", "sport_key": sport, "sport_choices": SPORTS, "options": choices, "a": a, "b": b,
        "a_name": name(a) if a else None, "b_name": name(b) if b else None,
        "venue": venue, "venue_labels": labels, "result": result, "error": error, "soccer": sport in SOCCER,
        "pct": pct, "countries": countries, "sport": "today"})
