"""Website: Premier League pages (upcoming matches, results, table, forecast, track record, backtest,
ratings, team and match pages), plus the NFL pages from nfl/site.py under /nfl/.

Run locally:
    uvicorn app:app --reload
then open http://127.0.0.1:8000 in a browser.

build_site.py renders every page to static HTML for GitHub Pages. For that, links need
a path prefix (the repository name), which comes from the SITE_BASE environment variable.
"""

import os
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from epl.model import (TRAINING_YEARS, add_scores, fit_poisson, goal_markets, load_games, load_market,
                   load_totals, load_with_championship, scoreline_grid)
from epl.predict_upcoming import MODEL_NAME, MODEL_VERSION
from epl.run_backtest import BACKTEST_NAME, BACKTEST_VERSION, HELD_OUT_FROM, START_SEASON
from epl.simulate import remaining_fixtures, simulate_season
import betting
import blend
from epl import blend as epl_blend
from web import BASE, ROOT, day_label, edge, odds_text, ordinal, signed_number, slugify, templates, typical_probability

DB_PATH = ROOT / "data" / "sports.db"

# How each model version scored on the held-out seasons while it was being developed
# (from poisson_model.ipynb, measured on 1,921 matches in September 2026).
DEVELOPMENT = [
    ("Goals only, initial settings", 0.9824),
    ("Goals only, tuned", 0.9813),
    ("Adding expected goals (xG)", 0.9778),
    ("xG with re-tuned recency weighting (current)", 0.9754),
    ("Closing betting market", 0.9592),
]

app = FastAPI(title="Sports probabilities")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def team_url(name: str, season: int | None = None) -> str:
    return f"{BASE}/team/{slugify(name)}/" + (f"{season}/" if season is not None else "")


def match_url(match_date: str, home: str, away: str) -> str:
    """'2026-10-10', 'Arsenal', 'Chelsea' -> '/match/2026-10-10/arsenal-v-chelsea/'"""
    return f"{BASE}/match/{match_date}/{slugify(home)}-v-{slugify(away)}/"


templates.env.globals["team_url"] = team_url


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        sport = "nfl" if request.url.path.startswith(f"{BASE}/nfl/") or request.url.path == f"{BASE}/nfl" else "epl"
        return templates.TemplateResponse(request, "404.html", {"active": None, "sport": sport}, status_code=404)
    return HTMLResponse(str(exc.detail), status_code=exc.status_code)


# ---------------------------------------------------------------- helpers

def connect():
    return closing(sqlite3.connect(DB_PATH))


def season_label(season: int) -> str:
    """2024 -> '2024/25'"""
    return f"{season}/{(season + 1) % 100:02d}"


def percentages(home: float, draw: float, away: float) -> dict:
    """Whole-number percentages that always add up to exactly 100."""
    raw = np.array([home, draw, away]) * 100
    rounded = np.floor(raw).astype(int)
    for i in np.argsort(raw - rounded)[::-1][: 100 - rounded.sum()]:
        rounded[i] += 1
    return dict(zip(["home", "draw", "away"], rounded.tolist()))


def signed(value: int) -> str:
    """12 -> '+12%', -5 -> '−5%' (a true minus sign), 0 -> '0%'"""
    if value > 0:
        return f"+{value}%"
    if value < 0:
        return f"\u2212{-value}%"
    return "0%"


def load_predictions(conn, model_name: str, model_version: str) -> pd.DataFrame:
    """One row per game: model_home, model_draw, model_away."""
    return pd.read_sql("""
        SELECT game_id AS id,
               MAX(CASE WHEN outcome = 'home' THEN probability END) AS model_home,
               MAX(CASE WHEN outcome = 'draw' THEN probability END) AS model_draw,
               MAX(CASE WHEN outcome = 'away' THEN probability END) AS model_away
        FROM predictions
        WHERE model_name = ? AND model_version = ?
        GROUP BY game_id
    """, conn, params=(model_name, model_version))


def load_goals(conn, model_name: str, model_version: str) -> pd.DataFrame:
    """One row per game: the prediction's expected goals (exp_home, exp_away)."""
    return pd.read_sql("""
        SELECT game_id AS id, exp_home, exp_away FROM prediction_goals
        WHERE model_name = ? AND model_version = ?
    """, conn, params=(model_name, model_version))


def load_best_predictions(conn) -> pd.DataFrame:
    """A prediction saved before kickoff where one exists, otherwise the backtest's."""
    live = load_predictions(conn, MODEL_NAME, MODEL_VERSION).merge(
        load_goals(conn, MODEL_NAME, MODEL_VERSION), on="id", how="left")
    back = load_predictions(conn, BACKTEST_NAME, BACKTEST_VERSION).merge(
        load_goals(conn, BACKTEST_NAME, BACKTEST_VERSION), on="id", how="left")
    live["source"] = "Saved before kickoff"
    back["source"] = "Backtest"
    return pd.concat([live, back[~back["id"].isin(live["id"])]], ignore_index=True)


def load_finished(conn) -> pd.DataFrame:
    """Finished EPL matches with results and (where available) Understat xG."""
    df = pd.read_sql("""
        SELECT g.id, g.season, g.date, h.name AS home, a.name AS away, g.home_score, g.away_score,
               x.home_xg, x.away_xg
        FROM games g
        JOIN leagues l ON l.id = g.league_id
        JOIN teams h   ON h.id = g.home_team_id
        JOIN teams a   ON a.id = g.away_team_id
        LEFT JOIN game_xg x ON x.game_id = g.id AND x.source = 'understat'
        WHERE l.code = 'EPL' AND g.status = 'final'
    """, conn)
    df["result"] = np.select(
        [df["home_score"] > df["away_score"], df["home_score"] == df["away_score"]],
        ["home", "draw"], default="away")
    return df


_cache: dict = {}


def data() -> dict:
    """Everything the pages read, loaded once and reused until the database file changes."""
    stamp = DB_PATH.stat().st_mtime
    if _cache.get("stamp") != stamp:
        with connect() as conn:
            _cache.clear()
            _cache.update(
                stamp=stamp,
                finished=load_finished(conn),
                predictions=load_best_predictions(conn),
                backtest=load_predictions(conn, BACKTEST_NAME, BACKTEST_VERSION),
                backtest_goals=load_goals(conn, BACKTEST_NAME, BACKTEST_VERSION),
                closing=load_market(conn, closing=True),
                totals=load_totals(conn, closing=True),
                games=load_games(conn),
            )
    return _cache


def cached_ratings() -> dict:
    """Current model ratings, refitted when the data or the date changes."""
    d, today = data(), date.today().isoformat()
    if d.get("ratings_day") != today:
        with connect() as conn:                      # Premier League and Championship (for promoted teams)
            d["ratings"] = current_ratings(load_with_championship(conn), today)
        d["ratings_day"] = today
    return d["ratings"]


def cached_forecast() -> dict | None:
    """The current season simulated with today's ratings; recomputed when the data or the date changes."""
    d, today = data(), date.today().isoformat()
    if d.get("forecast_day") == today:
        return d["forecast"]
    finished = d["finished"]
    forecast = None
    if not finished.empty:
        season = finished["season"].max()
        season_games = finished[finished["season"] == season]
        model = cached_ratings()
        ratings = model["ratings"]

        def expected_goals(home, away):
            attack = lambda t: ratings["attack"].get(t, 1.0)   # a team with no rating counts as average
            defense = lambda t: ratings["defense"].get(t, 1.0)
            return (model["base"] * model["home_adv"] * attack(home) / defense(away),
                    model["base"] * attack(away) / defense(home))

        table = league_table(finished, season)
        forecast = {"season": season, "table": table,
                    **simulate_season(table, remaining_fixtures(season_games), expected_goals)}
    d["forecast"], d["forecast_day"] = forecast, today
    return forecast


def season_options(seasons, selected, url) -> list[dict]:
    """For the season picker: newest first, each with its page address."""
    return [{"label": season_label(s), "url": url(s), "selected": s == selected}
            for s in sorted(seasons, reverse=True)]


def pct(p: float) -> str:
    """0.083 -> '8.3', 0.42 -> '42': one decimal for small chances, where it matters."""
    return f"{p * 100:.1f}" if p < 0.095 else f"{round(p * 100)}"


def goals_info(exp_home, exp_away, market_over=None, score=None) -> dict:
    """Over/under 2.5, the likeliest scores, and (for a finished match) the chance of its exact score."""
    info = {"over": None, "market_over": None, "top_scores": [], "exact_pct": None}
    if exp_home is not None and pd.notna(exp_home) and pd.notna(exp_away):
        grid = scoreline_grid(exp_home, exp_away)
        markets = goal_markets(grid, top=3)
        info["over"] = round(markets["over_2.5"] * 100)
        info["top_scores"] = [{"score": f"{i}\u2013{j}", "pct": pct(prob)} for i, j, prob in markets["top_scores"]]
        if score is not None and max(score) < grid.shape[0]:
            info["exact_pct"] = pct(grid[score])
    if market_over is not None and pd.notna(market_over):
        info["market_over"] = round(market_over * 100)
    return info


def match_card(m) -> dict:
    """Everything a finished-match row needs (m has game, prediction and market columns)."""
    has_prediction = pd.notna(m.model_home)
    has_market = pd.notna(m.mkt_home)
    card = {
        "home": m.home,
        "away": m.away,
        "url": match_url(m.date, m.home, m.away),
        "date": day_label(m.date, with_year=True),
        "score": f"{m.home_score}\u2013{m.away_score}",
        "result": m.result,
        "model": None, "market": None, "model_actual": None, "market_actual": None, "source": None,
    }
    if has_prediction:
        card["model"] = percentages(m.model_home, m.model_draw, m.model_away)
        card["model_actual"] = round(getattr(m, f"model_{m.result}") * 100)
        card["source"] = m.source
    if has_market:
        card["market"] = percentages(m.mkt_home, m.mkt_draw, m.mkt_away)
        card["market_actual"] = round(getattr(m, f"mkt_{m.result}") * 100)
    card["home_score"], card["away_score"] = int(m.home_score), int(m.away_score)
    card["total_goals"] = int(m.home_score + m.away_score)
    card.update(goals_info(getattr(m, "exp_home", None) if has_prediction else None,
                           getattr(m, "exp_away", None), getattr(m, "mkt_over", None),
                           (int(m.home_score), int(m.away_score))))
    return card


def forecast_summary(df: pd.DataFrame) -> dict | None:
    """Typical probability for the actual result: model vs market, on matches that have both."""
    both = df.dropna(subset=["model_home", "mkt_home"])
    if both.empty:
        return None
    model_p = np.array([getattr(r, f"model_{r.result}") for r in both.itertuples()])
    market_p = np.array([getattr(r, f"mkt_{r.result}") for r in both.itertuples()])
    return {
        "games": len(both),
        "model_typical": typical_probability(-np.log(model_p).mean()),
        "market_typical": typical_probability(-np.log(market_p).mean()),
        "model_closer": int((model_p > market_p).sum()),
    }


def league_table(finished: pd.DataFrame, season: int) -> pd.DataFrame:
    """Standings for one season: sorted by points, goal difference, then goals scored."""
    g = finished[finished["season"] == season]
    home = pd.DataFrame({"team": g["home"], "date": g["date"], "gf": g["home_score"], "ga": g["away_score"],
                         "xgf": g["home_xg"], "xga": g["away_xg"]})
    away = pd.DataFrame({"team": g["away"], "date": g["date"], "gf": g["away_score"], "ga": g["home_score"],
                         "xgf": g["away_xg"], "xga": g["home_xg"]})
    rows = pd.concat([home, away], ignore_index=True)
    rows["outcome"] = np.select([rows["gf"] > rows["ga"], rows["gf"] == rows["ga"]], ["W", "D"], default="L")
    rows["points"] = rows["outcome"].map({"W": 3, "D": 1, "L": 0})

    table = rows.groupby("team").agg(
        played=("outcome", "size"),
        won=("outcome", lambda s: (s == "W").sum()),
        drawn=("outcome", lambda s: (s == "D").sum()),
        lost=("outcome", lambda s: (s == "L").sum()),
        gf=("gf", "sum"), ga=("ga", "sum"), points=("points", "sum"),
        xgf=("xgf", "sum"), xga=("xga", "sum"), xg_games=("xgf", "count"),
    )
    table["gd"] = table["gf"] - table["ga"]
    table["form"] = rows.sort_values("date").groupby("team")["outcome"].apply(lambda s: list(s.tail(5)))
    table = table.reset_index().sort_values(["points", "gd", "gf", "team"],
                                            ascending=[False, False, False, True]).reset_index(drop=True)
    table["position"] = table.index + 1
    return table


def current_ratings(games: pd.DataFrame, today: str) -> dict:
    """Fit the model on everything up to today, exactly as predictions are made."""
    window_start = (pd.Timestamp(today) - pd.DateOffset(years=TRAINING_YEARS)).strftime("%Y-%m-%d")
    train = games[(games["date"] >= window_start) & (games["date"] < today)]
    model = fit_poisson(train, today)
    model["matches_used"] = int((train["division"] == "EPL").sum()) if "division" in train else len(train)
    return model


def rating_text(attack: float, defense: float) -> dict:
    scores = round((attack - 1) * 100)          # vs an average team
    concedes = round((1 / defense - 1) * 100)   # negative is good
    return {
        "scores": signed(scores),
        "scores_class": "good" if scores > 0 else "bad" if scores < 0 else "",
        "concedes": signed(concedes),
        "concedes_class": "good" if concedes < 0 else "bad" if concedes > 0 else "",
    }


# ---------------------------------------------------------------- pages
# Every address ends with "/" so each page can be saved as <address>/index.html for static hosting.

def load_upcoming(conn, today: str) -> pd.DataFrame:
    """Scheduled matches from today on that have a live prediction, with pre-match market odds."""
    matches = pd.read_sql("""
        SELECT g.id, g.date, h.name AS home, a.name AS away,
               MAX(CASE WHEN p.outcome = 'home' THEN p.probability END) AS model_home,
               MAX(CASE WHEN p.outcome = 'draw' THEN p.probability END) AS model_draw,
               MAX(CASE WHEN p.outcome = 'away' THEN p.probability END) AS model_away,
               MAX(pg.exp_home) AS exp_home, MAX(pg.exp_away) AS exp_away
        FROM games g
        JOIN leagues l     ON l.id = g.league_id
        JOIN teams h       ON h.id = g.home_team_id
        JOIN teams a       ON a.id = g.away_team_id
        JOIN predictions p ON p.game_id = g.id
                          AND p.model_name = ? AND p.model_version = ?
        LEFT JOIN prediction_goals pg ON pg.game_id = g.id
                          AND pg.model_name = p.model_name AND pg.model_version = p.model_version
        WHERE l.code = 'EPL' AND g.status = 'scheduled' AND g.date >= ?
        GROUP BY g.id
        ORDER BY g.date, h.name
    """, conn, params=(MODEL_NAME, MODEL_VERSION, today))
    return (matches.merge(load_market(conn, closing=False), on="id", how="left")
                   .merge(load_totals(conn, closing=False), on="id", how="left"))


@app.get("/premier-league/", response_class=HTMLResponse)
def upcoming(request: Request):
    with connect() as conn:
        matches = load_upcoming(conn, date.today().isoformat())

    # the model-market blend, only if it beat the market on the held-out seasons (python -m epl.blend)
    info = epl_blend.load_info()
    blend_weight = info["weight"] if info and info["held_out"]["blend"] < info["held_out"]["market"] else None

    days = []
    for match_date, group in matches.groupby("date", sort=True):
        day_matches = []
        for m in group.itertuples():
            has_market = pd.notna(m.mkt_home)
            day_matches.append({
                "home": m.home,
                "away": m.away,
                "url": match_url(m.date, m.home, m.away),
                "model": percentages(m.model_home, m.model_draw, m.model_away),
                "market": percentages(m.mkt_home, m.mkt_draw, m.mkt_away) if has_market else None,
                **goals_info(m.exp_home, m.exp_away, m.mkt_over),
            })
            day_matches[-1]["edge"] = edge(day_matches[-1]["model"], day_matches[-1]["market"],
                                           {"home": m.home, "away": m.away})
            if blend_weight is not None and has_market:
                b = epl_blend.probabilities({"home": m.model_home, "draw": m.model_draw, "away": m.model_away},
                                            {"home": m.mkt_home, "draw": m.mkt_draw, "away": m.mkt_away}, blend_weight)
                day_matches[-1]["blend"] = percentages(b["home"], b["draw"], b["away"])
        days.append({"label": day_label(match_date), "matches": day_matches})

    return templates.TemplateResponse(request, "upcoming.html", {"active": "upcoming", "days": days})


def week_of(dates: pd.Series) -> pd.Series:
    """The Monday starting each date's week, as 'YYYY-MM-DD'."""
    return pd.to_datetime(dates).dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")


@app.get("/results/", response_class=HTMLResponse)
def results_latest(request: Request):
    return results_page(request, None)


@app.get("/results/{season}/", response_class=HTMLResponse)
def results_season(request: Request, season: str):
    if season.isdigit():
        return results_page(request, int(season))
    try:                        # an old weekly address (/results/2026-10-19/): that week's season
        day = pd.Timestamp(season)
    except ValueError:
        raise HTTPException(status_code=404)
    seasons = set(data()["finished"]["season"])
    start = day.year if day.month >= 7 else day.year - 1
    if start not in seasons:
        raise HTTPException(status_code=404)
    return RedirectResponse(f"{BASE}/results/{start}/", status_code=301)


def results_page(request: Request, season: int | None):
    """A season's results, newest first, each with the chance the model gave it (the same layout
    as the other soccer competitions' results pages)."""
    d = data()
    df = d["finished"].merge(d["predictions"], on="id")
    if df.empty:
        return templates.TemplateResponse(request, "results.html", {"active": "results", "days": []})
    seasons = sorted(df["season"].unique())
    if season is None:
        season = seasons[-1]
    elif season not in seasons:
        raise HTTPException(status_code=404)
    part = (df[df["season"] == season].merge(d["closing"], on="id", how="left")
                                      .merge(d["totals"], on="id", how="left").sort_values(["date", "home"]))
    days = [{"label": day_label(day, with_year=True), "matches": [match_card(m) for m in group.itertuples()]}
            for day, group in sorted(part.groupby("date"), key=lambda kv: kv[0], reverse=True)]
    return templates.TemplateResponse(request, "results.html", {
        "active": "results",
        "days": days,
        "season_name": season_label(season),
        "seasons": season_options(seasons, season, lambda s: f"{BASE}/results/{s}/"),
    })


@app.get("/table/", response_class=HTMLResponse)
def table_latest(request: Request):
    return table_page(request, None)


@app.get("/table/{season}/", response_class=HTMLResponse)
def table_season(request: Request, season: int):
    return table_page(request, season)


def table_page(request: Request, season: int | None):
    finished = data()["finished"]
    if finished.empty:
        return templates.TemplateResponse(request, "table.html", {"active": "table", "rows": []})

    seasons = sorted(finished["season"].unique())
    if season is None:
        season = seasons[-1]
    elif season not in seasons:
        raise HTTPException(status_code=404)
    table = league_table(finished, season)
    relegation_from = len(table) - 2  # the bottom three go down

    # this season's chances from the season simulation (the forecast page has every position)
    odds, favorites, forecast = {}, [], cached_forecast() if season == seasons[-1] else None
    if forecast is not None and forecast["season"] == season:
        probs, n = forecast["position_probs"], len(forecast["teams"])
        for i, team in enumerate(forecast["teams"]):
            odds[team] = {"title": odds_text(probs[i, 0]), "top_four": odds_text(probs[i, :4].sum()),
                          "relegation": odds_text(probs[i, n - 3:].sum()),
                          "expected_points": f"{forecast['expected_points'][i]:.0f}", "p_title": probs[i, 0]}
        favorites = [{"team": t, "pct": o["title"], "url": team_url(t)}
                     for t, o in sorted(odds.items(), key=lambda kv: -kv[1]["p_title"]) if o["p_title"] >= 0.005][:6]

    rows = [{
        "position": r.position,
        "team": r.team,
        # Team pages cover seasons with model predictions; older tables link to the team's main page.
        "url": team_url(r.team, season if season >= START_SEASON else None),
        "played": r.played, "won": r.won, "drawn": r.drawn, "lost": r.lost,
        "gf": r.gf, "ga": r.ga, "gd": signed_number(r.gd), "points": r.points,
        "xgf": f"{r.xgf:.1f}" if r.xg_games else "\u2013",
        "xga": f"{r.xga:.1f}" if r.xg_games else "\u2013",
        "form": r.form,
        "relegation": r.position >= relegation_from,
        "first_relegation": r.position == relegation_from,
        "odds": odds.get(r.team),
    } for r in table.itertuples()]

    return templates.TemplateResponse(request, "table.html", {
        "active": "table",
        "rows": rows,
        "season": season_label(season),
        "is_current": season == seasons[-1],
        "has_xg": bool(table["xg_games"].sum()),
        "has_odds": bool(odds),
        "favorites": favorites,
        "simulations": "{:,}".format(forecast["simulations"]) if odds else None,
        "seasons": season_options(seasons, season, lambda s: f"{BASE}/table/{s}/"),
    })


@app.get("/team/{slug}/", response_class=HTMLResponse)
def team_latest(request: Request, slug: str):
    return team_page(request, slug, None)


@app.get("/team/{slug}/all/", response_class=HTMLResponse)
def team_all(request: Request, slug: str):
    return team_page(request, slug, "all")


@app.get("/team/{slug}/{season}/", response_class=HTMLResponse)
def team_season(request: Request, slug: str, season: int):
    return team_page(request, slug, season)


def team_page(request: Request, slug: str, season: int | str | None):
    """One season of a team's matches, or every season (season="all")."""
    d = data()
    finished = d["finished"]
    names = {slugify(n): n for n in pd.concat([finished["home"], finished["away"]]).unique()}
    if slug not in names:
        raise HTTPException(status_code=404)
    name = names[slug]

    played = finished[(finished["home"] == name) | (finished["away"] == name)]
    # Seasons with model predictions; teams only seen before then still get their seasons listed.
    seasons = sorted(s for s in played["season"].unique() if s >= START_SEASON) \
        or sorted(played["season"].unique())
    show_all = season == "all"
    if season is None:
        season = seasons[-1]
    elif not show_all and season not in seasons:
        raise HTTPException(status_code=404)
    latest = finished["season"].max()
    is_current = show_all or season == latest

    shown = played[played["season"].isin(seasons if show_all else [season])]
    matches = (shown.merge(d["predictions"], on="id", how="left")
                    .merge(d["closing"], on="id", how="left")
                    .merge(d["totals"], on="id", how="left")
                    .sort_values("date", ascending=False))

    # Group the matches by season, newest first (a single group when showing one season).
    groups = []
    for group_season, group in matches.groupby("season", sort=False):
        cards = []
        for m in group.itertuples():
            card = match_card(m)
            at_home = m.home == name
            card["venue"] = "Home" if at_home else "Away"
            card["outcome"] = "D" if m.result == "draw" else ("W" if (m.result == "home") == at_home else "L")
            cards.append(card)
        groups.append({"label": season_label(group_season), "matches": cards})

    if show_all:
        outcomes = [c["outcome"] for g in groups for c in g["matches"]]
        record = {"played": len(outcomes), "won": outcomes.count("W"),
                  "drawn": outcomes.count("D"), "lost": outcomes.count("L")}
        position = None
    else:
        standing = league_table(finished, season).set_index("team").loc[name]
        record = {"played": int(standing["played"]), "won": int(standing["won"]),
                  "drawn": int(standing["drawn"]), "lost": int(standing["lost"]),
                  "points": int(standing["points"]), "gd": signed_number(standing["gd"])}
        position = ordinal(int(standing["position"]))

    ratings = None
    if is_current and name in set(d["games"].loc[d["games"]["season"] == latest, ["home", "away"]].stack()):
        model = cached_ratings()
        if name in model["ratings"].index:
            r = model["ratings"].loc[name]
            ratings = rating_text(r["attack"], r["defense"])

    chance_chart = None
    if not show_all:
        from charts import chance_bars
        bars = []
        for m in matches.sort_values("date").itertuples():
            if pd.isna(m.model_home):
                continue
            at_home = m.home == name
            chance = m.model_home if at_home else m.model_away
            outcome = "D" if m.result == "draw" else ("W" if (m.result == "home") == at_home else "L")
            opponent = m.away if at_home else m.home
            own, other = (m.home_score, m.away_score) if at_home else (m.away_score, m.home_score)
            word = {"W": "won", "D": "drew", "L": "lost"}[outcome]
            bars.append({"label": "", "chance": chance, "outcome": outcome,
                         "tip": f"{day_label(m.date, with_year=True)}, {'home to' if at_home else 'away at'} {opponent}: "
                                f"model {chance * 100:.0f}% to win, {word} {int(own)}\u2013{int(other)}"})
        chance_chart = chance_bars(bars) if bars else None

    options = season_options(seasons, season, lambda s: team_url(name, s))
    if len(seasons) > 1:
        options.insert(0, {"label": "All seasons", "url": team_url(name) + "all/", "selected": show_all})

    return templates.TemplateResponse(request, "team.html", {
        "active": None,
        "team": name,
        "show_all": show_all,
        "season": None if show_all else season_label(season),
        "first_season": season_label(seasons[0]),
        "table_url": f"{BASE}/table/{latest if show_all else season}/",
        "is_current": is_current,
        "position": position,
        "record": record,
        "ratings": ratings,
        "summary": forecast_summary(matches),
        "groups": groups,
        "seasons": options,
        "chance_chart": chance_chart,
    })


HEATMAP_GOALS = 6  # the heat map shows 0-5 goals for each side


def heatmap(grid, actual=None) -> dict:
    """Rows of cells for the score heat map, shaded by outcome and scaled to the likeliest score."""
    shown = grid[:HEATMAP_GOALS, :HEATMAP_GOALS]
    top = shown.max()
    rows = []
    for i in range(HEATMAP_GOALS):
        cells = []
        for j in range(HEATMAP_GOALS):
            p = grid[i, j]
            cells.append({
                "pct": pct(p) if p >= 0.0005 else "<0.1",
                "outcome": "home" if i > j else "draw" if i == j else "away",
                "strength": round(0.08 + 0.92 * p / top, 3),   # 0-1, drives the colour's intensity
                "strong": p / top > 0.55,                     # dark enough to need light text
                "actual": actual == (i, j),
            })
        rows.append({"goals": i, "cells": cells})
    return {"rows": rows, "columns": list(range(HEATMAP_GOALS)),
            "beyond": pct(1 - shown.sum()), "actual_off_grid": actual is not None and max(actual) >= HEATMAP_GOALS}


def team_form(finished: pd.DataFrame, team: str, before: str, n: int = 5) -> list[dict]:
    """A team's last n results before a date, oldest first."""
    played = finished[((finished["home"] == team) | (finished["away"] == team)) & (finished["date"] < before)]
    rows = []
    for m in played.sort_values("date").tail(n).itertuples():
        at_home = m.home == team
        rows.append({
            "outcome": "D" if m.result == "draw" else ("W" if (m.result == "home") == at_home else "L"),
            "opponent": m.away if at_home else m.home,
            "venue": "H" if at_home else "A",
            "score": f"{m.home_score}\u2013{m.away_score}",
            "url": match_url(m.date, m.home, m.away),
        })
    return rows


def head_to_head(finished: pd.DataFrame, a: str, b: str, before: str, n: int = 5) -> list[dict]:
    """The last n meetings of two teams before a date, most recent first."""
    met = finished[(((finished["home"] == a) & (finished["away"] == b)) |
                    ((finished["home"] == b) & (finished["away"] == a))) & (finished["date"] < before)]
    return [{"date": day_label(m.date, with_year=True), "home": m.home, "away": m.away,
             "score": f"{m.home_score}\u2013{m.away_score}", "result": m.result,
             "url": match_url(m.date, m.home, m.away)}
            for m in met.sort_values("date", ascending=False).head(n).itertuples()]


@app.get("/match/{match_date}/{slug}/", response_class=HTMLResponse)
def match_page(request: Request, match_date: str, slug: str):
    d = data()
    matches_slug = lambda df: df[(df["date"] == match_date) &
                                 (df["home"].map(slugify) + "-v-" + df["away"].map(slugify) == slug)]

    found = matches_slug(d["finished"])
    finished = not found.empty
    if finished:
        m = next(found.merge(d["predictions"], on="id", how="left")
                      .merge(d["closing"], on="id", how="left")
                      .merge(d["totals"], on="id", how="left").itertuples())
        card = match_card(m)
        score = (int(m.home_score), int(m.away_score))
    else:
        with connect() as conn:
            upcoming = matches_slug(load_upcoming(conn, date.today().isoformat()))
            kickoff = None
            if not upcoming.empty:
                row = conn.execute("SELECT kickoff FROM games WHERE id = ?", (int(upcoming.iloc[0]["id"]),)).fetchone()
                kickoff = row[0] if row else None
        if upcoming.empty:
            raise HTTPException(status_code=404)
        m = next(upcoming.itertuples())
        card = {
            "home": m.home, "away": m.away, "result": None, "score": None, "source": "Live prediction",
            "model": percentages(m.model_home, m.model_draw, m.model_away),
            "market": percentages(m.mkt_home, m.mkt_draw, m.mkt_away) if pd.notna(m.mkt_home) else None,
            "model_actual": None, "market_actual": None, "kickoff": kickoff,
            **goals_info(m.exp_home, m.exp_away, m.mkt_over),
        }
        score = None

    has_goals = card.get("model") is not None and pd.notna(getattr(m, "exp_home", np.nan))
    goals = None
    if has_goals:
        grid = scoreline_grid(m.exp_home, m.exp_away)
        markets = goal_markets(grid)
        goals = {
            "exp_home": f"{m.exp_home:.2f}", "exp_away": f"{m.exp_away:.2f}",
            "heatmap": heatmap(grid, score),
            "lines": [{"line": line, "over": pct(markets[f"over_{line}"]), "under": pct(markets[f"under_{line}"])}
                      for line in (1.5, 2.5, 3.5)],
            "btts": pct(markets["btts"]),
            "market_over": card.get("market_over"),
        }

    with connect() as conn:
        moved = betting.movement_chart(conn, int(m.id), m.home, m.away)
    news = None
    if not finished:
        from epl.team_news import latest, team_news
        snap, snap_date = latest()
        if snap_date:
            news = {"date": day_label(snap_date), "sides": [{"team": t, "players": team_news(t, snap)} for t in (m.away, m.home)]}
            if has_goals:
                from epl import availability
                out = {side: availability.regulars_out(snap, team) for side, team in (("home", m.home), ("away", m.away))}
                if out["home"] or out["away"]:
                    adjusted = availability.chances(*availability.adjust(m.exp_home, m.exp_away, len(out["home"]), len(out["away"])))
                    news["experiment"] = {"model": percentages(adjusted["home"], adjusted["draw"], adjusted["away"]),
                                          "out": {side: len(names) for side, names in out.items()}}
    return templates.TemplateResponse(request, "match.html", {
        "active": None,
        "moved": moved,
        "news": news,
        "m": card,
        "finished": finished,
        "date": day_label(match_date),
        "goals": goals,
        "total_goals": sum(score) if score else None,
        "form_home": team_form(d["finished"], m.home, match_date),
        "form_away": team_form(d["finished"], m.away, match_date),
        "h2h": head_to_head(d["finished"], m.home, m.away, match_date),
    })


def chance(p: float) -> str:
    """How a forecast chance is shown: '–' if it never happened in any simulation, '<0.1%', '4.2%', '37%', '>99.9%'."""
    if p == 0:
        return "\u2013"
    if p < 0.001:
        return "<0.1%"
    if p > 0.999 and p < 1:
        return ">99.9%"
    return f"{pct(p)}%"


@app.get("/forecast/", response_class=HTMLResponse)
def forecast_page(request: Request):
    forecast = cached_forecast()
    if forecast is None:
        return templates.TemplateResponse(request, "forecast.html", {"active": "forecast", "rows": []})

    probs = forecast["position_probs"]
    n = len(forecast["teams"])
    current = forecast["table"].set_index("team")
    order = np.argsort(-forecast["expected_points"], kind="stable")
    relegation_from = n - 2

    rows = []
    for i in order:
        team = forecast["teams"][i]
        cells = []
        for pos in range(n):
            p = probs[i, pos]
            shown = round(p * 100)
            cells.append({"text": str(shown) if shown >= 1 else ("<1" if p > 0 else ""),
                          # square root, so moderate chances (5-20%) are visible, not just the big ones
                          "strength": round(0.06 + 0.94 * p ** 0.5, 3) if p > 0 else 0,
                          "strong": p >= 0.3,
                          "edge": pos + 1 in (4, relegation_from - 1)})
        rows.append({
            "team": team,
            "url": team_url(team),
            "position": int(current.loc[team, "position"]),
            "points": int(current.loc[team, "points"]),
            "played": int(current.loc[team, "played"]),
            "expected_points": f"{forecast['expected_points'][i]:.1f}",
            "title": chance(probs[i, 0]),
            "top_four": chance(probs[i, :4].sum()),
            "relegation": chance(probs[i, relegation_from - 1:].sum()),
            "cells": cells,
        })

    return templates.TemplateResponse(request, "forecast.html", {
        "active": "forecast",
        "rows": rows,
        "season": season_label(forecast["season"]),
        "remaining": forecast["remaining"],
        "simulations": "{:,}".format(forecast["simulations"]),
        "positions": list(range(1, n + 1)),
        "relegation_from": relegation_from,
    })


RECORD_URL = "https://github.com/emrozin/Sports-Probabilities/blob/main/records/live_predictions.csv"
RECORD_HISTORY_URL = "https://github.com/emrozin/Sports-Probabilities/commits/main/records/live_predictions.csv"


def live_scores(df: pd.DataFrame) -> dict:
    """Model's (and, where closing odds exist, the market's) record on finished live predictions."""
    model_p = np.array([getattr(r, f"model_{r.result}") for r in df.itertuples()])
    favourite = df[["model_home", "model_draw", "model_away"]].to_numpy().argmax(axis=1)
    actual = df["result"].map({"home": 0, "draw": 1, "away": 2}).to_numpy()
    with_market = df.dropna(subset=["mkt_home"])
    market_p = np.array([getattr(r, f"mkt_{r.result}") for r in with_market.itertuples()])
    model_on_market = np.array([getattr(r, f"model_{r.result}") for r in with_market.itertuples()])
    return {
        "games": len(df),
        "model_typical": typical_probability(-np.log(model_p).mean()),
        "favourite_won": int((favourite == actual).sum()),
        "compared": len(with_market),
        "model_typical_compared": typical_probability(-np.log(model_on_market).mean()) if len(with_market) else None,
        "market_typical": typical_probability(-np.log(market_p).mean()) if len(with_market) else None,
    }


def news_experiment(df: pd.DataFrame) -> dict | None:
    """The team-news experiment (epl/availability.py) against the official forecast, on the same finished matches."""
    from epl import availability, records
    record = records.read_record(availability.RECORD_PATH)
    if record.empty:
        return None
    news = record.rename(columns={"home_win": "news_home", "draw": "news_draw", "away_win": "news_away"})
    both = df.merge(news[["date", "home", "away", "news_home", "news_draw", "news_away"]], on=["date", "home", "away"])
    if both.empty:
        return None
    pick = lambda prefix: np.array([getattr(r, f"{prefix}_{r.result}") for r in both.itertuples()], dtype=float)
    official, experiment = -np.log(pick("model")).mean(), -np.log(pick("news")).mean()
    return {"matches": len(both), "official": typical_probability(official), "experiment": typical_probability(experiment),
            "better": experiment < official}


@app.get("/track-record/", response_class=HTMLResponse)
def track_record(request: Request):
    d = data()
    live = d["predictions"][d["predictions"]["source"] == "Saved before kickoff"]
    df = (d["finished"].merge(live, on="id")
                       .merge(d["closing"], on="id", how="left")
                       .merge(d["totals"], on="id", how="left")
                       .sort_values(["date", "home"]))
    from charts import calibration_chart
    past = d["finished"].merge(d["backtest"], on="id")
    past = past[past["season"] >= HELD_OUT_FROM]
    three_way = lambda f: (f[["model_home", "model_draw", "model_away"]].to_numpy(float).ravel(),
                           np.column_stack([f["result"] == o for o in ("home", "draw", "away")]).astype(float).ravel())
    calib = calibration_chart(three_way(df), three_way(past) if not past.empty else None, two_way=False,
                              past_from=f"{season_label(HELD_OUT_FROM)}")
    if df.empty:
        return templates.TemplateResponse(request, "track_record.html", {"active": "track", "weeks": [],
                                                                         "record_url": RECORD_URL, "calibration": calib})
    df["week"] = week_of(df["date"])

    weeks = []
    for week, group in sorted(df.groupby("week"), key=lambda kv: kv[0], reverse=True):
        first, last = group["date"].min(), group["date"].max()
        weeks.append({
            "label": day_label(first) if first == last else f"{day_label(first)} to {day_label(last)}",
            "scores": live_scores(group),
            "matches": [match_card(m) for m in group.itertuples()],
        })

    from charts import record_chart
    chart_weeks = []
    for week, group in sorted(df.groupby("week"), key=lambda kv: kv[0]):
        g = group.dropna(subset=["mkt_home"])
        chart_weeks.append({"label": f"{pd.Timestamp(g['date'].min() if not g.empty else group['date'].min()):%-d %b}",
                            "model": [getattr(r, f"model_{r.result}") for r in g.itertuples()],
                            "benchmark": [getattr(r, f"mkt_{r.result}") for r in g.itertuples()]})
    return templates.TemplateResponse(request, "track_record.html", {
        "active": "track",
        "news_experiment": news_experiment(df),
        "calibration": calib,
        "record_chart": record_chart(chart_weeks, "the betting market"),
        "overall": live_scores(df),
        "weeks": weeks,
        "first_date": day_label(df["date"].min(), with_year=True),
        "record_url": RECORD_URL,
        "history_url": RECORD_HISTORY_URL,
        "long_run": "37.7",   # the backtest's typical probability on the held-out seasons
    })


@app.get("/backtest/", response_class=HTMLResponse)
def backtest_page(request: Request):
    d = data()
    df = d["finished"].merge(d["backtest"], on="id").merge(d["closing"], on="id")
    if df.empty:
        return templates.TemplateResponse(request, "backtest.html", {"active": "backtest", "seasons": []})
    add_scores(df, "model")
    add_scores(df, "mkt")

    by_season = (df.groupby("season")
                   .agg(games=("id", "size"), model=("model_logloss", "mean"), market=("mkt_logloss", "mean"))
                   .reset_index())
    by_season["gap"] = by_season["model"] - by_season["market"]
    widest = by_season["gap"].abs().max() or 1
    seasons = [{
        "label": season_label(r.season),
        "games": r.games,
        "model": f"{r.model:.3f}",
        "market": f"{r.market:.3f}",
        "gap": f"{abs(r.gap):.3f}",
        "market_better": r.gap > 0,
        "width": round(abs(r.gap) / widest * 100, 1),
        "held_out": r.season >= HELD_OUT_FROM,
    } for r in by_season.itertuples()]

    held = df[df["season"] >= HELD_OUT_FROM]
    headline = {
        "games": len(held),
        "from": season_label(HELD_OUT_FROM),
        "model": f"{held['model_logloss'].mean():.4f}",
        "market": f"{held['mkt_logloss'].mean():.4f}",
        "model_typical": typical_probability(held["model_logloss"].mean()),
        "market_typical": typical_probability(held["mkt_logloss"].mean()),
    }

    return templates.TemplateResponse(request, "backtest.html", {
        "blend": blend.load(ROOT / "epl" / "blend.json"),
        "active": "backtest",
        "seasons": seasons,
        "headline": headline,
        "goals": goals_backtest(d),
        "development": [{"label": label, "value": f"{value:.4f}"} for label, value in DEVELOPMENT],
        "tuned_through": season_label(HELD_OUT_FROM - 1),
    })


def goals_backtest(d: dict) -> dict | None:
    """Over/under 2.5 and exact scores on the held-out seasons: model vs the closing market."""
    df = d["finished"].merge(d["backtest_goals"], on="id")
    df = df[df["season"] >= HELD_OUT_FROM].merge(d["totals"], on="id", how="left")
    if df.empty:
        return None
    over_p, exact_p, likeliest_hit = [], [], []
    for r in df.itertuples():
        grid = scoreline_grid(r.exp_home, r.exp_away)
        markets = goal_markets(grid, top=1)
        over_p.append(markets["over_2.5"])
        last = grid.shape[0] - 1
        exact_p.append(grid[min(r.home_score, last), min(r.away_score, last)])
        i, j, _ = markets["top_scores"][0]
        likeliest_hit.append(i == r.home_score and j == r.away_score)
    df["model_over"] = over_p
    went_over = (df["home_score"] + df["away_score"]) > 2.5

    def typical(p_over, mask):
        p_actual = np.where(went_over[mask], p_over[mask], 1 - p_over[mask])
        return typical_probability(-np.log(p_actual).mean())

    compared = df["mkt_over"].notna()
    return {
        "games": len(df),
        "compared": int(compared.sum()),
        "model_typical": typical(df["model_over"], compared) if compared.any() else None,
        "market_typical": typical(df["mkt_over"], compared) if compared.any() else None,
        "over_rate": round(went_over.mean() * 100),
        "exact_typical": typical_probability(-np.log(np.array(exact_p)).mean()),
        "likeliest_hit": round(np.mean(likeliest_hit) * 100),
        "from": season_label(HELD_OUT_FROM),
    }


@app.get("/ratings/", response_class=HTMLResponse)
def ratings(request: Request):
    games = data()["games"]
    model = cached_ratings()

    # Only show teams in the current season.
    current = games[games["season"] == games["season"].max()]
    teams = sorted(set(current["home"]) | set(current["away"]))
    r = model["ratings"].loc[[t for t in teams if t in model["ratings"].index]].copy()
    r["strength"] = np.log(r["attack"]) + np.log(r["defense"])
    r = r.sort_values("strength", ascending=False)

    rows = [{"team": team, **rating_text(row.attack, row.defense)} for team, row in r.iterrows()]
    return templates.TemplateResponse(request, "ratings.html", {
        "active": "ratings",
        "rows": rows,
        "as_of": day_label(date.today().isoformat()),
        "home_advantage": round((model["home_adv"] - 1) * 100),
        "matches_used": model["matches_used"],
    })


# The NFL pages live in nfl/site.py, under /nfl/.
from nfl.site import router as nfl_router  # noqa: E402

app.include_router(nfl_router)
from cfb.site import router as cfb_router  # noqa: E402
app.include_router(cfb_router)
from cbb.site import router as cbb_router  # noqa: E402
app.include_router(cbb_router)
from nba.site import router as nba_router  # noqa: E402
app.include_router(nba_router)
from ucl.site import router as ucl_router  # noqa: E402
app.include_router(ucl_router)
from overview import router as overview_router  # noqa: E402


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """The home page is Today: every sport's games today (overview.py)."""
    import overview
    return overview.today_page(request)
app.include_router(overview_router)
from scoreboard import router as scoreboard_router  # noqa: E402
app.include_router(scoreboard_router)
from matchup import router as matchup_router  # noqa: E402
app.include_router(matchup_router)
from whatif import router as whatif_router  # noqa: E402
app.include_router(whatif_router)
from parlay import router as parlay_router  # noqa: E402
app.include_router(parlay_router)
from pickem import router as pickem_router  # noqa: E402
app.include_router(pickem_router)


# ---------------------------------------------------------------- warm up after starting
# Each sport's first page builds its forecasts (up to several seconds). Do that in the background as
# soon as the server starts, so switching sports is quick from the first click. Skipped under tests.
WARM_PAGES = ["/", "/nfl/", "/nba/", "/premier-league/", "/la-liga/", "/bundesliga/", "/serie-a/", "/ligue-1/",
              "/champions-league/", "/europa-league/", "/conference-league/", "/cfb/", "/cbb/", "/betting/",
              "/scoreboard/", "/parlay/", "/pickem/", "/whatif/?sport=nfl", "/whatif/?sport=premier-league"]


@app.on_event("startup")
def warm_pages() -> None:
    import sys
    import threading
    if "pytest" in sys.modules or os.environ.get("SKIP_WARM"):
        return

    def run():
        from fastapi.testclient import TestClient
        client = TestClient(app)
        for path in WARM_PAGES:
            try:
                client.get(path)
            except Exception:             # a sport without data on this computer: skip it
                pass
    threading.Thread(target=run, name="warm-pages", daemon=True).start()

