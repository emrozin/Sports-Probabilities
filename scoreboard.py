"""The scoreboard: every model's live track record on one page (/scoreboard/).

Each sport's track record page scores its own forecasts; this puts them side by side. Only forecasts
saved before the game count (the same ones the track record pages use), and each sport is reduced
to the same few numbers: games, the chance the model typically gave what happened (its log loss as a
probability, higher is better), how often its favorite won, and the betting market's typical chance
on the games where its odds were saved. A model and the market are compared only on the games both
priced, so neither gets an easier set.
"""

import numpy as np
import pandas as pd
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from web import BASE, day_label, templates, typical_probability

router = APIRouter()


def two_way(df: pd.DataFrame, model: str, market: str | None) -> pd.DataFrame:
    """One row per decided game: the model's and the market's chance for the team that won."""
    df = df.dropna(subset=[model])
    df = df[df["home_score"] != df["away_score"]]
    won = (df["home_score"] > df["away_score"]).to_numpy()
    out = pd.DataFrame({"date": df["date"].to_numpy(),
                        "model": np.where(won, df[model].astype(float), 1 - df[model].astype(float))})
    if market and market in df:
        m = pd.to_numeric(df[market], errors="coerce").to_numpy()
        out["market"] = np.where(won, m, 1 - m)
    else:
        out["market"] = np.nan
    return out


def three_way(df: pd.DataFrame) -> pd.DataFrame:
    """Soccer: the model's and the market's chance for the result that happened (home, draw or away)."""
    pick = lambda prefix: [r.get(f"{prefix}_{r['result']}", np.nan) if isinstance(r.get("result"), str) else np.nan
                           for _, r in df.iterrows()]
    return pd.DataFrame({"date": df["date"].to_numpy(), "model": pick("model"), "market": pick("mkt")}).dropna(subset=["model"])


def premier_league() -> pd.DataFrame:
    import app
    d = app.data()
    live = d["predictions"][d["predictions"]["source"] == "Saved before kickoff"]
    return three_way(d["finished"].merge(live, on="id").merge(d["closing"], on="id", how="left"))


def europe(cup: str) -> pd.DataFrame:
    from ucl import site
    games = site.cup_games(cup)
    if games.empty:
        return pd.DataFrame(columns=["date", "model", "market"])
    done = site.with_predictions(games[games["status"] == "final"])
    live = done[done["source"] == site.SAVED].copy()
    if live.empty:
        return pd.DataFrame(columns=["date", "model", "market"])
    live["result"] = [site.result_of(r) for _, r in live.iterrows()]
    return three_way(live)


def nfl() -> pd.DataFrame:
    from nfl import site
    d = site.data()
    live = d["predictions"][d["predictions"]["source"] == "Saved before kickoff"]
    return two_way(site.finished_games().merge(live, on="id").merge(d["closing"], on="id", how="left"), "model_home", "mkt_home")


def nba() -> pd.DataFrame:
    from nba import site
    d = site.data()
    df = d["games"]
    return two_way(df[df["status"] == "final"].merge(d["live"], on="id").merge(d["market"], on="id", how="left"),
                   "model_home", "market_home")


def cbb() -> pd.DataFrame:
    from cbb import site
    d = site.data()
    df = site.d1(d["games"])
    return two_way(df[df["status"] == "final"].merge(d["live"], on="id").merge(d["market"], on="id", how="left"),
                   "model_home", "market_home")


def cfb() -> pd.DataFrame:
    from cfb import site
    d = site.data()
    live, games = d.get("live", pd.DataFrame()), d["games"]
    if live.empty or games.empty:
        return pd.DataFrame(columns=["date", "model", "market"])
    df = site.with_predictions(games[games["status"] == "final"].merge(live[["id"]], on="id"))
    return two_way(df, "model_home", "market_home")


SPORTS = [("Premier League", "/track-record/", premier_league),
          ("La Liga", "/la-liga/track-record/", lambda: europe("ESP")),
          ("Bundesliga", "/bundesliga/track-record/", lambda: europe("GER")),
          ("Serie A", "/serie-a/track-record/", lambda: europe("ITA")),
          ("Ligue 1", "/ligue-1/track-record/", lambda: europe("FRA")),
          ("Champions League", "/champions-league/track-record/", lambda: europe("UCL")),
          ("Europa League", "/europa-league/track-record/", lambda: europe("UEL")),
          ("Conference League", "/conference-league/track-record/", lambda: europe("UECL")),
          ("NFL", "/nfl/track-record/", nfl),
          ("NBA", "/nba/track-record/", nba),
          ("College football", "/cfb/track-record/", cfb),
          ("College basketball", "/cbb/track-record/", cbb)]


def typical(p) -> float | None:
    p = np.asarray(p, float)
    return float(np.exp(np.log(np.clip(p, 1e-6, 1)).mean())) if len(p) else None


def row(name: str, url: str, df: pd.DataFrame) -> dict:
    if df.empty:
        return {"sport": name, "url": f"{BASE}{url}", "games": 0}
    priced = df.dropna(subset=["market"])
    model, market = (typical(priced["model"]), typical(priced["market"])) if len(priced) else (None, None)
    gap = None
    if len(priced) >= 30:
        gap = round((model - market) * 100, 1)
    pct = lambda x: f"{x * 100:.1f}" if x is not None else None
    soccer = url.endswith("/track-record/") and not url.startswith(("/nfl", "/nba", "/cfb", "/cbb"))
    return {"sport": name, "url": f"{BASE}{url}", "games": len(df), "since": day_label(df["date"].min(), with_year=True),
            "model": pct(typical(df["model"])),
            # a two-way favorite is the team given over 50%; soccer's three outcomes don't have one that simple
            "favorite": None if soccer else f"{(df['model'] > 0.5).mean() * 100:.0f}",
            "priced": len(priced), "model_priced": pct(model), "market": pct(market), "gap": gap}


def rows() -> list[dict]:
    out = []
    for name, url, build in SPORTS:
        try:
            out.append(row(name, url, build()))
        except Exception as err:             # one sport's data missing must not take the page down
            out.append({"sport": name, "url": f"{BASE}{url}", "games": 0, "error": str(err)})
    return out


@router.get("/scoreboard/", response_class=HTMLResponse)
def scoreboard(request: Request):
    return templates.TemplateResponse(request, "scoreboard.html", {"active": "scoreboard", "sport": "today", "rows": rows()})
