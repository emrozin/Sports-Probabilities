"""The parlay calculator (/parlay/): pick a side in several upcoming games, see the chance they all win.

A parlay pays only if every leg wins, so its chance is the product of the legs' chances (the games
are independent; one pick per game). The page shows that chance from the model and from the betting
market (its odds with the bookmaker's margin removed), the fair odds, and what a sportsbook would
typically pay: the product of each leg's offered price, margin included. The margin compounds with
every leg, which is why parlays are a worse bet than the single games they're made of.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

import betting
from web import BASE, day_label, templates

router = APIRouter()
DAYS_AHEAD = 3


def slate() -> pd.DataFrame:
    """Every game in the next few days with the model's chances for each outcome, and the prices offered."""
    from overview import DB_PATH, cached, connect, now_eastern
    from nfl.predict_upcoming import has_started

    def make():
        if not DB_PATH.exists():
            return pd.DataFrame()
        now = now_eastern()
        first, last = now.date().isoformat(), (now.date() + timedelta(days=DAYS_AHEAD)).isoformat()
        out = []
        with connect() as conn:
            if conn.execute("SELECT name FROM sqlite_master WHERE name = 'games'").fetchone() is None:
                return pd.DataFrame()
            for league, info in betting.sports().items():
                rows = betting.games(conn, league)
                rows = rows[(rows["status"] == "scheduled") & (rows["date"] >= first) & (rows["date"] <= last)]
                rows = rows[[not has_started(r.date, r.kickoff if isinstance(r.kickoff, str) else None, now)
                             for r in rows.itertuples()]]
                if rows.empty:
                    continue
                chances = betting.model_chances(conn, info["live"])
                chances = chances[chances["game_id"].isin(rows["game_id"])]
                offered = betting.prices(conn, league)
                offered = offered[offered["game_id"].isin(rows["game_id"])][["game_id", "outcome", "price"]]
                if not offered.empty:
                    implied = 1 / offered["price"]
                    offered = offered.assign(market=implied / implied.groupby(offered["game_id"]).transform("sum"))
                merged = rows.merge(chances, on="game_id").merge(offered, on=["game_id", "outcome"], how="left")
                out.append(merged.assign(league=league, sport=info["name"]))
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return cached(f"parlay slate {now_eastern().strftime('%Y-%m-%d %H')}", make)


def american(decimal_price: float) -> str:
    return betting.decimal_to_american(decimal_price) if decimal_price > 1 else "–"


def combine(legs: pd.DataFrame) -> dict | None:
    """The parlay's chance and odds from its legs (one row per leg: p, market, price)."""
    if legs.empty:
        return None
    p = float(np.prod(legs["p"]))
    out = {"legs": len(legs), "model": p, "fair_decimal": 1 / p, "fair": american(1 / p)}
    if legs["price"].notna().all():
        payout = float(np.prod(legs["price"]))
        market = float(np.prod(legs["market"]))
        out.update(market=market, payout=payout, payout_american=american(payout),
                   ev=p * payout - 1,                     # model's expected return per 1 staked
                   margin=1 - payout * market)            # share of the market's fair payout the bookmaker keeps
    return out


@router.get("/parlay/", response_class=HTMLResponse)
def parlay_page(request: Request):
    picks = {}
    for key, value in request.query_params.items():
        if key.startswith("l") and key[1:].isdigit() and value in ("home", "away", "draw"):
            picks[int(key[1:])] = value
    try:
        games = slate()
    except Exception:
        games = pd.DataFrame()
    days, legs = [], []
    if not games.empty:
        rank = {name: i for i, name in enumerate(["NFL", "NBA", "Premier League", "Champions League", "La Liga", "Bundesliga",
                                                    "Serie A", "Ligue 1", "Europa League", "Conference League",
                                                    "College football", "College basketball"])}
        games = games.assign(rank=games["sport"].map(rank).fillna(99))
        for (d, _, sport), part in games.sort_values(["date", "rank", "kickoff", "home"], na_position="last").groupby(["date", "rank", "sport"], sort=False):
            items = []
            for gid, g in part.groupby("game_id", sort=False):
                first = g.iloc[0]
                order = [o for o in ("away", "draw", "home") if o in set(g["outcome"])]
                choices = []
                for o in order:
                    row = g[g["outcome"] == o].iloc[0]
                    name = "Draw" if o == "draw" else first[o]
                    market, price = row.get("market"), row.get("price")
                    choices.append({"value": o, "name": name, "p": f"{row['p'] * 100:.0f}%", "raw": float(row["p"]),
                                    "market": "" if pd.isna(market) else f"{float(market):.6f}",
                                    "price": "" if pd.isna(price) else f"{float(price):.6f}",
                                    "game": f"{first['away']} at {first['home']}", "sport": sport})
                    if picks.get(int(gid)) == o:
                        legs.append({"name": name, "game": f"{first['away']} at {first['home']}", "sport": sport,
                                     "p": float(row["p"]), "market": row.get("market"), "price": row.get("price"), "outcome": o})
                items.append({"id": int(gid), "matchup": f"{first['away']} at {first['home']}", "choices": choices,
                              "pick": picks.get(int(gid), "")})
            days.append({"label": f"{day_label(d)} · {sport}", "games": items})
    legs_df = pd.DataFrame(legs, columns=["name", "game", "sport", "p", "market", "price", "outcome"])
    result = combine(legs_df)
    return templates.TemplateResponse(request, "parlay.html", {
        "active": "parlay", "sport": "today", "days": days, "legs": legs, "result": result,
        "days_ahead": DAYS_AHEAD, "american": american})
