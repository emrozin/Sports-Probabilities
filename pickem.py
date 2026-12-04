"""Beat the model (/pickem/): pick winners before games start, and see whether you out-pick the model.

Picks are kept in your browser (localStorage): there are no accounts. The page lists the games in the
next few days (the same slate as the parlay calculator) and carries, for every game finished in the
last RESULTS_DAYS days, what happened and what the model picked (its likeliest outcome), so the
page's script can score your picks against the model's on the same games.
"""

import json
from datetime import timedelta

import pandas as pd
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

import betting
from web import day_label, templates

router = APIRouter()
RESULTS_DAYS = 21
CODE = {"home": "h", "away": "a", "draw": "d"}


def finished_recently() -> dict:
    """{game id: [what happened, the model's pick]} as one-letter codes, for the last RESULTS_DAYS days."""
    from overview import DB_PATH, cached, connect, now_eastern

    def make():
        if not DB_PATH.exists():
            return {}
        since = (now_eastern().date() - timedelta(days=RESULTS_DAYS)).isoformat()
        out = {}
        with connect() as conn:
            if conn.execute("SELECT name FROM sqlite_master WHERE name = 'games'").fetchone() is None:
                return {}
            for league, info in betting.sports().items():
                rows = betting.games(conn, league)
                rows = rows[(rows["status"] == "final") & (rows["date"] >= since)]
                if rows.empty:
                    continue
                chances = betting.model_chances(conn, info["live"])
                fav = chances[chances["game_id"].isin(rows["game_id"])].sort_values("p", ascending=False).drop_duplicates("game_id")
                fav = dict(zip(fav["game_id"], fav["outcome"]))
                for _, r in rows.iterrows():
                    w = betting.winner(r)
                    if w and r["game_id"] in fav:
                        out[int(r["game_id"])] = [CODE[w], CODE[fav[r["game_id"]]]]
        return out
    return cached(f"pickem results {now_eastern().strftime('%Y-%m-%d %H')}", make)


def choice(row, name: str) -> dict:
    """One side of a game: the model's chance, the market's (margin removed) and the price offered."""
    from parlay import american
    market, price = row.get("market"), row.get("price")
    return {"code": CODE[row["outcome"]], "name": name, "model": f"{row['p'] * 100:.0f}%",
            "market": None if pd.isna(market) else f"{float(market) * 100:.0f}%",
            "odds": None if pd.isna(price) else american(float(price))}


@router.get("/pickem/", response_class=HTMLResponse)
def pickem_page(request: Request):
    from parlay import slate
    try:
        games, results = slate(), finished_recently()
    except Exception:
        games, results = pd.DataFrame(), {}
    days = []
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
                items.append({"id": int(gid), "matchup": f"{first['away']} at {first['home']}", "sport": sport, "date": d,
                              "choices": [choice(g[g["outcome"] == o].iloc[0], "Draw" if o == "draw" else first[o]) for o in order]})
            days.append({"label": f"{day_label(d)} · {sport}", "games": items})
    return templates.TemplateResponse(request, "pickem.html", {
        "active": "pickem", "sport": "today", "days": days, "results_json": json.dumps(results, separators=(",", ":")),
        "results_days": RESULTS_DAYS})
