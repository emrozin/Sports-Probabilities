"""The scoreboard: every model's live record reduced to the same numbers."""

import numpy as np
import pandas as pd

import scoreboard


def test_two_way_counts_the_winner_and_skips_ties():
    df = pd.DataFrame({"date": ["2026-11-01"] * 3, "home_score": [20, 10, 14], "away_score": [10, 20, 14],
                       "model_home": [0.7, 0.7, 0.5], "market_home": [0.6, np.nan, 0.5]})
    out = scoreboard.two_way(df, "model_home", "market_home")
    assert out["model"].round(2).tolist() == [0.7, 0.3] and out["market"].iloc[0] == 0.6 and np.isnan(out["market"].iloc[1])


def test_three_way_uses_the_result_that_happened():
    df = pd.DataFrame({"date": ["2026-11-01"] * 2, "result": ["draw", "away"], "model_home": [0.5, 0.5],
                       "model_draw": [0.3, 0.3], "model_away": [0.2, 0.2], "mkt_home": [0.4, 0.4],
                       "mkt_draw": [0.3, 0.3], "mkt_away": [0.3, 0.3]})
    out = scoreboard.three_way(df)
    assert out["model"].tolist() == [0.3, 0.2] and out["market"].tolist() == [0.3, 0.3]


def test_rows_compare_model_and_market_on_the_same_games():
    df = pd.DataFrame({"date": ["2026-11-01"] * 40, "model": [0.6] * 40, "market": [0.5] * 30 + [np.nan] * 10})
    r = scoreboard.row("NFL", "/nfl/track-record/", df)
    assert r["games"] == 40 and r["priced"] == 30 and r["model"] == "60.0" and r["market"] == "50.0" and r["gap"] == 10.0
    assert r["favorite"] == "100"
    assert scoreboard.row("La Liga", "/la-liga/track-record/", df)["favorite"] is None   # no simple favorite in soccer
    assert scoreboard.row("NBA", "/nba/track-record/", pd.DataFrame(columns=["date", "model", "market"]))["games"] == 0


def test_the_page_loads_without_any_data():
    from fastapi.testclient import TestClient
    import app
    page = TestClient(app.app).get("/scoreboard/")
    assert page.status_code == 200 and "Scoreboard" in page.text
