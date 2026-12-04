"""The matchup calculator: turning a model's home/away prediction into team A v team B."""

import numpy as np

import matchup
from epl.model import scoreline_grid


def test_two_way_sides_follow_the_venue():
    p = {"home_win": 0.7, "home_points": 27.0, "away_points": 20.0}
    at_a = matchup.two_way_from(p, flip=False)
    assert at_a["a"] == 0.7 and at_a["margin"] == 7.0 and at_a["total"] == 47.0
    at_b = matchup.two_way_from(p, flip=True)            # B was the home side
    assert abs(at_b["a"] - 0.3) < 1e-12 and at_b["a_points"] == 20.0 and at_b["margin"] == -7.0


def test_soccer_chances_and_scores_from_the_grid():
    r = matchup.soccer(1.8, 0.9, scoreline_grid(1.8, 0.9))
    assert abs(r["a"] + r["draw"] + r["b"] - 1) < 1e-9 and r["a"] > r["b"]
    assert r["scores"][0]["p"] >= r["scores"][1]["p"] and 0 < r["over"] < 1 and 0 < r["both_score"] < 1
    given = matchup.soccer(1.8, 0.9, scoreline_grid(1.8, 0.9), {"a": 0.5, "draw": 0.3, "b": 0.2})
    assert given["a"] == 0.5 and given["a_goals"] == 1.8        # blended league chances replace the grid's


def test_percent_labels_at_the_ends():
    assert matchup.pct(0.001) == "<1" and matchup.pct(0.999) == ">99" and matchup.pct(0.456) == "46"


def test_the_page_loads_without_data_and_rejects_unknown_sports():
    from fastapi.testclient import TestClient
    import app
    client = TestClient(app.app)
    assert client.get("/matchup/").status_code == 200
    assert client.get("/matchup/?sport=nfl&venue=neutral").status_code == 200
    assert client.get("/matchup/?sport=curling").status_code == 404
    assert client.get("/matchup/?venue=moon").status_code == 404
