"""College basketball missing players: who counts as a regular, who's missing, and what it costs."""

import pandas as pd

from cbb import players
from cbb.players_test import absences


def box():
    """Team 1: 'star' (30 min, 20 pts) and 'role' (25 min, 10 pts) play games 1-4; the star sits out game 5."""
    rows = []
    for g in range(1, 6):
        for athlete, minutes, points in (("star", 30, 20), ("role", 25, 10), ("bench", 5, 2)):
            out = athlete == "star" and g == 5
            rows.append({"game_id": g, "game_date": f"2026-11-0{g}", "team_id": 1, "athlete_id": athlete,
                         "athlete_display_name": athlete.title(), "minutes": 0 if out else minutes,
                         "points": 0 if out else points, "did_not_play": out, "home_away": "home"})
    return pd.DataFrame(rows)


def test_regulars_who_missed_the_latest_game():
    importance, who = players.missing_now(box())[1]
    assert who == ["Star"] and abs(importance - 80 / 140) < 1e-9      # his 80 of the team's 140 points so far
    healthy = box()[box()["game_id"] < 5]
    assert players.missing_now(healthy)[1][0] == 0                     # everyone played the latest game


def test_the_backtest_features_only_use_earlier_games():
    a = absences(box()).set_index("game_id")
    assert a.loc[5, "missed_last"] == 0 and a.loc[5, "actually_out"] > 0  # game 5: the star played game 4
    assert 4 in a.index and 3 not in a.index or a.loc[4, "actually_out"] == 0


def test_the_adjustment_moves_the_margin_toward_the_healthier_side():
    p = {"home_points": 75.0, "away_points": 70.0, "home_win": 0.67}
    worse = players.adjust(p, home_missing=0.25, away_missing=0.0, margin_sd=11.0)
    assert worse["margin"] == 5 - players.MISSING_POINTS * 0.25 and worse["home_win"] < 0.67
    assert players.adjust(p, 0.0, 0.0, 11.0)["margin"] == 5.0


def test_the_game_page_row():
    row = players.why_row("Duke", "UNC", {"Duke": (0.2, ["Star"]), "UNC": (0.0, [])})
    assert row["label"] == "Missing players" and row["value"] < 0 and "Star (Duke)" in row["note"]
    assert players.why_row("Duke", "UNC", {}) is None
