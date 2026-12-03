"""Premier League fixtures from ESPN's schedule, and how chances at the ends are shown."""

import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

from epl import import_espn_fixtures as espn
from web import chance

ROOT = Path(__file__).resolve().parent.parent
KNOWN = {"Tottenham", "Bournemouth", "Brighton", "Man United", "Hull", "Sheffield United", "Sheffield Weds", "Fulham"}


def test_espn_names_become_ours():
    assert espn.our_name("Tottenham Hotspur", KNOWN) == "Tottenham"
    assert espn.our_name("AFC Bournemouth", KNOWN) == "Bournemouth"
    assert espn.our_name("Brighton & Hove Albion", KNOWN) == "Brighton"
    assert espn.our_name("Manchester United", KNOWN) == "Man United"
    assert espn.our_name("Hull City", KNOWN) == "Hull"
    assert espn.our_name("Sheffield United", KNOWN) == "Sheffield United"     # exact names win over the rules
    assert espn.our_name("Sheffield Wednesday", KNOWN) == "Sheffield Weds"
    assert espn.our_name("Wrexham", KNOWN) is None


def test_kickoffs_move_from_us_eastern_to_uk_time():
    assert espn.uk_time("2026-12-05", "07:30") == ("2026-12-05", "12:30")
    assert espn.uk_time("2026-12-05", "20:00") == ("2026-12-06", "01:00")     # crosses midnight in the UK
    assert espn.uk_time("2026-08-22", "10:00") == ("2026-08-22", "15:00")     # summer time on both sides
    assert espn.uk_time("2026-12-05", None) == ("2026-12-05", None)


def test_fixtures_are_added_once_and_moved_when_rescheduled(tmp_path):
    conn = sqlite3.connect(tmp_path / "t.db")
    conn.executescript((ROOT / "schema.sql").read_text())
    espn.ensure_kickoff_column(conn)
    league = espn.get_league_id(conn)
    for name in ("Tottenham", "Fulham", "Brighton"):
        conn.execute("INSERT INTO teams (league_id, name) VALUES (?, ?)", (league, name))
    teams = {"1": "Tottenham Hotspur", "2": "Fulham", "3": "Brighton & Hove Albion", "4": "Wrexham"}

    def schedule(day):
        return pd.DataFrame([
            {"date": day, "kickoff": "10:00", "status": "scheduled", "home_id": "1", "away_id": "2"},
            {"date": "2026-12-06", "kickoff": "09:00", "status": "scheduled", "home_id": "3", "away_id": "4"},
            {"date": "2027-02-01", "kickoff": "10:00", "status": "scheduled", "home_id": "2", "away_id": "3"},  # too far ahead
            {"date": "2026-11-01", "kickoff": "10:00", "status": "final", "home_id": "2", "away_id": "1"},
        ])

    today = date(2026, 12, 3)
    assert espn.add_fixtures(conn, schedule("2026-12-05"), teams, today) == (1, 0, ["Wrexham"])
    assert espn.add_fixtures(conn, schedule("2026-12-05"), teams, today) == (0, 0, ["Wrexham"])   # safe to re-run
    assert conn.execute("SELECT date, kickoff, status, season FROM games").fetchall() == [("2026-12-05", "15:00", "scheduled", 2026)]
    assert espn.add_fixtures(conn, schedule("2026-12-07"), teams, today)[:2] == (0, 1)             # postponed two days
    assert conn.execute("SELECT date FROM games").fetchone() == ("2026-12-07",)


def test_chances_at_the_ends():
    assert chance(0) == "<1" and chance(100) == ">99" and chance(47) == 47 and chance("8.3") == "8.3"
    assert chance(None) is None


def test_draftkings_fills_in_until_pinnacle_arrives(tmp_path):
    from epl.model import load_market
    conn = sqlite3.connect(tmp_path / "t.db")
    conn.executescript((ROOT / "schema.sql").read_text())
    espn.ensure_kickoff_column(conn)
    league = espn.get_league_id(conn)
    for name in ("Tottenham", "Fulham"):
        conn.execute("INSERT INTO teams (league_id, name) VALUES (?, ?)", (league, name))
    row = {"date": "2026-12-05", "kickoff": "10:00", "status": "scheduled", "home_id": "1", "away_id": "2",
           "home_ml_open": 2.2, "draw_ml_open": 3.4, "away_ml_open": 3.3, "home_ml": 2.0, "draw_ml": 3.5, "away_ml": 3.8}
    espn.add_fixtures(conn, pd.DataFrame([row]), {"1": "Tottenham Hotspur", "2": "Fulham"}, date(2026, 12, 3))
    espn.add_fixtures(conn, pd.DataFrame([{**row, "home_ml": 1.9}]), {"1": "Tottenham Hotspur", "2": "Fulham"}, date(2026, 12, 3))
    assert conn.execute("SELECT COUNT(*) FROM odds").fetchone() == (6,)           # replaced, not piled up

    market = load_market(conn, closing=False)
    assert market["benchmark"].tolist() == ["DraftKings"]
    assert abs(market["mkt_home"].iloc[0] - (1 / 1.9) / (1 / 1.9 + 1 / 3.5 + 1 / 3.8)) < 1e-9   # the latest price
    assert load_market(conn, closing=True).empty                                    # never a closing benchmark

    game_id = conn.execute("SELECT id FROM games").fetchone()[0]
    conn.executemany("INSERT INTO odds (game_id, bookmaker, market, outcome, price, line, is_closing) VALUES (?, 'Pinnacle', '1x2', ?, ?, NULL, 0)",
                     [(game_id, "home", 2.1), (game_id, "draw", 3.4), (game_id, "away", 3.6)])
    assert load_market(conn, closing=False)["benchmark"].tolist() == ["Pinnacle"]
