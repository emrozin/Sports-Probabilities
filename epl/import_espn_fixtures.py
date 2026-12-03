"""Add the next three weeks of Premier League fixtures from ESPN's schedule.

Usage:
    python -m epl.import_espn_fixtures

football-data.co.uk only lists the next round, a few days ahead, so the Premier League page
used to show just the next day or two of matches while every other league showed three weeks.
ESPN's schedule (already downloaded by ucl.import_espn into data/raw/espn_soccer/) has the
whole season. This step adds any Premier League fixture in the next 21 days that isn't in the
database yet, as a 'scheduled' game; football-data.co.uk's fixtures and odds fill in the same
row later (games are matched by season and teams, not date). Postponed or moved matches get
their new date. ESPN's DraftKings odds (about the next two rounds) are saved the way
ucl/import_espn.py saves them: is_closing 0 is the opening price, 1 the latest. The site shows
them only until Pinnacle's or Betfair's arrive. Nothing is downloaded here; safe to re-run.
"""

import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from epl.import_epl import DB_PATH, SCHEMA_PATH, find_game, get_league_id
from epl.import_fixtures import ensure_kickoff_column, season_for

CACHE_DIR = Path("data/raw/espn_soccer")
DAYS_AHEAD = 21
EASTERN, UK = ZoneInfo("America/New_York"), ZoneInfo("Europe/London")

# ESPN names that the general rules below can't turn into ours (football-data.co.uk's)
NAMES = {"Manchester United": "Man United", "Manchester City": "Man City", "Nottingham Forest": "Nott'm Forest",
         "Wolverhampton Wanderers": "Wolves", "West Bromwich Albion": "West Brom", "Queens Park Rangers": "QPR",
         "Sheffield Wednesday": "Sheffield Weds", "Brighton & Hove Albion": "Brighton"}
PREFIXES = ("AFC ",)
SUFFIXES = (" Hotspur", " City", " Town", " United", " County", " Rovers", " Athletic", " Wanderers", " Albion")


def our_name(espn_name: str, known: set[str]) -> str | None:
    """'Tottenham Hotspur' -> 'Tottenham', 'AFC Bournemouth' -> 'Bournemouth'; None if no club matches."""
    if espn_name in known:
        return espn_name
    if NAMES.get(espn_name) in known:
        return NAMES[espn_name]
    name = espn_name
    for prefix in PREFIXES:
        name = name.removeprefix(prefix)
    for suffix in SUFFIXES:
        if name.endswith(suffix) and name.removesuffix(suffix) in known:
            return name.removesuffix(suffix)
    return name if name in known else None


def uk_time(day: str, kickoff: str) -> tuple[str, str | None]:
    """ESPN's US Eastern date and time -> the UK date and time the rest of the Premier League data uses."""
    if not isinstance(kickoff, str) or ":" not in kickoff:
        return day, None
    when = datetime.fromisoformat(f"{day}T{kickoff}").replace(tzinfo=EASTERN).astimezone(UK)
    return when.strftime("%Y-%m-%d"), when.strftime("%H:%M")


def upcoming(schedule: pd.DataFrame, today: date, days: int = DAYS_AHEAD) -> pd.DataFrame:
    """Scheduled games from today through the next `days` days (by ESPN's date)."""
    last = (today + timedelta(days=days)).isoformat()
    keep = (schedule["status"] == "scheduled") & (schedule["date"] >= today.isoformat()) & (schedule["date"] <= last)
    return schedule[keep]


def save_odds(conn: sqlite3.Connection, game_id: int, game) -> bool:
    """ESPN's DraftKings 1X2 prices for a scheduled game (opening and latest), replacing any saved before."""
    saved = False
    for closing, suffix in ((0, "_open"), (1, "")):
        prices = {side: getattr(game, f"{side}_ml{suffix}", None) for side in ("home", "draw", "away")}
        if any(p is None or pd.isna(p) or float(p) <= 1 for p in prices.values()):
            continue
        conn.execute("""DELETE FROM odds WHERE game_id = ? AND bookmaker = 'DraftKings' AND market = '1x2'
                        AND is_closing = ?""", (game_id, closing))
        conn.executemany("""INSERT INTO odds (game_id, bookmaker, market, outcome, price, line, is_closing)
                              VALUES (?, 'DraftKings', '1x2', ?, ?, NULL, ?)""",
                         [(game_id, side, float(p), closing) for side, p in prices.items()])
        saved = True
    return saved


def add_fixtures(conn: sqlite3.Connection, schedule: pd.DataFrame, espn_teams: dict[str, str],
                 today: date) -> tuple[int, int, list[str]]:
    """Returns (games added, games moved to a new date, ESPN names with no match)."""
    league_id = get_league_id(conn)
    team_ids = {name: team_id for team_id, name in
                conn.execute("SELECT id, name FROM teams WHERE league_id = ?", (league_id,))}
    added = moved = 0
    unknown = []
    for g in upcoming(schedule, today).itertuples():
        names = [espn_teams.get(str(i), str(i)) for i in (g.home_id, g.away_id)]
        home, away = (our_name(n, set(team_ids)) for n in names)
        if home is None or away is None:
            unknown += [n for n, ours in zip(names, (home, away)) if ours is None]
            continue
        day, kickoff = uk_time(g.date, g.kickoff)
        season = season_for(pd.Timestamp(day))
        game_id = find_game(conn, league_id, season, team_ids[home], team_ids[away])
        if game_id is None:
            game_id = conn.execute("""INSERT INTO games (league_id, season, date, home_team_id, away_team_id, status, kickoff)
                                      VALUES (?, ?, ?, ?, ?, 'scheduled', ?)""",
                                   (league_id, season, day, team_ids[home], team_ids[away], kickoff)).lastrowid
            added += 1
        else:
            status, old_day, old_kickoff = conn.execute("SELECT status, date, kickoff FROM games WHERE id = ?",
                                                        (game_id,)).fetchone()
            if status != "scheduled":
                continue
            if (old_day, old_kickoff) != (day, kickoff):
                conn.execute("UPDATE games SET date = ?, kickoff = ? WHERE id = ?", (day, kickoff, game_id))
                moved += 1
        save_odds(conn, game_id, g)
    return added, moved, sorted(set(unknown))


def main(argv: list[str] | None = None, today: date | None = None) -> None:
    today = today or datetime.now(UK).date()
    season = today.year if today.month >= 7 else today.year - 1
    path = CACHE_DIR / f"eng.1_{season}.csv"
    if not path.exists():
        print(f"No ESPN schedule at {path} yet (ucl.import_espn downloads it); skipping.")
        return
    schedule = pd.read_csv(path, dtype={"event_id": str, "home_id": str, "away_id": str, "date": str, "kickoff": str})
    teams = pd.read_csv(CACHE_DIR / "teams.csv", dtype=str).drop_duplicates("team_id", keep="last")
    espn_teams = dict(zip(teams["team_id"], teams["name"]))

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_PATH.read_text())
    ensure_kickoff_column(conn)
    added, moved, unknown = add_fixtures(conn, schedule, espn_teams, today)
    conn.commit()
    conn.close()
    print(f"ESPN schedule: {added} new Premier League fixtures in the next {DAYS_AHEAD} days, {moved} moved to a new date.")
    if unknown:
        print("ESPN club names with no match (add them to NAMES in epl/import_espn_fixtures.py):", ", ".join(unknown))
        sys.exit(1)


if __name__ == "__main__":
    main()
