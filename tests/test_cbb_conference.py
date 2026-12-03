"""College basketball conference tournaments: formats learned from last season, and the simulation."""

import pandas as pd

import cbb.conference as cc
from web import odds_text

TEAMS = ["A", "B", "C", "D", "E"]


def game(n, home, away, hs, as_, date="2026-02-01", note=None, status="final", conf="Test"):
    return {"id": n, "season": 2025, "date": date, "status": status, "home_team": home, "away_team": away,
            "home_score": hs, "away_score": as_, "home_conference": conf, "away_conference": conf,
            "conference_game": 1, "neutral_site": 1 if note else 0, "notes": note}


def season():
    rows, n = [], 0
    strength = {t: 5 - i for i, t in enumerate(TEAMS)}          # A best ... E worst
    for i, h in enumerate(TEAMS):
        for a in TEAMS[i + 1:]:
            n += 1
            rows.append(game(n, h, a, 70 + strength[h], 70 + strength[a]))
    # the tournament: 4 v 5 first, the winner plays 1; 2 v 3; final (ESPN's wording varies by conference)
    rows += [game(90, "D", "E", 70, 60, "2026-03-05", "Test Championship - 1st Round"),
             game(91, "A", "D", 80, 60, "2026-03-06", "Test Championship - Semifinal"),
             game(92, "B", "C", 75, 70, "2026-03-06", "Test Playoffs - Semifinal"),
             game(93, "A", "B", 70, 65, "2026-03-07", "Test Tournament - Final"),
             game(94, "A", "B", 70, 65, "2026-03-20", "Men's Basketball Championship - East Region - 1st Round")]
    return pd.DataFrame(rows)


def test_standings_and_the_learned_format():
    games = season()
    assert len(cc.tournament_games(games, 2025)) == 4          # the NCAA game isn't a conference tournament game
    assert cc.standings(cc.regular_conference_games(games, 2025)) == TEAMS
    assert cc.templates(games, 2025) == {"Test": ((1, (4, 5)), (2, 3))}


def test_formats_shrink_and_standard_brackets():
    assert cc.fit_template(((1, (4, 5)), (2, 3)), 4) == ((1, 4), (2, 3))      # no 5th team: the 4 seed gets a bye
    assert cc.standard_template(6) == ((1, (4, 5)), (2, (3, 6)))
    assert sorted(cc.leaves_of(cc.standard_template(13))) == list(range(1, 14))


def test_simulation_favors_the_best_team_and_counts_played_games():
    games = season()
    games.loc[games["notes"].isna(), "season"] = 2026            # this season: the same schedule...
    games.loc[games.index[:6], "status"] = "scheduled"          # ...with some of it still to play
    games = games[games["season"] == 2026]
    ratings = pd.DataFrame({"offense": [10.0, 5, 0, -5, -10], "defense": [10.0, 5, 0, -5, -10]}, index=TEAMS)
    odds = cc.simulate(games, 2026, "2026-01-15", {"ratings": ratings, "home_adv": 3.0},
                       {"Test": ((1, (4, 5)), (2, 3))}, n=400).set_index("team")
    assert abs(odds["champion"].sum() - 1) < 1e-9 and abs(odds["top_seed"].sum() - 1) < 1e-9
    assert odds.loc["A", "champion"] > 0.5 > odds.loc["B", "champion"] > odds.loc["E", "champion"]
    assert (odds["qualify"] == 1).all() and (odds["games"] == 4).all()


def test_chances_that_round_to_zero_say_under_one_percent():
    assert odds_text(0.005) == "<1%" and odds_text(0.004) == "<1%" and odds_text(0.006) == "1%" and odds_text(0) == "–"
