"""The Premier League team-news experiment: who counts as a missing regular, and how it moves the forecast."""

import pandas as pd

from epl import availability, records


def snapshot():
    rows = [("Keeper", "Arsenal", "available", 100, 12), ("Striker", "Arsenal", "injured", 0, 11),
            ("Winger", "Arsenal", "doubtful", 25, 9), ("Back-up", "Arsenal", "injured", 0, 2),
            ("Mid", "Arsenal", "doubtful", 75, 10), ("Other", "Chelsea", "suspended", 0, 12)]
    return pd.DataFrame(rows, columns=["name", "team", "status", "chance_this_round", "starts"])


def test_only_regulars_ruled_out_or_unlikely_count():
    assert availability.regulars_out(snapshot(), "Arsenal") == ["Striker", "Winger"]   # not the back-up, not the 75% doubt
    assert availability.regulars_out(snapshot(), "Chelsea") == ["Other"]
    assert availability.regulars_out(snapshot(), "Spurs") == [] and availability.regulars_out(pd.DataFrame(), "Arsenal") == []


def test_missing_regulars_shift_the_forecast_the_right_way():
    assert availability.adjust(1.5, 1.2, 0, 0) == (1.5, 1.2)
    home, away = availability.adjust(1.5, 1.2, 2, 0)
    assert home < 1.5 and away > 1.2                                   # fewer goals scored, more conceded
    base, worse = availability.chances(1.5, 1.2), availability.chances(home, away)
    assert abs(sum(base.values()) - 1) < 1e-9 and worse["home"] < base["home"]


def test_the_experiment_keeps_its_own_record(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "RECORD_PATH", tmp_path / "official.csv")
    assert records.read_record(tmp_path / "news.csv").empty
    assert records.read_record().empty
