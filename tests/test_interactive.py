"""The what-if machine, the parlay calculator and Beat the model."""

import numpy as np
import pandas as pd

import parlay
import whatif
from epl.simulate import simulate_season


def test_forced_results_hold_in_every_premier_league_simulation():
    table = pd.DataFrame({"team": ["A", "B", "C"], "points": [0, 0, 0], "gf": [0, 0, 0], "ga": [0, 0, 0]})
    fixtures = [("A", "B"), ("B", "C")]
    goals = lambda h, a: (1.4, 1.1)
    free = simulate_season(table, fixtures, goals, simulations=2000, seed=1)
    fixed = simulate_season(table, fixtures, goals, simulations=2000, seed=1, forced={("A", "B"): "away", ("B", "C"): "home"})
    b = fixed["teams"].index("B")
    assert fixed["expected_points"][b] == 6                           # B wins both, every time
    assert free["expected_points"][b] < 6
    drawn = simulate_season(table, [("A", "B")], goals, simulations=500, seed=1, forced={("A", "B"): "draw"})
    assert drawn["expected_points"][drawn["teams"].index("A")] == 1 and drawn["expected_points"][drawn["teams"].index("B")] == 1


def test_forced_results_hold_in_every_nfl_simulation():
    from nfl.season import force
    margins = np.array([[3.0, -7.0], [-0.5, 2.0], [10.0, 0.0]])
    out = force(margins.copy(), [11, 12], {11: -1})
    assert (out[:, 0] < 0).all() and list(out[:, 0]) == [-3.0, -1.0, -10.0]      # same size, the picked winner
    assert list(out[:, 1]) == [-7.0, 2.0, 0.0]                                   # unpicked games untouched


def test_change_labels():
    up, down, same = whatif.cell(0.55, 0.40), whatif.cell(0.30, 0.42), whatif.cell(0.5, 0.501)
    assert up["change"] == "+15" and up["dir"] == "up" and down["change"] == "−12" and same["change"] == ""


def test_parlay_chance_odds_and_margin():
    legs = pd.DataFrame({"p": [0.5, 0.8], "market": [0.5, 0.75], "price": [1.91, 1.25]})
    r = parlay.combine(legs)
    assert abs(r["model"] - 0.4) < 1e-12 and r["fair"] == "+150"
    assert abs(r["payout"] - 1.91 * 1.25) < 1e-12 and abs(r["ev"] - (0.4 * 1.91 * 1.25 - 1)) < 1e-12
    assert 0 < r["margin"] < 0.2                                       # the bookmaker keeps a slice
    assert "payout" not in parlay.combine(legs.assign(price=[1.91, np.nan]))
    assert parlay.combine(legs.iloc[0:0]) is None


def test_the_pages_load_without_data():
    from fastapi.testclient import TestClient
    import app
    client = TestClient(app.app)
    for path in ("/whatif/", "/whatif/?sport=premier-league&g1=h", "/parlay/?l5=home", "/pickem/"):
        assert client.get(path).status_code == 200, path
    assert client.get("/whatif/?sport=curling").status_code == 404
