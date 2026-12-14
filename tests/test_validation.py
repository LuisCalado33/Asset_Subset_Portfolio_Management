"""
Checks of the choice of λ and epochs on the validation years, on synthetic grids, from the
root folder of the repository:

    python -m unittest discover tests
"""
import unittest

import numpy as np
import pandas as pd

from portfolio.analysis import chosen_rows, series_metrics, validation_choice, validation_scores

YEARS = (2006, 2007, 2008, 2009)
SEEDS = (111, 222)


def synthetic_grid(edges, rng):
    """
    Long daily returns of a grid with one row per (λ, epochs, seed, date). `edges` maps a
    grid point to its mean daily return in each year of YEARS.
    """
    rows = []
    for (lam, epochs), means in edges.items():
        for seed in SEEDS:
            for year, mu in zip(YEARS, means):
                dates = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")
                rows.append(pd.DataFrame({"risk_aversion": lam, "epochs": epochs, "seed": seed,
                                          "date": dates, "ret": mu + 0.01 * rng.standard_normal(len(dates))}))
    return pd.concat(rows, ignore_index=True)


class ValidationChoiceTest(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)
        # λ=1 wins in 2006 only; λ=5 wins 2007-2009 by more, so it leads over 2006-2008
        self.grid = synthetic_grid({(1.0, 100): (0.004, -0.002, -0.002, -0.002),
                                    (5.0, 100): (0.000, 0.003, 0.003, 0.003),
                                    (np.inf, 100): (-0.001, -0.001, -0.001, -0.001)}, self.rng)

    def test_choice_uses_the_validation_years(self):
        self.assertEqual(validation_choice(self.grid, [2006])["risk_aversion"], 1.0)
        self.assertEqual(validation_choice(self.grid, [2006, 2007, 2008])["risk_aversion"], 5.0)

    def test_score_is_the_mean_over_seeds_of_the_sharpe(self):
        choice = validation_choice(self.grid, [2006, 2007, 2008])
        g = self.grid[(self.grid["risk_aversion"] == 5.0) & (self.grid["date"].dt.year <= 2008)]
        expected = np.mean([series_metrics(s.sort_values("date")["ret"])["sharpe"]
                            for _, s in g.groupby("seed")])
        self.assertAlmostEqual(choice["score"], expected, places=9)

    def test_test_years_play_no_part(self):
        before = validation_scores(self.grid, [2006, 2007])
        changed = self.grid.copy()
        later = changed["date"].dt.year >= 2008
        changed.loc[later & (changed["risk_aversion"] == 1.0), "ret"] += 0.05
        pd.testing.assert_series_equal(before, validation_scores(changed, [2006, 2007]))

    def test_ties_go_to_the_smaller_lambda_and_fewer_epochs(self):
        base = synthetic_grid({(2.0, 50): (0.001,) * 4}, np.random.default_rng(1))
        tied = pd.concat([base.assign(risk_aversion=lam, epochs=ep)
                          for lam, ep in ((5.0, 50), (2.0, 400), (2.0, 50), (np.inf, 10))])
        choice = validation_choice(tied, [2006])
        self.assertEqual((choice["risk_aversion"], choice["epochs"]), (2.0, 50))

    def test_validation_years_need_returns(self):
        with self.assertRaises(ValueError):
            validation_choice(self.grid, [2005])

    def test_one_market_in_a_dict_is_the_same_choice(self):
        pd.testing.assert_series_equal(validation_scores({"us": self.grid}, [2006, 2007]),
                                       validation_scores(self.grid, [2006, 2007]))

    def test_several_markets_share_one_choice(self):
        # λ=1 is best in the first market and λ=5 in the second; λ=5 has the higher mean
        other = synthetic_grid({(1.0, 100): (-0.001,) * 4, (5.0, 100): (0.004,) * 4,
                                (np.inf, 100): (0.000,) * 4}, np.random.default_rng(2))
        first = validation_choice(self.grid, [2006])
        second = validation_choice(other, [2006])
        both = validation_choice({"a": self.grid, "b": other}, [2006])
        self.assertEqual((first["risk_aversion"], second["risk_aversion"]), (1.0, 5.0))
        self.assertEqual(both["risk_aversion"], 5.0)
        scores = [validation_choice(g[g["risk_aversion"] == 5.0], [2006])["score"] for g in (self.grid, other)]
        self.assertAlmostEqual(both["score"], np.mean(scores), places=12)

    def test_chosen_rows(self):
        c = validation_choice(self.grid, [2006])
        test_years = list(YEARS[1:])
        choice = pd.DataFrame({"risk_aversion": c["risk_aversion"], "epochs": c["epochs"]}, index=test_years)
        rows = chosen_rows(self.grid, choice, self.grid["date"].dt.year)
        self.assertEqual(sorted(rows["date"].dt.year.unique()), test_years)
        self.assertEqual(list(rows["risk_aversion"].unique()), [1.0])
        n_days = self.grid[(self.grid["risk_aversion"] == 1.0) & (self.grid["date"].dt.year > 2006)].shape[0]
        self.assertEqual(len(rows), n_days)


if __name__ == "__main__":
    unittest.main()
