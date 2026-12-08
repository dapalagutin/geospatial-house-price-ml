"""Regression checks for the benchmark's date and property isolation."""

import unittest

import numpy as np
import pandas as pd

from benchmark import date_split, forward_oof, geographic_features


def sales(ids, dates, rates):
    n = len(ids)
    return pd.DataFrame({
        'id': ids, 'date': pd.to_datetime(dates), 'price': np.asarray(rates) * 1_000,
        'lat': np.linspace(47.51, 47.52, n), 'long': np.full(n, -122.3),
        'sqft_living': np.full(n, 1_000),
    })


class BenchmarkIsolationTest(unittest.TestCase):
    def test_comparables_exclude_sales_for_subject_property(self):
        reference = sales([42, 42, 1, 2, 3, 4, 5], ['2015-06-01'] * 7,
                          [1_000, 900, 100, 200, 300, 400, 500])
        subject = sales([42], ['2015-06-02'], [999])
        value = geographic_features(reference, subject).loc[0, 'geo_price_sqft_5']
        self.assertAlmostEqual(value, 300)

    def test_oof_neighborhood_uses_no_sales_from_the_same_or_later_week(self):
        frame = sales(list(range(8)), ['2015-06-01'] * 5 + ['2015-06-08'] * 2 + ['2015-06-15'],
                      [100, 100, 100, 100, 100, 200, 800, 1_000])
        oof = forward_oof(frame)
        self.assertTrue(oof.iloc[:5].isna().all().all())
        self.assertEqual(oof.loc[5, 'geo_price_sqft_5'], 100)
        self.assertEqual(oof.loc[6, 'geo_price_sqft_5'], 100)

    def test_time_split_discards_earlier_sales_for_future_property_ids(self):
        frame = sales(list(range(400)), pd.date_range('2015-01-01', periods=400), [100] * 400)
        frame.loc[10, 'id'] = 320
        frame.loc[11, 'id'] = 240
        tune, validation, development, holdout = date_split(frame)
        self.assertLess(development['date'].max(), holdout['date'].min())
        self.assertLess(tune['date'].max(), validation['date'].min())
        self.assertNotIn(320, development['id'].to_list())
        self.assertNotIn(240, tune['id'].to_list())


if __name__ == '__main__':
    unittest.main()
