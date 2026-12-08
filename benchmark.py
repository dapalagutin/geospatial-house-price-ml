"""Benchmark house-price regressors with a forward, property-disjoint holdout."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from sklearn.neighbors import BallTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 42
TARGET = 'price'
NEIGHBORS = (5, 20, 50)
NUMERIC = (
    'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 'waterfront',
    'view', 'condition', 'grade', 'sqft_above', 'sqft_basement', 'yr_built',
    'yr_renovated', 'lat', 'long', 'sqft_living15', 'sqft_lot15',
)
FIXED_CATBOOST = {'depth': 6, 'iterations': 650, 'learning_rate': 0.06, 'l2_leaf_reg': 5}
CATBOOST_GRID = (
    {'depth': 5, 'iterations': 950, 'learning_rate': 0.05, 'l2_leaf_reg': 5},
    {'depth': 7, 'iterations': 950, 'learning_rate': 0.05, 'l2_leaf_reg': 5},
    {'depth': 8, 'iterations': 950, 'learning_rate': 0.04, 'l2_leaf_reg': 7},
    {'depth': 9, 'iterations': 850, 'learning_rate': 0.05, 'l2_leaf_reg': 8},
)


def load_sales(path, *, labeled=True):
    """Read the competition CSV or original public OpenML ARFF without sorting rows."""
    expected = {'id', 'date', 'zipcode', *NUMERIC}
    if labeled:
        expected.add(TARGET)
    if path.suffix.lower() == '.arff':
        lines = path.read_text(encoding='utf-8').splitlines()
        names = [re.match(r'@attribute\s+(\S+)', line, re.IGNORECASE).group(1)
                 for line in lines if line.lower().startswith('@attribute ')]
        data_start = next(i for i, line in enumerate(lines) if line.lower() == '@data')
        frame = pd.read_csv(path, names=names, skiprows=data_start + 1, na_values='?')
    else:
        frame = pd.read_csv(path)
    missing = expected.difference(frame.columns)
    if missing:
        raise ValueError(f'Missing columns in {path.name}: {", ".join(sorted(missing))}')

    frame = frame.loc[:, [name for name in frame.columns if name in expected]].copy()
    dates = frame['date'].astype(str).str.strip('"\'')
    compact = pd.to_datetime(dates, format='%Y%m%dT%H%M%S', errors='coerce')
    frame['date'] = compact.fillna(pd.to_datetime(dates, format='mixed', errors='coerce'))
    frame['zipcode'] = frame['zipcode'].astype('string').fillna('unknown').astype(str)
    for column in (*NUMERIC, *((TARGET,) if labeled else ())):
        frame[column] = pd.to_numeric(frame[column], errors='coerce').replace([np.inf, -np.inf], np.nan)

    valid = (frame['id'].notna() & frame['date'].notna() & frame['sqft_living'].gt(0)
             & frame['lat'].between(-90, 90) & frame['long'].between(-180, 180))
    if labeled:
        valid &= frame[TARGET].gt(0)
    if not valid.all():
        raise ValueError(f'{path.name} has {int((~valid).sum())} invalid IDs, dates, prices, areas or coordinates')

    metadata = {
        'file': path.name,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'rows': len(frame),
        'distinct_properties': int(frame['id'].nunique()),
        'date_min': frame['date'].min().date().isoformat(),
        'date_max': frame['date'].max().date().isoformat(),
    }
    return frame, metadata


def date_split(frame):
    """Keep whole calendar days together and remove future-window property IDs from training."""
    ordered = frame.sort_values(['date', 'id'], kind='stable')
    cutoff = ordered['date'].iloc[int(0.8 * len(ordered))]
    valid_cutoff = ordered['date'].iloc[int(0.6 * len(ordered))]
    holdout = ordered[ordered['date'].ge(cutoff)].copy()
    earlier = ordered[ordered['date'].lt(cutoff)]
    development = earlier[~earlier['id'].isin(holdout['id'])].copy()
    validation = development[development['date'].ge(valid_cutoff)].copy()
    earlier_tune = development[development['date'].lt(valid_cutoff)]
    tune = earlier_tune[~earlier_tune['id'].isin(validation['id'])].copy()
    if min(map(len, (tune, validation, holdout))) < max(NEIGHBORS):
        raise ValueError('The benchmark requires at least 50 observations per chronological window')
    return tune, validation, development, holdout


def geographic_features(reference, subjects):
    """Estimate USD/sqft from Haversine neighbors, excluding subject property IDs."""
    result = pd.DataFrame(np.nan, index=subjects.index,
                          columns=[f'geo_price_sqft_{k}' for k in NEIGHBORS])
    if len(reference) < min(NEIGHBORS) or subjects.empty:
        return result

    tree = BallTree(np.radians(reference[['lat', 'long']].to_numpy()), metric='haversine')
    max_repeats = reference['id'].value_counts().max()
    candidate_count = min(len(reference), max(NEIGHBORS) + max_repeats)
    neighbors = tree.query(np.radians(subjects[['lat', 'long']].to_numpy()),
                           k=candidate_count, return_distance=False)
    rates = (reference[TARGET] / reference['sqft_living']).to_numpy()[neighbors]
    eligible = reference['id'].to_numpy()[neighbors] != subjects['id'].to_numpy()[:, None]
    rank = np.cumsum(eligible, axis=1)
    for k in NEIGHBORS:
        use = eligible & (rank <= k)
        sums = np.where(use, rates, 0).sum(axis=1)
        counts = use.sum(axis=1)
        result[f'geo_price_sqft_{k}'] = np.divide(
            sums, counts, out=np.full(len(subjects), np.nan), where=counts >= k,
        )
    return result


def forward_oof(frame):
    """Construct training geo features using only sales strictly before the row's week."""
    weeks = frame['date'].dt.to_period('W-SUN').dt.start_time
    blocks = []
    for week, batch in frame.groupby(weeks, sort=True):
        history = frame[frame['date'].lt(week)]
        blocks.append(geographic_features(history, batch))
    return pd.concat(blocks).reindex(frame.index)


def make_features(frame, *, engineered):
    features = frame[[*NUMERIC, 'zipcode']].copy()
    features['sale_day'] = (frame['date'] - pd.Timestamp('2000-01-01')).dt.days
    if engineered:
        living = frame['sqft_living']
        features['house_age'] = frame['date'].dt.year - frame['yr_built']
        features['renovated'] = frame['yr_renovated'].gt(0).astype(int)
        features['bedrooms_per_1000_sqft'] = 1_000 * frame['bedrooms'].div(living)
        features['bathrooms_per_bedroom'] = frame['bathrooms'].div(frame['bedrooms'].replace(0, np.nan))
        features['area_per_floor'] = frame['sqft_above'].div(frame['floors'].replace(0, np.nan))
        features['basement_share'] = frame['sqft_basement'].div(living)
        features['living_to_lot'] = living.div(frame['sqft_lot'].replace(0, np.nan))
        features['living_vs_neighbors'] = living.div(frame['sqft_living15'].replace(0, np.nan))
        features['lot_vs_neighbors'] = frame['sqft_lot'].div(frame['sqft_lot15'].replace(0, np.nan))
        features['quality_weighted_area'] = living * frame['grade']
        phase = frame['date'].dt.day_of_year * 2 * np.pi / 365.25
        features['season_sin'] = np.sin(phase)
        features['season_cos'] = np.cos(phase)
        lat = np.radians(frame['lat'] - 47.6062)
        lon = np.radians(frame['long'] - (-122.3321))
        features['dist_to_seattle_km'] = 6_371 * np.hypot(lat, np.cos(np.radians(47.6062)) * lon)
    return features


def catboost_fit(features, labels, parameters, threads):
    model = CatBoostRegressor(
        **parameters, cat_features=['zipcode'], loss_function='RMSE',
        random_seed=SEED, thread_count=threads, verbose=False, allow_writing_files=False,
    )
    return model.fit(features, np.log(labels))


def spatial_baseline(subjects, geo, k, historical_median):
    return geo[f'geo_price_sqft_{k}'].mul(subjects['sqft_living']).fillna(historical_median)


def regression_metrics(actual, predictions):
    return {
        'mape_pct': 100 * mean_absolute_percentage_error(actual, predictions),
        'mae_usd': mean_absolute_error(actual, predictions),
        'rmse_usd': root_mean_squared_error(actual, predictions),
        'median_ape_pct': 100 * np.median(np.abs(np.asarray(predictions) / np.asarray(actual) - 1)),
        'within_10_pct': 100 * np.mean(np.abs(np.asarray(predictions) / np.asarray(actual) - 1) <= .1),
    }


def tune_models(tune, validation, threads):
    train_geo = forward_oof(tune)
    val_geo = geographic_features(tune, validation)
    train_features = make_features(tune, engineered=True).join(train_geo)
    val_features = make_features(validation, engineered=True).join(val_geo)
    base_price = tune[TARGET].median()
    knn_mape = {k: 100 * mean_absolute_percentage_error(
        validation[TARGET], spatial_baseline(validation, val_geo, k, base_price),
    ) for k in NEIGHBORS}
    trials = []
    for params in (FIXED_CATBOOST, *CATBOOST_GRID):
        model = catboost_fit(train_features, tune[TARGET], params, threads)
        value = 100 * mean_absolute_percentage_error(validation[TARGET], np.exp(model.predict(val_features)))
        trials.append({'params': params, 'validation_mape_pct': value})
        print(f"Validation MAPE {value:.3f}% | depth {params['depth']}, {params['iterations']} trees", flush=True)
    selected = min(trials, key=lambda trial: trial['validation_mape_pct'])
    return selected, trials, min(knn_mape, key=knn_mape.get), knn_mape


def fit_holdout(development, holdout, selected, knn_k, threads):
    raw_dev = make_features(development, engineered=False)
    raw_holdout = make_features(holdout, engineered=False)
    engineered_dev = make_features(development, engineered=True)
    engineered_holdout = make_features(holdout, engineered=True)
    dev_geo = forward_oof(development)
    holdout_geo = geographic_features(development, holdout)
    geo_dev, geo_holdout = engineered_dev.join(dev_geo), engineered_holdout.join(holdout_geo)
    median = development[TARGET].median()
    raw_numeric = raw_dev.columns.drop('zipcode').to_list()
    preprocess = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), raw_numeric),
        ('zip', OneHotEncoder(handle_unknown='ignore'), ['zipcode']),
    ])
    ridge = make_pipeline(preprocess, Ridge(alpha=10, solver='lsqr')).fit(raw_dev, np.log(development[TARGET]))
    predictions = pd.DataFrame({
        'median': np.full(len(holdout), median),
        'ridge': np.exp(ridge.predict(raw_holdout)),
        'spatial_knn': spatial_baseline(holdout, holdout_geo, knn_k, median).to_numpy(),
    }, index=holdout.index)
    models = (
        ('catboost_raw', raw_dev, raw_holdout, FIXED_CATBOOST),
        ('catboost_engineered', engineered_dev, engineered_holdout, FIXED_CATBOOST),
        ('catboost_spatial', geo_dev, geo_holdout, FIXED_CATBOOST),
        ('catboost_spatial_tuned', geo_dev, geo_holdout, selected['params']),
    )
    importance = {}
    for name, train_x, val_x, params in models:
        model = catboost_fit(train_x, development[TARGET], params, threads)
        predictions[name] = np.exp(model.predict(val_x))
        if name == 'catboost_spatial_tuned':
            scores = pd.Series(model.feature_importances_, index=train_x.columns)
            importance = scores.nlargest(10).to_dict()
    metrics = {name: regression_metrics(holdout[TARGET], predictions[name]) for name in predictions}
    coverage = {
        'training_oof_complete_rows': int(dev_geo.notna().all(axis=1).sum()),
        'holdout_complete_rows': int(holdout_geo.notna().all(axis=1).sum()),
    }
    return predictions, metrics, importance, coverage


def price_slices(development, holdout):
    lower, upper = development[TARGET].quantile([.25, .75])
    labels = ['Lower quarter', 'Middle half', 'Upper quarter']
    return pd.cut(holdout[TARGET], [-np.inf, lower, upper, np.inf], labels=labels), [lower, upper]


def make_error_slices(development, holdout, predictions, candidate):
    tiers, bounds = price_slices(development, holdout)
    partitions = [('price_band', tiers), ('county_zipcode', holdout['zipcode'])]
    rows = []
    for grouping, groups in partitions:
        for label, selection in groups.groupby(groups, observed=True).groups.items():
            if len(selection) < 40:
                continue
            for model in ('catboost_engineered', candidate):
                actual = holdout.loc[selection, TARGET]
                predicted = predictions.loc[selection, model]
                rows.append({
                    'grouping': grouping, 'slice': str(label), 'rows': len(selection), 'model': model,
                    'median_actual_usd': actual.median(),
                    'mean_bias_usd': (predicted - actual).mean(),
                    **regression_metrics(actual, predicted),
                })
    return pd.DataFrame(rows), bounds


def spatial_effect_interval(holdout, predictions, samples=2_000):
    """Estimate uncertainty in the fixed-configuration ablation's paired MAPE delta."""
    actual = holdout[TARGET]
    before = (predictions['catboost_engineered'].div(actual) - 1).abs()
    after = (predictions['catboost_spatial'].div(actual) - 1).abs()
    by_property = (100 * (after - before)).groupby(holdout['id']).agg(['sum', 'size'])
    deltas, counts = by_property['sum'].to_numpy(), by_property['size'].to_numpy()
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(samples):
        sampled = rng.integers(len(by_property), size=len(by_property))
        estimates.append(deltas[sampled].sum() / counts[sampled].sum())
    return {
        'spatial_minus_engineered_mape_pp': 100 * (after - before).mean(),
        'property_bootstrap_95_pct_interval_pp': np.quantile(estimates, [.025, .975]).tolist(),
        'bootstrap_resamples': samples,
    }


def summarize_split(tune, validation, development, holdout, total):
    def window(frame):
        return {
            'rows': len(frame), 'start': frame['date'].min().date().isoformat(),
            'end': frame['date'].max().date().isoformat(), 'unique_ids': int(frame['id'].nunique()),
        }
    return {
        'tune_train': window(tune), 'validation': window(validation),
        'development': window(development), 'holdout': window(holdout),
        'purged_for_holdout_property_overlap': total - len(development) - len(holdout),
        'purged_for_validation_property_overlap': len(development) - len(tune) - len(validation),
        'development_holdout_shared_ids': int(development['id'].isin(holdout['id']).sum()),
        'tune_validation_shared_ids': int(tune['id'].isin(validation['id']).sum()),
    }


def write_submission(train, test_path, sample_path, selected, output, threads):
    test, source = load_sales(test_path, labeled=False)
    sample = pd.read_csv(sample_path)
    if list(sample.columns) != ['index', TARGET] or not np.array_equal(sample['index'], np.arange(1, len(test) + 1)):
        raise ValueError('Expected the competition sample with its 1-based test-row index')
    dates_mismatch = test['date'].min() <= train['date'].max()
    x_train = make_features(train, engineered=True).join(forward_oof(train))
    x_test = make_features(test, engineered=True).join(geographic_features(train, test))
    model = catboost_fit(x_train, train[TARGET], selected['params'], threads)
    sample[TARGET] = np.exp(model.predict(x_test))
    sample.to_csv(output, index=False)
    print(f'Generated {len(sample):,} predictions at {output}; no submission was uploaded.', flush=True)
    return {'source': source, 'rows': len(sample), 'overlapping_date_windows': bool(dates_mismatch)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='Labeled course CSV or public OpenML ARFF.')
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--test', type=Path, help='Optional unlabeled course CSV.')
    parser.add_argument('--sample-submission', type=Path, help='Course sample submission for test-row ordering.')
    parser.add_argument('--submission-output', type=Path, default=Path('.local/submission.csv'))
    args = parser.parse_args()
    if bool(args.test) != bool(args.sample_submission):
        parser.error('--test and --sample-submission must be provided together')
    if args.threads < 1:
        parser.error('--threads must be at least one')
    print('Loading and splitting sales…', flush=True)
    sales, source = load_sales(args.data)
    tune, validation, development, holdout = date_split(sales)
    print(f'{len(tune):,} tune-train | {len(validation):,} validation | {len(holdout):,} holdout', flush=True)
    selected, trials, knn_k, knn_trials = tune_models(tune, validation, args.threads)
    print('Scoring all configurations on the frozen holdout…', flush=True)
    predictions, metrics, importance, coverage = fit_holdout(development, holdout, selected, knn_k, args.threads)
    candidate = 'catboost_spatial_tuned'
    slices, bounds = make_error_slices(development, holdout, predictions, candidate)
    report = {
        'data': source,
        'split': summarize_split(tune, validation, development, holdout, len(sales)),
        'geo_feature_coverage': coverage,
        'validation_trials': trials,
        'knn_validation_mape_pct': knn_trials,
        'selected_knn_k': knn_k,
        'preselected_candidate': candidate,
        'candidate_configuration': selected,
        'holdout': metrics,
        'fixed_spatial_ablation': spatial_effect_interval(holdout, predictions),
        'price_slice_cutoffs_usd': bounds,
        'candidate_feature_importance': importance,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    pd.DataFrame.from_dict(metrics, orient='index').rename_axis('model').to_csv(args.output / 'metrics.csv')
    slices.to_csv(args.output / 'error_slices.csv', index=False)
    for name, values in metrics.items():
        print(f"{name:>22}  MAPE {values['mape_pct']:6.2f}%  MAE ${values['mae_usd']:,.0f}", flush=True)

    from plots import plot_results

    plot_results(development, holdout, predictions, metrics, slices, args.output / 'charts')
    if args.test is not None:
        args.submission_output.parent.mkdir(parents=True, exist_ok=True)
        write_submission(sales, args.test, args.sample_submission, selected, args.submission_output, args.threads)


if __name__ == '__main__':
    main()
