"""Generate aggregate diagnostics for the housing benchmark."""

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


NAVY = '#172c44'
MUTED = '#577087'
TEAL = '#087c76'
BLUE = '#4b78a7'
GRID = '#dce6ee'
PALE = '#d5eeeb'
CANDIDATE = 'catboost_spatial_tuned'


def style_axis(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(GRID)
    ax.tick_params(length=0, pad=5, colors=MUTED)
    ax.grid(axis='y', color=GRID, alpha=.7, linewidth=.75)
    ax.set_axisbelow(True)


def headline(fig, title, caption):
    fig.suptitle(title, x=.06, y=.98, ha='left', va='top', fontsize=18, color=NAVY, weight='bold')
    caption_y = .98 - 27 / (72 * fig.get_figheight())
    fig.text(.06, caption_y, caption, color=MUTED, fontsize=9, ha='left', va='top')


def money(value, _position=None):
    return f'${value / 1e6:g}m' if value >= 1e6 else f'${value / 1e3:g}k'


def write(fig, folder, name):
    fig.savefig(folder / name, dpi=170, facecolor='white', bbox_inches='tight', pad_inches=.18)
    plt.close(fig)


def plot_overview(development, folder):
    fig, panels = plt.subplots(2, 2, figsize=(11, 6.7))
    fig.subplots_adjust(left=.085, right=.96, bottom=.105, top=.84, wspace=.3, hspace=.66)
    headline(fig, 'What drives variation in home prices?',
             f'Development data  |  {len(development):,} transactions before the holdout')
    for ax in panels.flat:
        style_axis(ax)

    ax = panels[0, 0]
    prices = development['price']
    ax.hist(prices, bins=np.geomspace(prices.min(), prices.max(), 43), color=TEAL, edgecolor='white')
    ax.axvline(prices.median(), color=NAVY, linestyle='--', linewidth=1.5,
               label=f'Median {money(prices.median())}')
    ax.set(xscale='log', xlabel='Sale price (log scale)', ylabel='Transactions', title='Sale price distribution')
    ax.set_xticks([100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000])
    ax.xaxis.set_major_formatter(FuncFormatter(money))
    ax.legend(loc='upper right', frameon=False, edgecolor='white', fontsize=8)

    ax = panels[0, 1]
    monthly = development.groupby(development['date'].dt.to_period('M'))['price']
    quantiles = monthly.quantile([.25, .5, .75]).unstack()
    months = quantiles.index.to_timestamp()
    ax.fill_between(months, quantiles[.25], quantiles[.75], color=PALE, label='Middle 50%')
    ax.plot(months, quantiles[.5], color=TEAL, linewidth=1.9, marker='o', markersize=3, label='Median')
    ax.set(title='Prices by month', ylabel='Sale price', xlabel='Transaction month')
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b %y'))
    ax.legend(loc='upper right', frameon=False, fontsize=8)

    ax = panels[1, 0]
    density = ax.hexbin(development['sqft_living'], prices, gridsize=30, mincnt=4,
                        xscale='log', yscale='log', cmap='viridis', norm=LogNorm())
    ax.set(title='Price and living area', xlabel='Living area, sqft (log scale)', ylabel='Sale price (log scale)')
    ax.set_xticks([500, 1_000, 2_000, 4_000, 8_000])
    ax.set_yticks([100_000, 250_000, 500_000, 1_000_000, 2_500_000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    fig.colorbar(density, ax=ax, label='Transactions', pad=.025)

    ax = panels[1, 1]
    grade_groups = development.groupby('grade')['price']
    grade_summary = grade_groups.quantile([.25, .5, .75]).unstack()
    grade_summary = grade_summary.loc[grade_groups.size().ge(30)]
    ax.errorbar(grade_summary.index, grade_summary[.5],
                yerr=[grade_summary[.5] - grade_summary[.25], grade_summary[.75] - grade_summary[.5]],
                fmt='o-', color=TEAL, capsize=3, linewidth=1.4)
    ax.set_xticks(grade_summary.index)
    ax.set(title='Grade and typical price', xlabel='Construction grade (groups with 30+ sales)', ylabel='Median and IQR')
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    write(fig, folder, 'eda_overview.png')


def plot_geography(development, folder):
    fig, panels = plt.subplots(1, 2, figsize=(11, 5.2))
    fig.subplots_adjust(left=.078, right=.96, bottom=.13, top=.82, wspace=.36)
    headline(fig, 'Nearby sales carry a price signal',
             'Development data  |  Geographic aggregates; at least nine sales per displayed cell')
    rate = development['price'] / development['sqft_living']
    lo, hi = rate.quantile([.08, .92])
    for ax in panels:
        style_axis(ax)
        ax.set_aspect(1 / np.cos(np.radians(development['lat'].median())))
        ax.set(xlabel='Longitude', ylabel='Latitude')
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    density = panels[0].hexbin(development['long'], development['lat'], gridsize=31,
                               mincnt=9, cmap='Blues', norm=LogNorm())
    panels[0].set_title('Transaction density')
    fig.colorbar(density, ax=panels[0], pad=.018, label='Transactions')
    values = panels[1].hexbin(development['long'], development['lat'], C=rate, gridsize=31,
                              mincnt=9, reduce_C_function=np.median, cmap='viridis', vmin=lo, vmax=hi)
    panels[1].set_title('Median price per square foot')
    fig.colorbar(values, ax=panels[1], pad=.018, extend='both', label='USD per sqft')
    write(fig, folder, 'eda_geography.png')


def plot_features(development, folder):
    labels = {'sqft_living': 'Living area', 'grade': 'Construction grade', 'sqft_above': 'Above-ground area',
              'bathrooms': 'Bathrooms', 'sqft_living15': 'Nearby living area', 'bedrooms': 'Bedrooms',
              'lat': 'Latitude', 'yr_built': 'Year built', 'sqft_lot': 'Lot area', 'long': 'Longitude'}
    association = development[list(labels)].corrwith(development['price'], method='spearman')
    association = association.sort_values()
    fig, ax = plt.subplots(figsize=(10.5, 5.25))
    fig.subplots_adjust(left=.21, right=.94, bottom=.15, top=.82)
    headline(fig, 'Size, quality and location all matter',
             'Development data  |  Spearman association with sale price; each feature viewed separately')
    style_axis(ax)
    y = np.arange(len(association))
    ax.barh(y, association, color=[TEAL if value >= 0 else BLUE for value in association], height=.66)
    ax.set_yticks(y, [labels[name] for name in association.index])
    ax.set(xlim=(-.28, .9), xlabel='Spearman rank correlation')
    ax.axvline(0, color=NAVY, alpha=.6, linewidth=.9)
    ax.grid(axis='x', color=GRID, alpha=.7, linewidth=.75)
    ax.grid(axis='y', visible=False)
    for pos, correlation in zip(y, association):
        offset = .017 if correlation >= 0 else -.017
        ax.text(correlation + offset, pos, f'{correlation:+.2f}', color=NAVY, va='center',
                ha='left' if correlation >= 0 else 'right', fontsize=9)
    write(fig, folder, 'eda_features.png')


def plot_benchmark(metrics, folder):
    labels = {'median': 'Median price', 'ridge': 'Ridge on log price', 'spatial_knn': 'Spatial k-NN only',
              'catboost_raw': 'CatBoost · raw features', 'catboost_engineered': 'CatBoost · engineered features',
              'catboost_spatial': 'CatBoost · engineered + geospatial',
              'catboost_spatial_tuned': 'CatBoost · geospatial, tuned on validation'}
    fig, ax = plt.subplots(figsize=(10.5, 4.65))
    fig.subplots_adjust(left=.37, right=.94, bottom=.16, top=.79)
    headline(fig, 'Seven models, one chronological holdout',
             'Mean absolute percentage error  |  lower is better  |  teal marks the candidate chosen on validation')
    style_axis(ax)
    names = list(reversed(metrics))
    values = [metrics[name]['mape_pct'] for name in names]
    positions = np.arange(len(values))
    ax.barh(positions, values, height=.65, color=[TEAL if name == CANDIDATE else BLUE for name in names])
    ax.set_yticks(positions, [labels[name] for name in names])
    ax.set(xlim=(0, max(values) * 1.18), xlabel='Holdout MAPE (%)')
    ax.grid(axis='x', color=GRID, alpha=.7, linewidth=.75)
    ax.grid(axis='y', visible=False)
    for position, value in zip(positions, values):
        ax.text(value + max(values) * .025, position, f'{value:.2f}%', va='center', color=NAVY, fontsize=9)
    write(fig, folder, 'benchmark.png')


def plot_errors(holdout, predictions, slices, folder):
    fig, panels = plt.subplots(1, 2, figsize=(10.8, 4.7))
    fig.subplots_adjust(left=.09, right=.97, bottom=.20, top=.77, wspace=.41)
    headline(fig, 'Where does the selected model miss?',
             'Frozen holdout  |  tuned spatial CatBoost versus engineered CatBoost without target-derived geography')
    for ax in panels:
        style_axis(ax)
    actual, predicted = holdout['price'], predictions[CANDIDATE]
    density = panels[0].hexbin(actual, predicted, gridsize=29, xscale='log', yscale='log',
                               mincnt=3, cmap='viridis', norm=LogNorm())
    lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
    panels[0].plot([lo, hi], [lo, hi], linestyle='--', color=NAVY, linewidth=1, label='Perfect estimate')
    panels[0].set(xlabel='Actual sale price', ylabel='Predicted sale price', title='Actual and predicted price')
    panels[0].set_xticks([100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000])
    panels[0].set_yticks([100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000])
    panels[0].xaxis.set_major_formatter(FuncFormatter(money))
    panels[0].yaxis.set_major_formatter(FuncFormatter(money))
    panels[0].legend(frameon=False, fontsize=8, loc='upper left')
    fig.colorbar(density, ax=panels[0], pad=.025, label='Transactions')

    bands = slices[slices['grouping'].eq('price_band')].pivot(index='slice', columns='model', values='mape_pct')
    order = [label for label in ('Lower quarter', 'Middle half', 'Upper quarter') if label in bands.index]
    bands = bands.loc[order]
    x = np.arange(len(bands))
    width = .34
    bars_a = panels[1].bar(x - width / 2, bands['catboost_engineered'], width, label='Engineered', color=BLUE)
    bars_b = panels[1].bar(x + width / 2, bands[CANDIDATE], width, label='Tuned spatial', color=TEAL)
    for bars in (bars_a, bars_b):
        panels[1].bar_label(bars, fmt='%.1f', fontsize=8, padding=3, color=NAVY)
    totals = slices[slices['grouping'].eq('price_band') & slices['model'].eq(CANDIDATE)].set_index('slice')['rows']
    panels[1].set_xticks(x, [f'{label}\n(n={totals[label]:,})' for label in order])
    panels[1].set(title='Error across price bands', ylabel='MAPE (%)', ylim=(0, bands.to_numpy().max() * 1.3))
    panels[1].legend(frameon=False, fontsize=8, loc='upper left')
    write(fig, folder, 'errors.png')


def plot_results(development, holdout, predictions, metrics, slices, folder):
    folder.mkdir(parents=True, exist_ok=True)
    settings = {'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': NAVY,
                'axes.labelcolor': MUTED, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
                'axes.titlecolor': NAVY, 'axes.titlepad': 10}
    with plt.rc_context(settings):
        plot_overview(development, folder)
        plot_geography(development, folder)
        plot_features(development, folder)
        plot_benchmark(metrics, folder)
        plot_errors(holdout, predictions, slices, folder)
