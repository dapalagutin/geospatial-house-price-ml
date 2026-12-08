# House prices with geographic comparables

Can sale prices of nearby homes improve a model's estimate of a new property's price? This project benchmarks CatBoost and three simpler models on 15,626 labeled transactions from the [ML-1 2026 Kaggle competition](https://www.kaggle.com/competitions/ml-1-2026/overview). It extends a coursework experiment in geographic k-nearest neighbors with forward-in-time feature generation, a frozen evaluation set, and residual analysis.

The fixed CatBoost gained **0.115 percentage points of MAPE** from geographic features on **3,165 later sales**. That is a small observed gain. The 95% paired interval spans −0.290 to +0.064 percentage points, and the higher-capacity configuration favored by validation had slightly worse holdout MAPE than the fixed geographic model.

![Bar chart comparing holdout MAPE for seven configurations](results/charts/benchmark.png)

## Data and exploration

The labeled input combines sale date, price, coordinates and ZIP code with property features such as floor area, age and construction grade. Development prices have a median of **$450,000** and an interquartile range of **$320,000 to $639,000**. Price tends to rise with living area and grade, while nearby sales vary substantially in price per square foot across the map. This motivates modeling structural features and local comparable sales together.

![Development-only distributions, time trend, area relationship and grade summaries](results/charts/eda_overview.png)

- [Geographic aggregates of comparable sale prices](results/charts/eda_geography.png)
- [Spearman associations on development data](results/charts/eda_features.png)
- [Notebook walkthrough](notebooks/01_walkthrough.ipynb)

## Evaluation design

| Window | Transactions | Span |
| --- | ---: | --- |
| Earlier training window | 9,217 | May 2 to November 23, 2015 |
| Validation window | 3,083 | November 24, 2015 to March 8, 2016 |
| Development data for final fitting | 12,369 | May 2, 2015 to March 8, 2016 |
| Frozen holdout | 3,165 | March 9 to May 27, 2016 |

Whole dates stay together at each boundary. An earlier window drops sale records whose property IDs reappear in the subsequent evaluation window. This removed 92 development records at the holdout boundary and a further 69 earlier records during validation. Models use the same held-out rows. The geographic standalone neighbor count and the tuned CatBoost settings are selected on validation.

The comparable-sales feature estimates mean USD per square foot from the nearest 5, 20 and 50 other properties using Haversine distance. In development, each transaction's estimates use only sales dated before its calendar week. Validation and holdout use a fixed reference built from their respective earlier training windows. Candidate retrieval explicitly excludes any sale of the property being estimated. Cold-start rows have missing geographic features, which CatBoost accepts natively.

The three fixed CatBoost variants share the same training settings. The first takes raw attributes with sale day encoded numerically. The second adds age, seasonal indicators, structural ratios and distance to a Seattle reference point. The third adds only the three target-derived geographic estimates to that same feature set. CatBoost and Ridge fit log price. The project computes all reported metrics on the original USD price scale.

## Results on the chronological holdout

| Model | MAPE | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Development median | 40.62% | $216,922 | $362,823 |
| Ridge on log price | 14.50% | $81,280 | $135,848 |
| Geographic k-NN standalone | 17.96% | $96,014 | $160,520 |
| CatBoost, raw attributes | 12.42% | $67,420 | $116,948 |
| CatBoost, engineered features | 12.39% | $67,012 | $114,369 |
| CatBoost, engineered + geographic | **12.28%** | **$65,598** | **$111,173** |
| CatBoost, engineered + geographic, tuned on validation | 12.33% | $66,270 | $118,525 |

The tuned configuration was selected on validation before seeing the holdout. Its holdout MAPE was **16.16% for the lower price band**, **10.76% for the middle band** and **12.11% for the upper band**, with the thresholds fixed from development quartiles. Mean error was about +$8,000 in the lower band and −$63,800 in the upper band. MAPE weights a dollar error more heavily for cheaper homes, so the report includes dollar errors alongside percentages.

![Actual versus predicted prices and MAPE by price band](results/charts/errors.png)

The fixed model's paired ablation interval comes from 2,000 resamples of holdout properties. It summarizes uncertainty in this particular comparison. Price patterns may change across periods or regions, and the interval does not account for all temporal and spatial dependence.

See [full metrics and split metadata](results/metrics.json), [model scores](results/metrics.csv), and [price and ZIP-level error slices](results/error_slices.csv). ZIP summaries include groups with at least 40 held-out sales. All figures use aggregates and all reported scores are from local labeled holdout transactions.

## Reproduce the benchmark

Use Python 3.12. Download the competition archive using your Kaggle account and keep it outside this repository. For the benchmark, only `houses_train.csv` is required. The exact input hash is recorded in [`results/metrics.json`](results/metrics.json).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark.py --data /path/to/houses_train.csv --output results
```

Add the other competition files to reproduce the submission-format predictions locally. The `index` field in the sample records one-based row positions in the test CSV. The code preserves that order separately from property IDs.

```bash
python benchmark.py \
  --data /path/to/houses_train.csv \
  --test /path/to/houses_test.csv \
  --sample-submission /path/to/sample_submission.csv \
  --submission-output .local/submission.csv
```

The predictor trained for this export uses the full labeled file in line with a competition prediction workflow. The test date range overlaps the training dates. The chronological benchmark above is the forward-in-time evaluation.

To run the same benchmark with openly available input, pass the [OpenML `house_sales` ARFF](https://www.openml.org/search?id=42092&sort=runs&type=data) as `--data` and use a separate results directory. This is a separate dataset version and produces separate benchmark results.
