# Predicting House Prices with Regression: From Missing Data to Model Comparisson

Kaggle's classic *House Prices: Advanced Regression Techniques* competition, tackled end-to-end: careful handling of ~1,450 missing values across 19 columns, exploratory analysis of six overlapping "stories" in the data (size, quality, age, location, amenities, sale context), multicollinearity diagnosis with VIF, and a five-model comparison from a plain linear baseline through to XGBoost, including a deep dive on statistical artifacts.

## The question

Can a house's sale price be predicted from its physical and locational characteristics alone — and which modeling approach handles this ~80-feature, partially messy dataset best?

## Dataset

[House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Kaggle competition): 1,460 training houses and 1,459 test houses from Ames, Iowa, with 79 explanatory features covering size, quality, age, location, and amenities. `SalePrice` is the target.

**Raw data isn't included in this repository** (per Kaggle's competition terms) — download `train.csv`, `test.csv`, and `data_description.txt` directly from the [competition's Data tab](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) after accepting the rules.

## Methodology

### 1. Missing data: documented vs undocumented abscence

Nearly every missing-value column in this dataset falls into one of two categories, and treating them the same way is a common mistake:

- **Documented "doesn't apply" (`NA` has explicit meaning in `data_description.txt`)**: e.g, `PoolQC` NA means "no pool," `GarageType` NA means "no garage." These were filled with `'NA'` (categorical) or `0` (numeric), turning absence into a valid category rather than treating it as missing data.
- **Undocumented, genuinely missing data**: e.g. `LotFrontage` and `Electrical` have no documented NA meaning, and no real-world reason to be zero. `LotFrontage` was imputed using the **median frontage within each house's own neighborhood** (lots cluster geographically), rather than a single global median. `Electrical`'s one missing value was filled with the column's mode.
- **A special case: `GarageYrBlt`.** Documented as "no garage" when missing, but filling with `0` would create a nonsensical "year 0" that distorts a numeric column far more than a missing indicator would help. Filled with the house's own `YearBuilt` instead, after confirming that no garage silently lacked a year for any other reason ([`GarageYrBlt` != `YearBuilt`] = 0).

### 2. Exploratory analysis

`SalePrice` is right-skewed, motivating a `log1p` transform used throughout modeling:

![SalePrice distribution](figures/saleprice_distribution.png)
![Log-transformed SalePrice distribution](figures/saleprice_log_distribution.png)

`OverallQual` and `GrLivArea` are the two strongest visible single predictors:

![OverallQual vs SalePrice](figures/overallqual_boxplot.png)
![GrLivArea vs SalePrice](figures/grlivarea_vs_price.png)

Neighborhood location shows a wide, distinct spread — some neighborhoods carry a persistent price premium regardless of individual house quality:

![SalePrice by Neighborhood](figures/neighborhood_boxplot.png)

**A notable finding:** `OverallQual` correlates strongly with `SalePrice` (r = 0.79), however `OverallCond` barely correlates at all (r = -0.08), and is mildly *negative*. Cross-checking `OverallCond`'s value counts showed it's heavily concentrated around 5–6 with almost no houses rated at the extremes, meaning it has too little variance in this dataset to explain much of anything, regardless of any true underlying relationship with price.

### 3. Multicollinearity check (VIF)

Before fitting linear models, Variance Inflation Factor (VIF) was computed across the numeric feature set. `GarageCars` and `GarageArea` came back as the two highest (5.31 and 4.99, respectively) — both describing the same underlying "garage size" concept. `GarageArea` was dropped, keeping `GarageCars` (marginally stronger correlation with `SalePrice`, more directly interpretable). One consistent feature set was used across all five models, including the tree-based ones (which don't strictly require this step), to keep the model comparison fair and the pipeline simple.

`YearBuilt` and an engineered `HouseAge` (`YrSold − YearBuilt`) were confirmed perfectly collinear (r = -1.00, by construction). Only `HouseAge` was used going forward.

![Correlation heatmap](figures/correlation_heatmap.png)

### 4. Encoding

- **Ordinal columns** (`ExterQual`, `KitchenQual`, `BsmtExposure`, `Functional`, `GarageFinish`, and others sharing a genuine Poor→Excellent-style scale) were mapped to integers preserving their real order.
- **Nominal columns** (`Neighborhood`, `MSZoning`, `SaleType`, and others with no inherent order) were one-hot encoded.
- Both steps were wrapped in a single `ColumnTransformer`/`Pipeline`, ensuring identical, leak-free preprocessing is applied to cross-validation folds, the held-out test set, and any future data.

## Modeling and Results

Five models were compared using 5-fold cross-validation, scored on RMSE of `log1p(SalePrice)` (matching the competition's own RMSLE metric):

![Model comparison](figures/model_comparison.png)

| Model | RMSE | Std |
|---|---|---|
| Linear (baseline) | 0.1542 | 0.0258 |
| Ridge | 0.1421 | 0.0237 |
| Lasso | 0.1355 | 0.0265 |
| Random Forest | 0.1420 | 0.0095 |
| **XGBoost** | **0.1222** | **0.0105** |

**Best Performing Models' Coefficients**

![Lasso Coefficients](outputs/lasso_nonzero_features.csv)
![RandomForest Coefficients](outputs/RandomForest_Features.csv)
![XGBoost Coefficients](outputs/)

**Regularization helped, as predicted by the VIF findings**: both Ridge and Lasso outperformed the unregularized baseline, consistent with the multicollinearity identified earlier. **Lasso outperformed Ridge** (0.1355 vs. 0.1421), zeroing out 156 of 250 coefficients (62%) — a strong evidence that a large share of the one-hot encoded feature space was low-information, and Lasso's ability to eliminate features entirely (rather than just shrink them, like Ridge) gave it a real edge here.

**No single model wins on every metric.**: XGBoost achieved the best mean RMSE by a clear margin, but Random Forest's cross-fold standard deviation (0.0095) was less than half that of any linear model — meaningfully more consistent predictions across different subsets of the data, even though its mean RMSE roughly tied Ridge's. The right choice between "best average accuracy" (XGBoost) and "most consistent" (Random Forest) depends on what a use case actually prioritizes.

### Finding: rare categories can dominate a linear model's coefficients

Investigating Lasso's largest-magnitude coefficients turned up a real pitfall, not a genuine insight:

| Feature | Coefficient | Houses in category |
|---|---|---|
| `RoofMatl_ClyTile` | -0.87 | **1** |
| `MSZoning_C (all)` | -0.28 | **10** |
| `Condition2_PosN` | -0.18 | **2** |

These three coefficients are 3–8x larger in magnitude than any other feature in the model. Despite this, all belong to categories with almost no supporting data. Plotting coefficient magnitude against category sample size across all 94 nonzero coefficients confirms the pattern clearly:

![Coefficient magnitude vs sample size](figures/coef_magnitude_vs_sample_size.png)

With a sample size of one, `RoofMatl_ClyTile`'s coefficient reflects that single house's price, not a generalizable relationship between roofing material and value — a known failure mode when combining one-hot encoding with L1 regularization, where rare categories receive too little data to properly constrain their coefficient. The standard remedy (grouping rare categories into an "Other" bucket before encoding) was deliberately not applied here, in order to preserve this exact finding for demonstration — a good next step for a production version of this pipeline.

**Tree-based models were noticeably more resistant to this same issue.**: In both Random Forest and XGBoost, `RoofMatl_ClyTile` and `Condition2_PosN` ranked near the very bottom of feature importance (rank 149 and 177 of 250, and 233 and 249 respectively) — consistent with tree splits requiring a minimum number of supporting observations, unlike linear coefficients. `MSZoning_C (all)` (n=10) showed mild relevance in both tree models (rank ~25–28), suggesting even tree-based models aren't fully immune to small samples, just far more resistant than Lasso.

Random Forest concentrated over half its total feature importance (55%) in `OverallQual` alone. XGBoost spread importance more evenly across several correlated quality-adjacent features (`ExterQual`, `GarageFinish`, `OverallQual`, `KitchenQual`) — likely a result of its sequential, residual-correcting structure finding smaller pockets of remaining signal in each additional quality-related feature, once earlier trees had already captured `OverallQual`'s dominant effect.

## Kaggle submission

- **Cross-validation RMSE (train.csv only):** 0.1222
- **Public leaderboard score (test.csv, unseen data):** 0.14016 (top ~61% of ~3,400 entries)

The gap between CV and leaderboard score is expected: CV is estimated entirely from training data, while the leaderboard evaluates genuinely unseen houses, and Kaggle's public leaderboard itself reflects only a partial slice of the full test set. A leaderboard score close to, but somewhat higher than, the CV estimate is a healthy sign — a perfect match would be more suspicious of leakage than reassuring.

*(Note: a number of leaderboard entries show a score of exactly 0.00000 and some very close to it. On this long-public, "Getting Started" competition, this reflects looking up known values from the original public Ames Housing dataset rather than genuine modeling, not a benchmark worth comparing against.)*

## Tech stack

- pandas, numpy — data wrangling
- scikit-learn — `Pipeline`, `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `Ridge`, `Lasso`, `RandomForestRegressor`, cross-validation
- statsmodels — VIF calculation
- xgboost — `XGBRegressor`
- matplotlib, seaborn — visualization

## Getting started

```bash
git clone https://github.com/<your-username>/house-prices-regression.git
cd house-prices-regression
pip install -r requirements.txt
```

Download `train.csv`, `test.csv`, and `data_description.txt` from the [competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) into the project root, then run:

```bash
jupyter notebook notebooks/house_prices_regression.ipynb
```

## Project structure

```
house-prices-regression/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── house_prices_regression.ipynb
├── figures/
│   ├── saleprice_distribution.png
│   ├── saleprice_log_distribution.png
│   ├── grlivarea_vs_price.png
│   ├── overallqual_boxplot.png
│   ├── houseage_vs_price.png
│   ├── neighborhood_boxplot.png
│   ├── neighborhood_by_qual.png
│   ├── neighborhood_by_cond.png
│   ├── correlation_heatmap.png
│   ├── model_comparison.png
│   └── coef_magnitude_vs_sample_size.png
└── outputs/
    ├── lasso_nonzero_coefficients.xlsx
    ├── RandomForest_Features.csv
    ├── XGBoost_Features.csv
    └── submission.csv
```

## License

MIT
