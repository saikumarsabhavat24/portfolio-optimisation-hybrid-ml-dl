# Portfolio Optimisation Using Hybrid ML/DL Stock Selection

A Python study of two decisions in investing. Which ten stocks should enter a portfolio, and how should the capital be divided between them?

**[Open the live Streamlit dashboard](https://portfolio-optimisation-hybrid-ml-dl-mwgd7dymywbbv5hufumsr3.streamlit.app/)**

The live demo starts with fictional sample data. To use the NSE stocks, open **Stock Data**, select **Yahoo Finance** and click **Load prices**. Then train the models under **ML Predictions** and run both optimisers under **NSGA-III Optimisation**.

[Run the app locally](#installation) · [Read the results](#results) · [Work through the notebook](notebooks/walkthrough.ipynb) · [Practise for the viva](INTERVIEW.md)

![Streamlit overview of the completed NSE experiment](reports/overview.png)

## Abstract

This project ranks twelve liquid Indian equities using Random Forest, Gradient Boosting and a small LSTM. Both NSGA-III and a maximum-Sharpe Markowitz optimiser allocate capital across the same ten highest-ranked stocks. A later test period measures what happened after the allocations were chosen.

In the saved 2021–2025 study, the NSGA-III compromise reduced annualised volatility by **9.36% relative to Markowitz**. It earned a lower total return and had a slightly deeper drawdown. The combined classifier achieved 49.09% accuracy against 50.67% for a constant baseline. These results support a discussion of trade-offs. They provide little evidence of useful next-day forecasting skill.

## Introduction

An investor can buy several stocks and still take a large risk if most of the money goes into two companies or if their prices move together. Return forecasts are also noisy. This study separates the decision about which companies enter the portfolio from the decision about how much to allocate to each one.

## Problem statement

Can a multi-objective allocation reduce realised volatility and concentration relative to a conventional maximum-Sharpe allocation on a common, model-selected universe? What return and drawdown accompany that choice? A separate prediction test measures the quality of the stock signals.

## Objectives

- Build an auditable path from adjusted closes to aligned daily returns, statistical tests and features.
- Evaluate two tree models and a recurrent network against a simple baseline.
- Rank candidates without looking at future portfolio returns.
- Estimate a four-objective Pareto set, choose one compromise and compare it with Markowitz.
- Make assumptions, weights, forecasts and CSV reports accessible in Streamlit.

## Existing system

The classical mean-variance approach models expected return using historical averages and risk using covariance. A maximum-Sharpe portfolio chooses one combination with the highest estimated excess return per unit of volatility. Small changes in estimated means can lead to concentrated allocations. Equal weighting is another common baseline, though it ignores differences in risk and expected return.

## Proposed system

Three classifiers give each candidate a score between zero and one. Their mean determines the top ten. A common set of historical estimates feeds both optimisers. NSGA-III searches for trade-offs across risk, return, Sharpe and concentration. A fixed rule chooses one portfolio before the performance test. This comparison isolates allocation conditional on the same screening step. It cannot establish whether the screening step itself improves returns.

## Technologies used

| Component | Tools and purpose |
| --- | --- |
| Data | Python 3.12, yfinance, Pandas and NumPy for downloads, dates, tables and arrays |
| Statistics | SciPy for Jarque–Bera and numerical optimisation |
| ML | scikit-learn for tree classifiers, scaling and metrics |
| DL | TensorFlow and Keras for one LSTM layer and a sigmoid output |
| Allocation | pymoo for NSGA-III and SciPy SLSQP for maximum Sharpe |
| Interface | Streamlit and Plotly for controls, interactive charts and CSV exports |
| Verification | pytest, Streamlit AppTest and an optional Jupyter walkthrough |

## System architecture

```mermaid
flowchart TD
    A[Yahoo adjusted closes or fictional sample] --> B[Clean and align dates]
    B --> C[Returns and descriptive analysis]
    B --> D[Trailing indicators]
    D --> E[Train and test three classifiers]
    E --> F[Rank candidates and select ten]
    F --> G[Estimate mean and covariance through selection]
    G --> H[NSGA-III and compromise rule]
    G --> I[Markowitz maximum Sharpe]
    H --> J[Evaluate on later returns]
    I --> J
    C --> K[Streamlit and CSV reports]
    J --> K
```

## Installation

Use 64-bit Python 3.12. The tested environment was Linux x86-64 with CPU TensorFlow. Internet access is needed for package installation. A GPU is optional.

Open a terminal in the extracted project directory. On Linux or macOS run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If activation is restricted, use the virtual environment's Python directly, for example `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. TensorFlow is the largest dependency. Check that a wheel exists for your platform before changing versions.

## Execution instructions

### Start with the dashboard

```bash
python -m streamlit run app.py
```

Open the URL printed by Streamlit, usually `http://localhost:8501`. A fresh checkout opens the **fictional sample**. If a command-line study has finished, a new session loads that saved run instead.

1. In **Stock Data**, choose Yahoo Finance or the synthetic sample. Select at least ten distinct symbols and a date range. Press **Load prices**. The source label identifies the active dataset. Download prices and daily returns here.
2. Inspect **Data Analysis**, **Jarque-Bera Test** and **Technical Indicators**. The descriptive pages cover the full selected period.
3. Open **ML Predictions** and click **Train all three models** once. Review both this page and **DL Predictions**. Each CSV contains actual outcomes and predicted probabilities.
4. In **Stock Selection**, check the ranking. With exactly ten candidates all ten qualify, so only the order changes.
5. In **NSGA-III Optimisation**, choose the annual risk-free percentage and click **Run both optimisers**. The default is 5%, entered as 5 in the form.
6. Open **Pareto Frontier** and inspect a point's weights by portfolio number. **Markowitz Comparison** shows the two allocations and holdout paths. **Final Results** summarises the study and exports tables.

Loading a new dataset clears predictions and portfolios. Retraining clears the previous allocation. Interactive work stays in the current browser session. Download CSVs to keep changes or use the command line for a persistent run.

### Reproduce a complete experiment

```bash
# Download daily prices, train models, optimise and save results
python run_study.py

# Repeat with the last downloaded Yahoo CSV, without another request
python run_study.py --cached

# Use only the included synthetic test data
python run_study.py --sample

# Example with user-specified inputs and a decimal rate
python run_study.py --start 2021-01-01 --end 2025-12-31 --rate 0.05 --symbols RELIANCE.NS TCS.NS HDFCBANK.NS INFY.NS ICICIBANK.NS ITC.NS LT.NS SBIN.NS BHARTIARTL.NS HINDUNILVR.NS AXISBANK.NS MARUTI.NS
```

Each successful command replaces the latest local study. Refresh the browser after a command-line run. The cached mode can only read dates and tickers in the local CSV. Check the actual bounds in `outputs/run.json`. The saved example in `reports/` remains unchanged.

| Location | Contents |
| --- | --- |
| `data/raw/yahoo_prices.csv` | Latest command-line Yahoo download with a Date index and one adjusted-close column per stock |
| `data/processed/` | Aligned prices and daily simple returns |
| `data/sample/synthetic_prices.csv` | Offline exercise with fictional DEMO symbols |
| `models/` | Fitted trees, training scaler and LSTM from the latest CLI run |
| `outputs/` | Run settings, daily statistics, test predictions, model metrics, scores, frontier, allocations, wealth, drawdowns and comparison CSVs |
| `reports/` | Small reference tables and actual dashboard screenshots from the saved NSE run |

The repository excludes virtual environments, trained models, downloaded market prices and working outputs. Only load model files you trust. The notebook is optional. Open it in Jupyter or VS Code with the project environment as the kernel. It needs no Yahoo connection.

### Troubleshooting

- If Yahoo returns empty or partial data, verify ticker suffixes, dates and connectivity. A rate limit may require waiting. Use `--cached` if the required CSV exists or `--sample` to test offline. A failed request never silently becomes market data from another source.
- Choose at least 250 common price dates. Extend the interval for stocks with shorter histories. Use stocks trading in one currency on a common calendar.
- If the covariance check fails, remove duplicate or constant series. If the training labels contain only one class, try another period.
- If Streamlit opens the wrong study, check the source badge and `outputs/run.json`. Restart the session after replacing the saved study.

## Dataset details

The default request is for 1 January 2021 through 31 December 2025, inclusive. Yahoo Finance supplies daily **Adj Close** through yfinance with automatic adjustment disabled so the code can explicitly select that field. The download contained 1,236 common price dates and 1,235 daily returns per stock. Yahoo can revise adjusted history after corporate actions. The raw series stay local and are subject to the provider's terms.

| Candidate group | NSE tickers used |
| --- | --- |
| Banks | HDFCBANK.NS, ICICIBANK.NS, SBIN.NS, AXISBANK.NS |
| Technology | TCS.NS, INFY.NS |
| Consumer goods | ITC.NS, HINDUNILVR.NS |
| Other sectors | RELIANCE.NS, LT.NS, BHARTIARTL.NS, MARUTI.NS |

The list is a fixed convenience sample of large, actively traded stocks. There is no historical liquidity ranking. Change `NSE` in `src/data_collection.py`, pass `--symbols`, or type tickers into the dashboard. Twelve candidates allow the selection step to exclude two while keeping exactly ten allocation variables.

The offline file contains twelve simulated series on generic weekdays. A seeded random generator combines a common market move with separate shocks. It does not model the NSE holiday calendar. Regenerate it with `python -m src.data_collection`. Never cite it as market evidence.

## Methodology

### 1. Clean prices and inspect daily returns

Parse dates, keep the last row for duplicate dates, sort, remove invalid prices and keep dates shared by every stock. This avoids filling gaps with future prices. A gap can make the next return cover several sessions. The daily simple return is `price_today / price_yesterday − 1`.

The statistics table reports mean, sample standard deviation, quartiles, skewness and excess kurtosis. A normal distribution has excess kurtosis zero. Covariance keeps the scale of two series, while correlation standardises it. Rolling volatility is the sample standard deviation of the most recent 20 daily returns.

The Jarque–Bera null hypothesis is normality. The statistic compares skewness with zero and ordinary kurtosis with three. SciPy supplies an asymptotic p-value. Reject at **p < 0.05** for each stock. Failure to reject leaves normality uncertain. The p-values are approximate with short samples and serial dependence. The tests are reported individually without a multiple-testing adjustment. These descriptive results do not enter the trading rules.

### 2. Build features without using tomorrow's close

| Indicator | Meaning |
| --- | --- |
| Daily return and lags 1 and 2 | Today's change and the preceding two changes |
| SMA 5, 10 and 20 | Simple averages of the most recent closes |
| EMA 12 | A moving average that gives recent prices greater weight |
| RSI 14 | Share of gains in total absolute moves over 14 days, scaled to 0–100. Flat windows use 50 |
| MACD | EMA 12 minus EMA 26 |
| Momentum 10 | Percentage change across ten sessions |
| Volatility 20 | Standard deviation of the last twenty daily changes |

The model receives price-to-average ratios minus one and MACD divided by price, helping comparisons across different price levels. The target is one when the next adjusted close is higher and zero otherwise. Tomorrow's return is used only to create the label. A ten-row window never crosses a stock boundary.

### 3. Split by time, then train

| Stage | Dates in this study | Information used |
| --- | --- | --- |
| Fit, first 60% | Through 29 Dec 2023 | Training targets through the cutoff, after discarding warm-up rows |
| Classifier test, next 20% | Target dates 1 Jan 2024 – 1 Jan 2025 | 247 dates × 12 stocks = 2,964 predictions per model |
| Selection | Close of 1 Jan 2025 | Rank twelve forecasts and estimate portfolio inputs using data through this close |
| Execution | Close of 2 Jan 2025 | Start with wealth of 1. No return is credited for the execution day |
| Portfolio test, final 20% | 3 Jan – 31 Dec 2025 | 247 subsequent returns, with fixed target weights and daily rebalancing |

The exact cutoffs use integer positions in the aligned dates. The classifiers pool all stocks into a common training table. Random Forest uses 80 depth-limited trees. Gradient Boosting fits 60 shallow trees in sequence. Both see the final row of each window. The LSTM sees ten rows with eleven features, uses 16 units and a sigmoid output, and trains for five epochs with binary cross-entropy. Its standardisation parameters come only from training windows.

Average the three estimated probabilities of an up day. Select the ten highest means. A threshold of 0.50 is used for classification metrics. The baseline predicts the training up-day frequency for every example. Precision, recall and F1 refer to the up class. Error rate is one minus accuracy. Brier error is mean squared probability error. ROC-AUC uses probability ranks and is undefined when the observed test labels contain only one class.

### 4. Estimate return and risk

Both methods use the selected stocks' full history up to selection. Let μ denote the daily mean vector times 252, and C the daily sample covariance matrix times 252. The assumed annual risk-free rate is 5%, a configurable teaching assumption.

| Quantity | Calculation |
| --- | --- |
| Expected annual return | Weighted sum of annual means, `wᵀμ` |
| Annual volatility | Square root of `wᵀCw` |
| Sharpe ratio | (Annual return − annual risk-free rate) / annual volatility |
| Concentration | Sum of squared weights, also called HHI |
| Diversification score | 1 − HHI. Equal weights over ten assets score 0.90 |

### 5. Find the allocations

Both portfolios must invest 100% with each weight between 0% and 57%. Zero is allowed.

**NSGA-III** minimises volatility and concentration while maximising return and Sharpe. The two rewards are negated because pymoo minimises each objective. A repair step normalises non-negative weights and redistributes any excess above the cap. Only one stock can exceed 57% after normalisation. Four objectives with five Das–Dennis partitions generate 56 reference directions. The algorithm runs for 80 generations with seed 42. The code removes duplicate weight vectors and tests dominance across the whole final population.

A portfolio is dominated if another is at least as good on all four objectives and strictly better on one. The surviving sample approximates the Pareto set. To select one compromise, scale each objective from its observed best to worst and minimise Euclidean distance to the ideal zero vector. All four scaled objectives have equal importance. The rule uses no holdout performance.

**Markowitz** uses SciPy's constrained SLSQP solver to maximise the historical Sharpe ratio. It starts at the highest-return feasible corner. If all feasible excess returns are non-positive, comparing the 57%/43% corners suffices. Mixing these corners cannot improve the best non-positive ratio because volatility is convex. A numerical solver can still be sensitive to estimates and tolerances.

### 6. Measure subsequent performance

For each day, sum the ten asset returns multiplied by their fixed weights. Compound these daily returns to get wealth. A drawdown is wealth divided by its previous peak, minus one. Include initial capital when finding peaks. Maximum drawdown is the deepest decline, shown with a negative sign. The comparison assumes fractional holdings, daily rebalancing and zero taxes, fees and slippage.

Annualised arithmetic return is the mean daily return times 252. Total return is compounded over the actual test period. Volatility reduction is measured on unrounded figures using

```text
100 × (Markowitz volatility − NSGA-III volatility) / Markowitz volatility
```

A negative number means NSGA-III was more volatile. A zero benchmark makes the percentage undefined.

## Implementation

Read the program in the same order as the research steps.

| Files | Responsibility |
| --- | --- |
| `src/data_collection.py`, `src/preprocessing.py` | Download, generate the offline exercise, clean and align prices |
| `src/statistical_analysis.py`, `src/feature_engineering.py` | Describe returns, test normality and create dated examples |
| `src/ml_models.py`, `src/dl_models.py`, `src/stock_selection.py` | Fit, evaluate, score and rank |
| `src/nsga3_optimizer.py`, `src/markowitz.py` | Find the two allocations |
| `src/portfolio.py`, `src/evaluation.py` | Separate the estimation period from the backtest and measure performance |
| `app.py`, `src/controls.py`, `src/visualization.py` | Route pages, manage study state and draw charts |
| `run_study.py` | Run and save one full experiment from the terminal |

## Results

These are measured outputs from the [saved Yahoo Finance study](reports/run.json). A fresh download or a different TensorFlow environment can change values and rankings.

### Statistical analysis and selection

All twelve series, including the ten selected stocks, rejected normality at 5% in this run. Some tail probabilities underflowed to zero in floating-point arithmetic. [View the JB statistics and decisions](reports/jarque_bera.csv).

TCS.NS and AXISBANK.NS ranked first and second. LT.NS and SBIN.NS fell below the cutoff. Several scores were close to 0.50. [Inspect the three scores for each stock](reports/scores.csv).

### Classification on later dates

| Model | Accuracy | Precision | Recall | F1 | Error rate | Brier error | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 47.94% | 0.490 | 0.681 | 0.570 | 52.06% | 0.2518 | 0.481 |
| Gradient Boosting | 48.82% | 0.497 | 0.786 | 0.609 | 51.18% | 0.2516 | 0.478 |
| LSTM | 48.82% | 0.496 | 0.690 | 0.578 | 51.18% | 0.2520 | 0.487 |
| Hybrid | 49.09% | 0.498 | 0.768 | 0.604 | 50.91% | 0.2516 | 0.479 |
| Training base rate | 50.67% | 0.507 | 1.000 | 0.673 | 49.33% | 0.2501 | 0.500 |

The baseline predicted an up day every time because the training frequency exceeded 50%. This explains its perfect recall. The hybrid missed the baseline by 1.59 percentage points using unrounded values. Its AUC also fell below 0.50. [Full classification metrics](reports/metrics.csv).

### Holdout portfolio performance

| Measure | NSGA-III compromise | Markowitz |
| --- | ---: | ---: |
| Annualised arithmetic return | 4.90% | 9.17% |
| Annualised volatility | 11.17% | 12.32% |
| Sharpe ratio | −0.009 | 0.338 |
| Maximum drawdown | −8.82% | −8.15% |
| Diversification score | 0.811 | 0.636 |
| Compounded total return | 4.28% | 8.59% |

An initial 100 units grew to 104.28 with NSGA-III and 108.59 with Markowitz. Markowitz placed about 41.2% in BHARTIARTL.NS and 39.8% in ITC.NS. The largest NSGA-III position was 26.4% in ITC.NS. The less concentrated allocation experienced lower day-to-day variation but a deeper peak-to-trough fall.

The search found **56 distinct non-dominated portfolios** in its final population. Portfolio 51 was the compromise. The final count depends partly on population size. It does not measure investment quality. The brief's reference figures of 24 portfolios and roughly 22% lower volatility (1.85% to 1.45%) were comparison points only. This run measured **9.36%** lower annualised volatility. Percentages with different time scales should be converted before comparing levels.

[Expected performance at selection](reports/expected.csv) · [Observed performance](reports/comparison.csv) · [Ten weights](reports/allocation.csv) · [Complete frontier](reports/frontier.csv)

## Screenshots

The opening image shows wealth and the chosen allocation. In the frontier below, colour represents Sharpe and the star marks the selected compromise. The second chart compares the two sets of weights.

![Observed final population and chosen compromise](reports/frontier.png)

![Allocation and performance comparison](reports/comparison.png)

## Testing

Run the offline test suite from the project root.

```bash
python -m pytest -q
```

The tests cover adjusted-price extraction with a simulated Yahoo response, missing or partial data, CSV round trips, date alignment, statistical decisions, trailing features, training all three models, target timing, scores, risk calculations, a known maximum-Sharpe case, portfolio feasibility, dominance and dashboard startup. A perturbation test changes only future prices and checks that the allocation stays fixed. The full Yahoo study and dashboard interactions were also exercised separately. The automated suite does not depend on a live Yahoo response.

## Limitations

- One fixed list of currently known stocks creates possible survivorship and selection biases. There is only one holdout period.
- A single next-day signal screens stocks for a much longer holding period. The model score does not forecast a year of returns. Execution at the following close also means the forecast day itself earns no simulated profit.
- The shared market exposure makes stock-day observations dependent. The classification results are descriptive. There is no significance claim.
- Mean returns are noisy. A 57% cap can still allow large positions. HHI measures weight concentration and cannot capture all sector or correlation risks.
- The choice of reference directions, seed and compromise rule influences the frontier. The evolutionary search offers no guarantee of finding every globally optimal portfolio.
- Daily rebalancing without costs can overstate practical performance. The 5% rate is illustrative. Never use the sample as trading evidence.

## Future scope

Repeat the experiment over rolling training and holding periods. Compare the selected universe with an unscreened or randomly chosen universe and an equal-weight portfolio. Align the forecast horizon with the rebalancing schedule. Include turnover, fees, taxes and a dated risk-free series. Test sensitivity to multiple seeds and limits on sector exposure.

## References

1. Markowitz, H. (1952). [Portfolio Selection](https://doi.org/10.1111/j.1540-6261.1952.tb01525.x). *The Journal of Finance*, 7(1), 77–91.
2. Sharpe, W. F. (1966). [Mutual Fund Performance](https://doi.org/10.1086/294846). *The Journal of Business*, 39(1), 119–138.
3. Jarque, C. M. and Bera, A. K. (1987). [A Test for Normality of Observations and Regression Residuals](https://doi.org/10.2307/1403192). *International Statistical Review*, 55(2), 163–172. See also [SciPy's test and large-sample caveat](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.jarque_bera.html).
4. Hochreiter, S. and Schmidhuber, J. (1997). [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735). *Neural Computation*, 9(8), 1735–1780.
5. Deb, K. and Jain, H. (2014). [An Evolutionary Many-Objective Optimization Algorithm Using Reference-Point-Based Nondominated Sorting Approach, Part I](https://doi.org/10.1109/TEVC.2013.2281535). *IEEE Transactions on Evolutionary Computation*, 18(4), 577–601.
6. [Yahoo Finance](https://finance.yahoo.com/), [yfinance documentation and usage terms](https://ranaroussi.github.io/yfinance/), [pymoo NSGA-III](https://pymoo.org/algorithms/moo/nsga3.html), [scikit-learn ensemble methods](https://scikit-learn.org/stable/modules/ensemble.html), [TensorFlow LSTM](https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM) and [Streamlit](https://docs.streamlit.io/).

The [MIT licence](LICENSE) covers the project code. Market data remain subject to their providers' terms. This project is intended for academic study.
