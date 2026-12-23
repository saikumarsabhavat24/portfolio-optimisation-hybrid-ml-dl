# Viva practice · Portfolio Optimisation Using Hybrid ML/DL Stock Selection

Use the answers as prompts. For each topic, try to explain one example on the dashboard and point to the function that calculates it.

## A short opening

This study separates stock selection from capital allocation. Three models score twelve NSE stocks, and the ten highest-ranked names enter both optimisers. NSGA-III gives a range of trade-offs. Markowitz provides a maximum-Sharpe benchmark. In the later test period the NSGA-III compromise had lower volatility and a lower return. The hybrid classifier fell short of a simple baseline, so the experiment does not demonstrate reliable forecasting skill.

## Python, Pandas and NumPy

**1. Why use Python for this project?**

Python has libraries for tables, numerical work, machine learning, optimisation and visualisation. This lets the same functions serve a terminal experiment and an interactive dashboard.

**2. What is a function?**

A function groups steps that perform a specific task. For example, `daily_returns(prices)` takes a price table and returns a table of daily percentage changes.

**3. Why divide the code into modules?**

A module is a Python file that other files can import. Keeping the data, models and optimisers in separate modules makes each part easier to read and test.

**4. What is the difference between a list and a dictionary?**

A list stores items in order, such as the twelve ticker symbols. A dictionary associates names with values. The model results dictionary has keys such as `scores` and `metrics`.

**5. What is a Pandas DataFrame?**

A table with labelled rows and columns. In the price table, dates label rows and stock symbols label columns.

**6. What is a Series?**

A one-dimensional sequence with an index. Selecting the TCS.NS column gives a Series of prices indexed by date.

**7. How do loc and iloc differ?**

`loc` selects by label, such as a date. `iloc` selects by position. For example, `prices.iloc[-1]` gives the last row.

**8. Why use NumPy arrays?**

They are efficient for calculations on many numbers. The optimiser can calculate the expected return of every candidate portfolio in one matrix multiplication.

**9. What does vectorisation mean?**

It means asking an array library to apply a calculation to many values at once. Squaring the whole weights array and summing each row gives every portfolio's concentration.

**10. Why keep a date index?**

The index makes time order explicit. It also lets the study align prices, identify target dates and separate training from the later evaluation periods.

## Data, returns and statistics

**11. Where do the market observations come from?**

The program requests Yahoo Finance daily adjusted closes through yfinance. The default download covers January 2021 through December 2025 for twelve NSE companies.

**12. Why use adjusted closing prices?**

Splits and dividends can change raw prices for reasons unrelated to a market gain or loss. Adjusted closes account for corporate actions according to the provider's adjustment method.

**13. What happens when prices are missing?**

The program removes invalid prices and keeps only dates with a valid observation for every candidate. This avoids filling gaps using future information. One cost is that adjacent remaining dates may span multiple sessions.

**14. How do you calculate a daily simple return?**

Divide today's adjusted price by the previous adjusted price and subtract one. A rise from 100 to 103 gives 0.03, or 3%.

**15. How do you distinguish the offline example from real market data?**

The offline file has fictional DEMO symbols, a synthetic filename and a visible dashboard warning. It uses random simulated changes and generic weekdays. The research results come from a separate Yahoo run.

**16. What does mean return measure?**

It is the sum of returns divided by their count. It describes the average change over the observed period. The future may have a different average.

**17. What is standard deviation?**

It measures how widely values vary around their mean. The project uses the sample standard deviation of daily returns as a measure of volatility.

**18. What is covariance?**

Covariance measures how two variables move together around their own means. Positive covariance means their deviations tend to have the same sign. Its size depends on their scales.

**19. What is correlation?**

Correlation divides covariance by the two standard deviations. Values fall between −1 and 1 when both series have variation. Zero correlation only rules out a linear relationship.

**20. Why can combining risky stocks lower risk?**

If they move differently, a loss in one stock may coincide with a smaller loss or a gain in another. Portfolio variance includes these relationships through covariance.

**21. What is skewness?**

It measures asymmetry. Negative skewness can indicate a longer left tail, meaning unusually large losses are an important part of the distribution.

**22. What is excess kurtosis?**

It is ordinary kurtosis minus three. A normal distribution has excess kurtosis zero. Large positive values often indicate that extreme observations matter more than under a normal model.

**23. What is the Jarque–Bera test checking?**

It checks whether sample skewness and kurtosis are consistent with a normal distribution. The null hypothesis is that the observations come from a normal distribution.

**24. What is the Jarque–Bera formula?**

Using sample size n, skewness S and ordinary kurtosis K, the statistic is `n/6 × (S² + (K − 3)²/4)`. A larger mismatch generally produces a larger statistic. The code relies on SciPy for the test.

**25. What is a p-value?**

Assuming the null hypothesis and the test assumptions hold, it is the probability of obtaining a statistic at least as extreme as the observed one. It does not give the probability that the null is true.

**26. How is the 5% decision made?**

Reject normality when the p-value is below 0.05. Otherwise there is insufficient evidence to reject it. That second outcome does not prove normality.

**27. What happened in this study's normality tests?**

All twelve stocks rejected normality, including all ten selected names. This was computed separately for every stock. Some p-values were too small for the software to store as a positive number.

**28. What limits the normality conclusion?**

The usual Jarque–Bera reference distribution is a large-sample approximation. The sample has 1,235 returns per stock. Volatility clustering and multiple individual tests also deserve caution.

## Indicators and time order

**29. What is a lagged return?**

A lag is a past value moved forward to the current row. Lag 1 at today's row contains yesterday's return. It lets a model examine recent movements.

**30. How does a simple moving average work?**

SMA 5 is the arithmetic mean of the latest five closing prices. As each new close arrives, the oldest one leaves the window.

**31. How is an exponential moving average different?**

An EMA puts greater weight on more recent prices. It responds to a new change more quickly than a long, equally weighted average.

**32. What is RSI?**

The Relative Strength Index compares recent gains with recent losses. Here it uses simple 14-day averages and ranges from 0 to 100. A completely flat window is assigned 50.

**33. How is MACD calculated here?**

Subtract the 26-period EMA from the 12-period EMA. A positive value means the faster average is above the slower one. The model divides the difference by price to compare stocks.

**34. How does momentum differ from rolling volatility?**

Ten-day momentum measures the direction and size of a ten-session price change. Twenty-day rolling volatility measures how variable the last twenty daily returns were.

**35. Why do the first feature rows contain missing values?**

A trailing indicator needs enough earlier observations. Twenty returns need twenty-one prices. The training code drops warm-up rows and then constructs complete ten-row windows.

**36. What is future-data leakage?**

Leakage occurs when a prediction uses information that would have been unavailable at prediction time. Examples include backfilling an earlier price from the future and fitting a scaler on the whole dataset.

**37. Why avoid a random train/test split?**

Random splitting can put future observations in training and earlier ones in testing. The project splits by shared dates so each test outcome occurs after the training outcomes.

## Machine learning and deep learning

**38. What is the target variable?**

The target equals one when tomorrow's adjusted close exceeds today's and zero otherwise. The future close is only used to label an example whose outcome is known.

**39. Why pool examples from several stocks?**

Pooling provides more examples for one model. Dividing price indicators by current price or an average makes scales more comparable. Pooling also assumes some relationships are shared across companies.

**40. What is a decision tree?**

A decision tree repeatedly splits observations into groups using simple conditions. A leaf can estimate the proportion of training examples in that group that went up.

**41. How does Random Forest work?**

It trains many trees on resampled examples and random subsets of features. Averaging their probability estimates reduces dependence on the decisions of any one tree.

**42. What does Gradient Boosting do?**

It builds small trees sequentially. Each tree tries to improve the predictions made so far by reducing the current loss. A learning rate limits each new tree's contribution.

**43. What is overfitting?**

A model overfits when it learns details of the training sample that fail to generalise. Limited tree depth, a small network and evaluation on later dates help detect or reduce this problem.

**44. What is a neural network?**

A network uses connected mathematical units with adjustable weights. During training it changes those weights to reduce prediction error.

**45. What is an LSTM?**

Long Short-Term Memory is a recurrent neural network layer. It carries information from earlier steps in a sequence and learns which parts to keep, update or expose.

**46. What do the LSTM gates do?**

The forget gate regulates retained memory, the input gate regulates what is added and the output gate regulates what the layer exposes to the next step.

**47. What does one LSTM input look like?**

One example contains ten successive days for one company and eleven features per day. The shape of a batch is number of examples × 10 × 11. A sequence never joins two companies.

**48. Why standardise inputs?**

Features such as RSI and daily returns have very different scales. Subtracting a training mean and dividing by a training standard deviation helps the network optimise its weights.

**49. What is an epoch and what is a batch?**

An epoch is one pass through the training examples. A batch is a smaller group used for one update. The default network trains for five epochs with batches of 64 examples.

**50. Why use sigmoid and binary cross-entropy?**

Sigmoid produces a score between zero and one. Binary cross-entropy penalises assigning a low probability to the correct binary outcome. Confident wrong predictions incur a large penalty.

**51. What are accuracy, precision and recall?**

Accuracy is the fraction of all correct classifications. Precision is the fraction of predicted up days that really rose. Recall is the fraction of actual up days the model identified.

**52. What is F1?**

F1 is the harmonic mean of precision and recall. If either is low, F1 falls. It is useful when both missed up days and false up predictions matter.

**53. Why report error rate and Brier error?**

Error rate counts wrong classifications after applying the threshold. Brier error is the mean squared difference between a predicted probability and the zero-or-one outcome. It also measures how far a probability was from the outcome.

**54. What does ROC-AUC mean?**

It measures how often a randomly chosen positive example ranks above a randomly chosen negative one, with half credit for a tie. A score of 0.5 corresponds to chance ranking. Both classes must occur for AUC to be defined.

**55. Why use a constant baseline?**

It tells us what a simple rule can achieve without any features. The training up-day frequency exceeded half, so the baseline predicted up every day. It achieved 50.67% accuracy compared with 49.09% for the hybrid.

**56. How are stocks selected?**

Average each stock's Random Forest, Gradient Boosting and LSTM up-day scores at the selection date. Sort the averages from highest to lowest and take ten. In the saved study LT.NS and SBIN.NS fell below the cutoff.

**57. Why use twelve candidates for a ten-asset project?**

Twelve candidates allow two to be excluded. The optimisers still receive exactly ten weight variables. Starting with exactly ten means every stock qualifies and the ranking only changes their order.

## Portfolio construction and evaluation

**58. What is a portfolio weight?**

A weight is the share of capital assigned to a stock. A 0.15 weight means 15 out of every 100 units of capital. The weights must add to one.

**59. How do you calculate expected portfolio return?**

Multiply each stock's expected return by its portfolio weight and add the products. Here the annual estimate uses historical daily means multiplied by 252.

**60. How do you calculate volatility?**

For estimated risk, take the square root of the weights multiplied through the annual covariance matrix, written as `sqrt(wᵀCw)`. During testing, take the standard deviation of daily portfolio returns and multiply by the square root of 252.

**61. What is the Sharpe ratio?**

It is annual return above the assumed risk-free rate divided by annual volatility. A positive investment return can still give a negative Sharpe when it falls below the assumed risk-free rate.

**62. Why is 5% used in two places?**

The 5% Jarque–Bera level is a testing threshold. The 5% annual risk-free rate is a separate, configurable example assumption. They do different jobs.

**63. How do you measure concentration?**

Add the squared portfolio weights. This is the Herfindahl–Hirschman Index. Large positions increase the sum. The reported diversification score is one minus this index.

**64. What is Markowitz optimisation?**

It uses expected asset returns, variances and covariances to make a risk-return decision. This implementation finds the feasible portfolio with the highest estimated Sharpe ratio.

**65. What is NSGA-III?**

It is the third Non-dominated Sorting Genetic Algorithm. It evolves candidate solutions through selection, crossover and mutation. Reference directions help spread the solutions across different objective trade-offs.

**66. What are the four objectives?**

Reduce volatility, increase expected return, increase Sharpe and reduce concentration. The program negates return and Sharpe because pymoo treats all objectives as quantities to minimise.

**67. What does Pareto dominance mean?**

Portfolio A dominates B when A is at least as good on every objective and strictly better on at least one. A non-dominated point has no such competitor in the set being compared.

**68. Why can a point look inferior on a two-dimensional chart and still survive?**

The chart axes show return and volatility. The search also considers Sharpe and concentration. A portfolio may compensate for a lower return with substantially better diversification.

**69. How are the constraints enforced?**

The NSGA-III repair step makes weights non-negative and normalises them. Any excess above 57% is shared by the other nine stocks. Markowitz uses explicit bounds and a sum-to-one constraint. Both outputs are checked.

**70. Why were there 56 portfolios instead of 24?**

Five partitions for four objectives give 56 reference directions and a population of 56. In this run all 56 final portfolios were distinct and non-dominated. The program computes this count. Another run or configuration could produce fewer.

**71. How is one compromise selected?**

Scale each objective from best to worst across the frontier. Choose the portfolio closest to the ideal point where every scaled objective is zero. The test period never decides which point to use.

**72. What is maximum drawdown?**

It is the largest percentage fall from an earlier peak. If wealth rises to 120 and falls to 90, the drawdown is 90 divided by 120 minus one, or −25%.

**73. How did you calculate the volatility reduction?**

Subtract NSGA-III volatility from Markowitz volatility, divide by Markowitz volatility and multiply by 100. Using the full-precision test figures gives 9.36%. The difference in volatility levels is about 1.15 percentage points.

**74. Which method was better?**

The answer depends on the goal. The NSGA-III compromise had lower volatility and more dispersed weights. Markowitz had a higher return, a higher Sharpe and a shallower maximum drawdown. No method led on every measure.

**75. Why are total and annualised returns different?**

Total return compounds the actual daily gains and losses. Annualised arithmetic return multiplies the average daily return by 252. Compounding and the number of observed days make the two values differ.

## Implementation and defence

**76. Why wait one close before starting the backtest?**

The signal uses the selection day's closing price. Waiting until the next close avoids assuming an order could be filled at a price already needed to calculate the signal. The first credited return starts after that trade.

**77. Does a good portfolio return prove the classifier works?**

No. The portfolio may benefit from general market movements or its allocation. A controlled experiment would repeat the same allocator on screened, random and unscreened universes over many periods.

**78. What tests would you show an examiner?**

Show the known equal-weight solution for identical independent assets, the test that changes future prices without changing weights, and the normality test examples that produce both possible decisions.

**79. What happens if Yahoo Finance fails during a demo?**

Use a previously downloaded CSV with `python run_study.py --cached` or switch to the labelled synthetic dataset. Explain which source is active. The saved real-study summaries are available separately in `reports/`.

**80. What would you change in a second version?**

Use a forecast horizon closer to the holding period, repeat the experiment over multiple dates, measure turnover and trading costs, and compare with equal weights and an unscreened universe.

## Five-minute demonstration

| Time | What to show | Point to explain |
| --- | --- | --- |
| 0–1 min | Project Overview and Stock Data | Identify the dates, price source and ten-stock requirement. |
| 1–2 min | Jarque-Bera Test and Technical Indicators | Interpret a p-value and show how a trailing average is formed. |
| 2–3 min | ML Predictions, DL Predictions and Stock Selection | Explain the time split, baseline and two excluded candidates. |
| 3–4 min | NSGA-III Optimisation and Pareto Frontier | Explain the cap, four objectives and selected star. |
| 4–5 min | Markowitz Comparison and Final Results | Compare wealth, drawdown and volatility. Download the CSV and state one limitation. |

For a short demonstration, run the study before presenting. Use the saved results to explain the method and retrain live only if time allows.
