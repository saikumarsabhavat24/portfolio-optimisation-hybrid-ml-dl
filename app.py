"""Start with streamlit run app.py from the project directory."""
import numpy as np
import streamlit as st

from src import visualization as charts
from src.controls import (data_controls, go_to, initialise, next_step,
                          optimise_controls, train_controls)
from src.data_collection import ROOT
from src.evaluation import volatility_reduction
from src.feature_engineering import indicators
from src.preprocessing import daily_returns
from src.statistical_analysis import describe
from src.stock_selection import split_dates

TITLE = "Portfolio Optimisation Using Hybrid ML/DL Stock Selection"
PAGES = {
    "Project Overview": "space_dashboard",
    "Stock Data": "database",
    "Data Analysis": "analytics",
    "Jarque-Bera Test": "science",
    "Technical Indicators": "show_chart",
    "ML Predictions": "account_tree",
    "DL Predictions": "neurology",
    "Stock Selection": "checklist",
    "NSGA-III Optimisation": "tune",
    "Pareto Frontier": "scatter_plot",
    "Markowitz Comparison": "compare_arrows",
    "Final Results": "summarize",
}
st.set_page_config(page_title=TITLE, page_icon=":material/finance:", layout="wide")
st.html(ROOT / ".streamlit/style.css")
initialise()
state = st.session_state
prices = state.prices
settings = state.settings
models = state.training
results = state.portfolios
returns = daily_returns(prices)
train_end, signal = split_dates(prices)
period = f"{prices.index[0]:%d %b %Y} – {prices.index[-1]:%d %b %Y}"


def chart(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def download(table, name):
    prefix = "synthetic" if settings["source"] == "Synthetic sample" else "yahoo"
    st.download_button("Download " + name.replace("_", " ") + " CSV",
                       table.to_csv().encode(), f"{prefix}_{name}.csv", "text/csv",
                       icon=":material/download:", on_click="ignore")


def report(table, name):
    display = table.copy()
    percentages = ["Annual return", "Expected return", "Volatility", "Max drawdown", "Total return",
                   "Accuracy", "Precision", "Recall", "F1", "Error rate"]
    if name == "weights":
        percentages = list(display.columns)
    for column in display:
        if column in percentages:
            display[column] = display[column].map(lambda value: f"{value:.2%}")
    st.dataframe(display, width="stretch")
    download(table, name)


def metrics(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value, border=True)


def percent(value):
    return f"{value:.2f}%" if np.isfinite(value) else "Undefined"


def growth_chart():
    st.subheader("Growth of 100")
    wealth = results["wealth"]
    st.caption(f"Holdout period  ·  {wealth.index[0]:%d %b %Y} – {wealth.index[-1]:%d %b %Y}")
    chart(charts.lines(100 * wealth))


def overview():
    st.write("Rank stocks with two tree models and an LSTM, then compare two ways to allocate capital across the top ten.")
    if results is None:
        next_step()
        with st.container(border=True):
            st.subheader("Candidate price paths")
            st.caption("Each series starts at 100. All dates belong to the current dataset.")
            chart(charts.lines(100 * prices / prices.iloc[0]))
        return
    chosen = results["comparison"].loc["NSGA-III"]
    reduction = volatility_reduction(results["comparison"])
    metrics([("NSGA-III annual return", f"{chosen['Annual return']:.2%}"),
             ("Annual volatility", f"{chosen['Volatility']:.2%}"),
             ("Volatility reduction", percent(reduction)),
             ("Pareto portfolios", len(results["frontier"]))])
    left, right = st.columns([1.85, 1])
    with left.container(border=True):
        growth_chart()
    with right.container(border=True):
        st.subheader("NSGA-III allocation")
        st.caption("Selected compromise  ·  weights at entry")
        chart(charts.weights_chart(results["allocation"]["NSGA-III"]))
    st.caption("Performance uses the holdout period. Volatility reduction is relative to Markowitz. A negative value means higher risk.")
    next_step()


def stock_data():
    data_controls()
    st.subheader("Active prices")
    st.caption(f"{settings['source']}  ·  {period}  ·  {len(prices):,} shared dates. The preview shows the last ten rows.")
    st.dataframe(prices.tail(10), width="stretch")
    download(prices, "prices")
    download(returns, "daily_returns")


def analysis():
    tables = describe(returns)
    st.caption("Descriptive results use the entire date range. Daily returns are fractions of the previous close.")
    if page == "Jarque-Bera Test":
        jb = tables["jarque_bera"]
        count = (jb["Normality at 5%"] == "Reject").sum()
        st.subheader(f"{count} of {len(jb)} stocks reject normality")
        st.write("The null hypothesis is a normal return distribution. Reject it when the p-value is below 0.05.")
        display = jb.copy()
        display["p-value"] = display["p-value"].map(lambda p: "< 1e-300" if p == 0 else f"{p:.4g}")
        st.dataframe(display, width="stretch", height="content")
        st.caption("Very small p-values can round to zero in the CSV. The test is approximate for small samples and serially dependent returns.")
        download(jb, "jarque_bera")
    else:
        name = st.selectbox("Measure", ["Statistics", "Correlation", "Covariance", "Rolling volatility"])
        key = name.lower().replace(" ", "_")
        if key == "correlation":
            chart(charts.correlation_chart(tables[key]))
        if key == "rolling_volatility":
            st.caption("Daily standard deviation over the most recent 20 returns.")
            chart(charts.lines(tables[key], percent=True))
        report(tables[key], key)


def technical():
    ticker = st.selectbox("Stock", prices.columns)
    table = indicators(prices[ticker])
    columns = st.multiselect("Price overlays", ["SMA 5", "SMA 10", "SMA 20", "EMA 12"],
                             ["SMA 20", "EMA 12"])
    chart(charts.lines(table[["Price"] + columns]))
    indicator = st.selectbox("Indicator", ["RSI 14", "MACD", "Momentum 10", "Volatility 20", "Return"])
    chart(charts.lines(table[[indicator]], height=220))
    report(table, f"{ticker}_features")


def predictions():
    st.write(f"Train through {train_end:%d %b %Y}. Test next-day direction through {signal:%d %b %Y}. "
             "A score of at least 0.50 predicts an up day.")
    train_controls()
    if models is None:
        return
    names = ["LSTM"] if page == "DL Predictions" else ["Random Forest", "Gradient Boosting"]
    if names == ["LSTM"]:
        st.caption("One LSTM layer with 16 units reads ten daily observations. Only training windows set the scale.")
    else:
        st.caption("Both tree models use the latest row of indicators. The constant baseline predicts the training up-day frequency.")
    report(models["metrics"].loc[names + ["Hybrid", "Training base rate"]], "model_metrics")
    stock = st.selectbox("Test predictions by stock", prices.columns)
    test = models["predictions"]
    subset = test.loc[test["Stock"] == stock].set_index("Target date")
    chart(charts.lines(subset[names + ["Hybrid"]], percent=True))
    st.caption("Actual equals 1 for an increase and 0 otherwise. Each row shows the input date and the following target date.")
    report(subset, f"{stock}_predictions")
    download(test, "all_predictions")


def selection():
    st.write(f"Average the three up-day probabilities on {signal:%d %b %Y}. The ten highest scores enter both optimisers.")
    if len(prices.columns) == 10:
        st.info("All ten candidates qualify. Load more than ten for the ranking to exclude stocks.")
    report(models["scores"], "stock_selection")
    st.button("Go to optimisation", on_click=go_to, args=("NSGA-III Optimisation",))


def optimisation():
    st.write("Seek lower volatility and concentration, higher expected return and a higher Sharpe ratio. "
             "Both methods use a 57% cap, no short selling and a 100% budget.")
    optimise_controls()
    if results is None:
        return
    st.subheader("Estimates at selection")
    st.caption(f"Based on data through {signal:%d %b %Y}  ·  Risk-free rate {settings['risk_free']:.2%} per year")
    report(results["expected"], "expected_performance")
    chart(charts.allocation_chart(results["allocation"]))
    report(results["allocation"], "weights")


def frontier():
    table = results["frontier"]
    st.write(f"{len(table)} distinct non-dominated portfolios in the final population. "
             "The star is closest to the ideal after scaling each of the four objectives to 0–1.")
    st.caption("Larger circles mean greater diversification. A point can look dominated in two dimensions and still perform better on another objective.")
    chart(charts.frontier_chart(table))
    report(table.iloc[:, -6:], "frontier_metrics")
    chosen = int(table.index[table["Chosen"]][0])
    number = st.selectbox("Inspect portfolio weights", table.index, index=chosen - 1)
    weights = table.loc[number, results["allocation"].index].astype(float)
    chart(charts.weights_chart(weights))
    download(table, "frontier_with_weights")


def comparison():
    st.write("Daily rebalancing from the close after selection. The comparison ignores fees and taxes.")
    report(results["comparison"], "holdout_comparison")
    chart(charts.allocation_chart(results["allocation"]))
    report(results["allocation"], "weights")
    with st.container(border=True):
        growth_chart()
    download(results["wealth"], "wealth")
    st.subheader("Drawdown from previous peak")
    chart(charts.lines(results["drawdown"], percent=True))
    download(results["drawdown"], "drawdown")


def final_results():
    stats = results["comparison"]
    scores = models["metrics"]["Accuracy"]
    reduction = volatility_reduction(stats)
    metrics([("Hybrid accuracy", f"{scores['Hybrid']:.2%}"),
             ("Baseline accuracy", f"{scores['Training base rate']:.2%}"),
             ("Volatility reduction", percent(reduction)),
             ("Pareto portfolios", len(results["frontier"]))])
    with st.container(border=True):
        growth_chart()
    report(stats, "holdout_comparison")
    st.write("Annual returns are arithmetic means multiplied by 252. Total returns show compounded growth. "
             "Diversification is one minus the sum of squared weights.")
    st.caption(f"Rate assumption {settings['risk_free']:.2%} per year. "
               "Volatility reduction = 100 × (Markowitz volatility − NSGA-III volatility) / Markowitz volatility.")
    download(results["allocation"], "weights")
    download(models["metrics"], "classification")
    download(results["frontier"], "frontier_with_weights")


with st.sidebar:
    st.html("""<div class="brand"><i></i>Portfolio Lab</div>
      <div class="micro">Study navigation</div>""")
    page = st.radio("Study navigation", list(PAGES), key="page", label_visibility="collapsed",
                    format_func=lambda name: f":material/{PAGES[name]}:  {name}")
    st.html(f"""<div class="source"><b>{settings['source']}</b><br>
            {prices.shape[1]} candidates · {len(prices):,} dates<br>{period}</div>""")

number = list(PAGES).index(page) + 1
st.html(f"""<div class="headline"><div class="overline">Portfolio research &nbsp; / &nbsp; {number:02d} &nbsp; {page}</div>
         <div class="pill">{settings['source']} &nbsp; · &nbsp; {prices.shape[1]} stocks</div></div>""")
st.title(TITLE if number == 1 else page)
if settings["source"] == "Synthetic sample":
    st.warning("Fictional sample for offline testing only. Open Stock Data to load real prices.")
if page == "Project Overview":
    overview()
elif page == "Stock Data":
    stock_data()
elif page in ["Data Analysis", "Jarque-Bera Test"]:
    analysis()
elif page == "Technical Indicators":
    technical()
elif page in ["ML Predictions", "DL Predictions"]:
    predictions()
elif models is None:
    next_step()
elif page == "Stock Selection":
    selection()
elif page == "NSGA-III Optimisation":
    optimisation()
elif results is None:
    next_step()
elif page == "Pareto Frontier":
    frontier()
elif page == "Markowitz Comparison":
    comparison()
else:
    final_results()
st.divider()
st.caption("Academic project  ·  Historical analysis only  ·  Returns are uncertain")
