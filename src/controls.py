"""Dashboard controls. A new dataset invalidates all previous predictions."""
from datetime import date
import re

import streamlit as st

from run_study import OUTPUT, load_run
from src.data_collection import DEMO, NSE, SAMPLE, download_prices, load_sample, read_csv
from src.portfolio import build_portfolios
from src.preprocessing import clean_prices
from src.stock_selection import split_dates, train_and_rank

state = st.session_state


def initialise():
    if "prices" in state:
        return
    if (OUTPUT / "run.json").exists():
        state.prices, state.settings, state.training, state.portfolios = load_run()
    else:
        use_data(read_csv(SAMPLE), "Synthetic sample")


def use_data(raw, source):
    prices = clean_prices(raw)
    split_dates(prices)
    state.prices = prices
    state.settings = {"source": source, "risk_free": 0.05, "epochs": 5, "generations": 80}
    state.training = None
    state.portfolios = None


def data_controls():
    with st.expander("Choose stocks and dates", expanded=True):
        source = st.radio("Data source", ["Yahoo Finance", "Synthetic sample"], horizontal=True)
        sample = source == "Synthetic sample"
        options = DEMO if sample else NSE
        with st.form("data_" + source):
            tickers = st.multiselect("Candidate stocks · choose at least 10", options,
                                     default=options, accept_new_options=not sample)
            if not sample:
                st.caption("Type a Yahoo ticker and press Enter to add it. Use one exchange and currency.")
            left, right = st.columns(2)
            start = left.date_input("Start date", date(2021, 1, 1), min_value=date(1980, 1, 1))
            end = right.date_input("End date", date(2025, 12, 31), min_value=date(1980, 1, 1))
            submit = st.form_submit_button("Load prices", type="primary", icon=":material/download:")
        if submit:
            symbols = list(dict.fromkeys(t.strip().upper() for t in tickers))
            if len(symbols) < 10 or start >= end:
                st.error("Choose ten or more distinct symbols and set the end after the start.")
                return
            if any(not re.fullmatch(r"[A-Z0-9][A-Z0-9.&-]*", s) for s in symbols):
                st.error("Check the ticker symbols. For example, use TCS.NS.")
                return
            try:
                with st.spinner("Loading and aligning daily prices…"):
                    loader = load_sample if sample else download_prices
                    raw = loader(symbols, start, end)
                    use_data(raw, source)
            except (ValueError, RuntimeError) as error:
                st.error(f"{error} The previous study is unchanged. For offline tests choose Synthetic sample.")
                return
            st.rerun()


def train_controls():
    if st.button("Train all three models", type="primary", icon=":material/model_training:"):
        try:
            with st.spinner("Fitting the two tree models and the LSTM…"):
                state.training = train_and_rank(state.prices, state.settings["epochs"])
                state.portfolios = None
        except ValueError as error:
            st.error(str(error))
            return
        st.rerun()


def optimise_controls():
    with st.form("optimise"):
        rate = st.number_input("Annual risk-free rate (%)", value=100.0 * state.settings["risk_free"],
                               step=0.25, format="%.2f")
        submit = st.form_submit_button("Run both optimisers", type="primary",
                                       icon=":material/play_arrow:")
    if submit:
        try:
            with st.spinner("Searching for portfolios and comparing their returns…"):
                state.portfolios = build_portfolios(state.prices, state.training["scores"],
                                                    rate / 100, state.settings["generations"])
                state.settings["risk_free"] = rate / 100
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
            return
        st.rerun()


def go_to(page):
    state.page = page


def next_step():
    if state.training is None:
        st.info("Train the classifiers to score the candidates. This may take a minute on a laptop.")
        train_controls()
    elif state.portfolios is None:
        st.info("Predictions are ready. Run the optimisers to compare the ten selected assets.")
        optimise_controls()
    else:
        st.button("View final results", on_click=go_to, args=("Final Results",),
                  icon=":material/arrow_forward:", type="primary")
