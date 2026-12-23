"""Small Plotly charts shared by the Streamlit pages."""
import plotly.express as px
import plotly.graph_objects as go

TEAL = "#008679"
BLUE = "#5366C5"
COLORS = [TEAL, BLUE, "#DC853C", "#A65380", "#496784", "#62A555",
          "#9E7BD1", "#B38D25", "#569CC1", "#CF6471", "#425542", "#7E7987"]


def style(fig, height=325):
    fig.update_layout(
        template="plotly_white", height=height,
        colorway=COLORS, paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=6, r=12, t=12, b=6),
        font=dict(family="Arial, sans-serif", size=12, color="#405468"),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", title_text=""),
        hoverlabel=dict(bgcolor="white", font_size=13),
    )
    fig.update_xaxes(showgrid=False, title=None, automargin=True)
    fig.update_yaxes(gridcolor="#E8EDF2", zerolinecolor="#BCCAD5", title=None, automargin=True)
    return fig


def lines(table, percent=False, height=325):
    fig = go.Figure()
    for i, name in enumerate(table):
        fig.add_scatter(x=table.index, y=table[name], name=name, mode="lines",
                        line=dict(width=2.2, color=COLORS[i % len(COLORS)]))
    fig.update_layout(hovermode="x unified")
    if percent:
        fig.update_yaxes(tickformat=".0%", hoverformat=".2%")
    else:
        fig.update_yaxes(hoverformat=",.2f")
    return style(fig, height)


def weights_chart(weights):
    weights = weights.sort_values()
    fig = go.Figure(go.Bar(
        y=weights.index.str.removesuffix(".NS"), x=weights, orientation="h",
        marker_color=TEAL, texttemplate="%{x:.1%}", textposition="outside",
        textfont=dict(color="#243D55", size=12),
        hovertemplate="%{y} · %{x:.2%}<extra></extra>",
    ))
    fig.update_xaxes(visible=False, range=[0, weights.max() * 1.4])
    fig.update_layout(bargap=0.45)
    return style(fig)


def allocation_chart(table):
    fig = px.bar(table, barmode="group", color_discrete_sequence=COLORS)
    fig.update_yaxes(tickformat=".0%")
    fig.update_traces(hovertemplate="%{x} · %{y:.2%}")
    return style(fig, 360)


def correlation_chart(correlation):
    fig = px.imshow(correlation, zmin=-1, zmax=1, text_auto=".2f",
                    color_continuous_scale=["#D97C60", "#F8FAFC", TEAL], aspect="auto")
    fig.update_layout(coloraxis_showscale=False)
    return style(fig, 480)


def frontier_chart(frontier):
    fig = px.scatter(frontier, x="Volatility", y="Expected return",
                     color="Sharpe", size="Diversification", size_max=18,
                     color_continuous_scale=["#A8DCD3", TEAL, "#233B65"],
                     hover_name=frontier.index.astype(str),
                     hover_data={"Volatility":":.2%", "Expected return":":.2%",
                                 "Diversification":":.3f", "Sharpe":":.3f"})
    chosen = frontier.loc[frontier["Chosen"]]
    fig.add_scatter(x=chosen["Volatility"], y=chosen["Expected return"], name="Selected",
                    mode="markers", marker=dict(color="#E98038", size=18, symbol="star",
                                                line=dict(color="white", width=1.5)),
                    hovertemplate="Chosen · %{x:.2%} risk · %{y:.2%} return<extra></extra>")
    style(fig, 415)
    fig.update_xaxes(title="Annualised volatility", tickformat=".1%")
    fig.update_yaxes(title="Expected annual return", tickformat=".1%")
    return fig
