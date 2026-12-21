import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler
from scipy.stats import norm

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import probplot, gaussian_kde
from graphviz import Digraph
import networkx as nx

from src.loader import Dataset

# Temporal Series
def time_series_plot(data: Dataset) -> go.Figure:
    fig = go.Figure()
    
    for column in data.variables.columns:
        fig.add_trace(
            go.Scatter(
                x=data.time,
                y=data.variables[column],
                mode="lines",
                name=column
            )
        )
    
    fig.update_layout(
        height=500,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=30, r=30, t=70, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )
    
    fig.update_xaxes(
        title_text="Time",
        showgrid=True
    )
    
    fig.update_yaxes(
        title_text="Value",
            showgrid=True
    )
    
    return fig

# Decomposition
def decomposition_plot(components) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=4,
        shared_xaxes=False,
        horizontal_spacing=0.05,
        subplot_titles=[
            "Observed",
            "Trend",
            "Seasonality",
            "Residuals"
        ]
    )

    for i, (name, series) in enumerate(components.items(), start=1):
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name=name.capitalize(),
                showlegend=False
            ),
            row=1,
            col=i
        )
    
    # Layout
    fig.update_layout(
        height=400,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=30, r=30, t=70, b=40)
    )
    
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)
            
    fig.update_xaxes(title_text="Time", row=1, col=1)

    return fig

# Periodicity
def periodicity_plot(periods: pd.DataFrame) -> go.Figure: 
    fig = px.bar(
        periods,
        x="Period",
        y="Variable",
        orientation="h",
        text="Period",
        color="Period",
        color_continuous_scale="Blues"
    )
        
    fig.update_layout(
        height=400,
        template="plotly_dark",
        xaxis_title="Period (Observations)",
        yaxis_title="Variables",
        showlegend=False
    )
        
    fig.update_traces(
        textposition="outside"
    )

    return fig

# Rolling Data
def rolling_plot(time: pd.Series, roll: dict[str, pd.DataFrame]) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_xaxes=True,
        horizontal_spacing=0.1,
        subplot_titles=[
            "Rolling Mean",
            "Rolling Standard Deviation"
        ]
    )

    for col, (_, data) in enumerate(roll.items(), start=1):
        for name, series in data.items():
            fig.add_trace(
                go.Scatter(
                    x=time,
                    y=series.values,
                    mode="lines",
                    name=str(name).capitalize(),
                    legendgroup=str(name),
                    showlegend=(col == 1)
                ),
                row=1,
                col=col
            )

    fig.update_layout(
        height=450,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=30, r=30, t=70, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    fig.update_xaxes(
        title_text="Time",
        showgrid=True
    )

    fig.update_yaxes(showgrid=True)

    return fig

# Boxplot
def box_plot(data: pd.DataFrame):
    melted = data.melt(
        var_name="Variable",
        value_name="Value"
    )

    fig = px.box(
        melted,
        x="Variable",
        y="Value",
        color="Variable",
        points="outliers",
        color_discrete_sequence=px.colors.qualitative.G10
    )
    
    fig.update_layout(
        title="Boxplot - All Variables",
        height=500,
        template="plotly_dark",
        yaxis_title="Values",
        xaxis_title="Variables",
        showlegend=False
    )

    return fig

# Normality Distribution
def normality_plot(data: pd.Series, x_normal: list, gaussian: np.ndarray) -> go.Figure:
    (theoretical, observed), (slope, intercept, r) = probplot(
        data,
        dist="norm",
        fit=True
    )
    
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_xaxes=False,
        horizontal_spacing=0.12,
        subplot_titles=[
            "Probability Distribution",
            "Normal Q-Q Plot"
        ]
    )
    
    fig.add_trace(
        go.Histogram(
            x=data,
            histnorm="probability density",
            name="Observed Distribution",
            opacity=0.6,
            nbinsx=30
        ),
        row=1,
        col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=x_normal,
            y=gaussian,
            mode="lines",
            name="Normal Distribution",
            line=dict(
                color="#00aaff",
                width=2
            )
        ),
        row=1,
        col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=theoretical,
            y=observed,
            mode="markers",
            name="Observed Qauntiles",
            marker=dict(
                color="#00aaff",
                size=6
            )
        ),
        row=1,
        col=2
    )
    
    fig.add_trace(
        go.Scatter(
            x=theoretical,
            y=slope * theoretical + intercept, # type: ignore
            mode="lines",
            name="Normal Reference",
            line=dict(
                color="#ff5555",
                dash="dash"
            )
        ),
        row=1,
        col=2
    )
    
    fig.update_layout(
        height=450,
        template="plotly_dark",
        showlegend=True,
        bargap=0.05
    )
    
    fig.update_xaxes(
        title_text="Observed Values",
        row=1,
        col=1
    )
    
    fig.update_yaxes(
        title_text="Density",
        row=1,
        col=1
    )
    
    fig.update_xaxes(
        title_text="Theoretical Quantiles",
        row=1,
        col=2
    )
    
    fig.update_yaxes(
        title_text="Observed Quantiles",
        row=1,
        col=2
    )

    return fig

# Correlation
def correlation_plot(corr: pd.DataFrame, method: str) -> go.Figure:
    return px.imshow(
        corr,
        text_auto=".2f", # type: ignore
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title=f"{method.capitalize()} Correlation Matrix"
    )

# P-Matrix
def p_matrix(
    evaluation: pd.DataFrame,
    p_columns: list[str] | None = None,
    condition: list[bool] | None = None
) -> Styler:

    if p_columns is None:
        pvalues = evaluation.select_dtypes(include="number")
    else:
        pvalues = evaluation[p_columns]

    if condition is None:
        condition = [True] * len(pvalues.columns)
    elif len(condition) != len(pvalues.columns):
        raise ValueError("P-Matrix has invalid conditional size.")

    conditions = dict(zip(pvalues.columns, condition))

    def highlight_pvalue(value, alternative):
        if pd.isna(value):
            return ""

        if alternative:
            return (
                "background-color: #14532d; color: white"
                if value < 0.05
                else "background-color: #7f1d1d; color: white"
            )
    
        return (
            "background-color: #7f1d1d; color: white"
            if value < 0.05
            else "background-color: #14532d; color: white"
        )

    styler = evaluation.style.format(
        {col: "{:.4f}" for col in pvalues.columns}
    )

    for col, alternative in conditions.items():
        styler = styler.map(
            lambda value, alt=alternative: highlight_pvalue(value, alt),
            subset=[col]
        )

    return styler

# ACF
def acf_plot(
    coefficients,
    nobs: int,
    confidence_level: float = 0.95,
    fig: go.Figure = go.Figure(),
    row: int = 1,
    col: int = 1
) -> go.Figure:
    coefficients = np.asarray(coefficients).reshape(-1)
    
    lags = np.arange(len(coefficients))
    lags = np.asarray(lags)
    
    # Confidence band
    if nobs is not None:
        z = norm.ppf(1 - (1 - confidence_level) / 2)
        band = z / np.sqrt(nobs)
    
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([lags, lags[::-1]]),
                y=np.concatenate([
                    np.full(len(lags), band),
                    np.full(len(lags), -band)
                ]),
                fill="toself",
                fillcolor="rgba(0, 60, 120, 0.45)",
                line=dict(width=0),
                mode="lines",
                showlegend=False,
                hoverinfo="skip"
            ),
            row=row,
            col=col
        )
    
        for limit in [band, -band]:
            fig.add_hline(
                y=limit,
                line_dash="dash",
                line_color="#00aaff",
                line_width=1,
                row=row, # type: ignore
                col=col # type: ignore
            )
    
    # Stem plot
    for lag, coefficient in zip(lags, coefficients):
        fig.add_trace(
            go.Scatter(
                x=[lag, lag],
                y=[0, coefficient],
                mode="lines",
                line=dict(
                    color="#00aaff",
                    width=1.5,
                ),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )
    
    # Markers
    fig.add_trace(
        go.Scatter(
            x=lags,
            y=coefficients,
            mode="markers",
            marker=dict(
                color="#00aaff",
                symbol="circle",
                size=6
            ),
            showlegend=False,
        ),
        row=row,
        col=col,
    )
    
    fig.add_hline(
        y=0,
        line_color="gray",
        line_width=1,
        row=row, # type: ignore
        col=col, # type: ignore
    )
    
    fig.update_xaxes(
        title_text="Lag",
        dtick=1,
        row=row,
        col=col,
    )
    
    fig.update_yaxes(
        title_text="Correlation",
        range=[-1, 1],
        row=row,
        col=col,
    )
    
    return fig

# Autocorrelation
def autocorrelation_plot(
    acf: np.ndarray,
    pacf: np.ndarray,
    nobs: int
) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_xaxes=False,
        horizontal_spacing=0.08,
        subplot_titles=[
            "Autocorrelation Function (ACF)",
            "Partial Autocorrelation Function (PACF)"
        ]
    )
    
    # ACF
    acf_plot(
        coefficients=acf,
        nobs=nobs,
        fig=fig,
        row=1,
        col=1
    )
    
    # PACF
    acf_plot(
        coefficients=pacf,
        nobs=nobs,
        fig=fig,
        row=1,
        col=2
    )
    
    fig.update_layout(
        height=400,
        showlegend=False,
        template="plotly_dark"
    )
    
    fig.update_xaxes(title_text="Lag")
    fig.update_yaxes(title_text="Correlation")

    return fig

# Cross Correlation
def cross_correlation_plot(
    correlations: pd.Series
):
    n = len(correlations.dropna())
    confidence = 1.96 / np.sqrt(n)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=correlations.index,
            y=correlations.values,
            name="Cross-Correlation"
        )
    )

    fig.add_hline(
        y=confidence,
        line_dash="dash",
        line_color="red"
    )

    fig.add_hline(
        y=-confidence,
        line_dash="dash",
        line_color="red"
    )

    fig.update_layout(
        title="Cross-Correlation Function",
        xaxis_title="Lag",
        yaxis_title="Correlation",
        template="plotly_dark"
    )

    return fig

# Granger's Causality
def granger_causality_plot(causality: pd.DataFrame):
    causality_fig = px.imshow(
        causality,
        text_auto=".4f", # type: ignore
        color_continuous_scale=[
            [0.0, "#198754"],
            [0.05, "#198754"],
            [0.05, "#dc3545"],
            [1.0, "#dc3545"]
        ],
        zmin=0,
        zmax=1,
        aspect="auto",
        labels=dict(
            x="Cause",
            y="Effect",
            color="p-value"
        ),
        title="Granger Causality Matrix"
    )
    
    causality_fig.update_traces(
        customdata=causality * 100,
        hovertemplate="Cause: %{x}<br>Effect: %{y}<br>p-value: %{customdata:.2f}%<extra></extra>"
    )

    return causality_fig

# Causal DAG
def create_dag(
    treatment: str,
    outcome: str,
    confounders: list[str] | None = None,
    effect_modifiers: list[str] | None = None
) -> Digraph:

    confounders = confounders or []
    effect_modifiers = effect_modifiers or []

    dag = Digraph()

    dag.attr(
        rankdir="LR",
        bgcolor="transparent",
        splines="ortho",
        nodesep="0.8",
        ranksep="1.0"
    )

    dag.attr(
        "node",
        shape="box",
        style="filled,rounded",
        fontname="Arial",
        fontsize="11",
        margin="0.2"
    )

    dag.attr(
        "edge",
        color="#888888",
        penwidth="1.5",
        arrowsize="0.8"
    )

    # --- Core nodes ---
    dag.node(
        treatment,
        fillcolor="#166543",
        fontcolor="white",
        color="#22c55e"
    )

    dag.node(
        outcome,
        fillcolor="#1e40af",
        fontcolor="white",
        color="#3b82f6"
    )

    # --- Confounders ---
    for var in confounders:
        dag.node(
            var,
            fillcolor="#854d0e",
            fontcolor="white",
            color="#eab308"
        )
        dag.edge(var, treatment)
        dag.edge(var, outcome)

    # --- Effect modifiers ---
    for var in effect_modifiers:
        dag.node(
            var,
            fillcolor="#581c87",
            fontcolor="white",
            color="#a855f7",
            style="filled,rounded,dashed"
        )

    # Always keep the main causal question
    dag.edge(
        treatment,
        outcome,
        color="#22c55e",
        penwidth="2.5"
    )

    return dag

# Estimation
def estimation_plot(effect: float, lower: float, upper: float):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[effect],
            y=["Estimated Effect"],
            mode="markers",
            name="Causal Effect",
            marker=dict(size=13, color="#00AAFF"),
            error_x=dict(
                type="data",
                symmetric=False,
                array=[upper - effect],
                arrayminus=[effect - lower],
                color="#00AAFF",
                thickness=2,
                width=8
            )
        )
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="red",
        annotation_text="Zero Effect"
    )

    fig.update_layout(
        xaxis_title="Estimated Effect",
        yaxis_title="",
        template="plotly_dark",
        showlegend=False
    )

    return fig

# Sensitivity (Unobserved Common Cause) Heatmap
def sensitivity_plot(data: pd.DataFrame):
    fig = px.imshow(
        data,
        labels={
            "x": "Effect on Treatment",
            "y": "Effect on Outcome",
            "color": "Estimated Effect"
        },
        color_continuous_scale="RdBu_r",
        text_auto=".4f", # type: ignore
        aspect="auto"
    )

    fig.update_layout(
        title="Unobserved Confounder Sensitivity Analysis",
        template="plotly_dark"
    )

    return fig

# CATE Distribution
def cate_distribution_plot(cate_results: pd.DataFrame):
    colors = px.colors.qualitative.Plotly

    models = cate_results["Model"].unique()

    color_map = {
        model: colors[i % len(colors)]
        for i, model in enumerate(models)
    }

    fig = px.histogram(
        cate_results,
        x="CATE",
        color="Model",
        histnorm="probability density",
        barmode="overlay",
        opacity=0.35,
        nbins=40,
        color_discrete_map=color_map,
        title="Distribution of CATE"
    )

    # KDE Curves
    for model, group in cate_results.groupby("Model"):
        values = group["CATE"].dropna().to_numpy()

        if len(values) < 2 or np.std(values) == 0:
            continue

        kde = gaussian_kde(values)

        x = np.linspace(values.min(), values.max(), 300)

        fig.add_trace(
            go.Scatter(
                x=x,
                y=kde(x),
                mode="lines",
                name=f"{model} KDE",
                line=dict(
                    color=color_map[model],
                    width=2
                )
            )
        )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="red"
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title="CATE",
        yaxis_title="Density",
        legend_title="Model"
    )

    return fig

def cate_effect_modifier(cate_results: pd.DataFrame, effect: str):
    fig = px.scatter(
        cate_results,
        x=effect,
        y="CATE",
        color="Model",
        opacity=0.6,
        trendline="lowess",
        title="CATE by Effect Modifier"
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="red"
    )

    fig.update_layout(
        template="plotly_dark",
        xaxis_title=effect,
        yaxis_title="CATE"
    )

    return fig