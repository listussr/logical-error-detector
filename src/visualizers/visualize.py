import matplotlib.pyplot as plt
import seaborn as sns
from typing import Any, List, Tuple, Dict

import pandas as pd

import plotly.express as px

def visualize_entropy(entropy_series: List[float], tokens: List[str], entropy_threshold: float):
    df = pd.DataFrame({
        'position': list(range(len(tokens))),
        'tokens': tokens,
        'entropy': entropy_series,
    })
    fig = px.line(
        df,
        x="position",
        y="entropy",
        title="Энтропия Шэннона по токенам",
        labels={"tokens": "Токены", "entropy": "Энтропия (бит)"},
        template="plotly_white",
    )

    fig.update_traces(
        line=dict(color="#2E6FBB", width=2.5),
    )

    fig.add_scatter(
        x=df["position"],
        y=df["entropy"],
        fill="tozeroy",
        mode="none",
        fillcolor="rgba(46,111,187,0.15)",
        showlegend=False,
        hoverinfo="skip",
    )

    fig.add_hline(
        y=entropy_threshold,
        line_dash="dash",
        line_color="#D62728",
        line_width=2,
        annotation_text=f"Порог = {entropy_threshold:.2f} бит",
        annotation_position="top right",
    )

    high_entropy = df[df['entropy'] > entropy_threshold]
    if not high_entropy.empty:
        fig.add_scatter(
            x=high_entropy["position"],
            y=high_entropy["entropy"],
            mode="markers",
            marker=dict(
                size=9,
                color="#D62728",
                line=dict(color="white", width=1.5),
            ),
            name="Выше порога",
        )

    fig.update_xaxes(
        tickmode="array",
        tickvals=df["position"],
        ticktext=df["tokens"],
        tickangle=-45,
        showgrid=True,
        gridcolor="#E5E5E5",
        zeroline=False,
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E5E5E5",
        zeroline=False,
    )

    fig.update_traces(
        hovertemplate='Токен: %{customdata[0]}<br>Энтропия: %{y:.3f} бит<extra></extra>',
        customdata=df[['tokens']].values
    )

    fig.update_layout(
        width=1300,
        height=600,

        hovermode="x unified",

        plot_bgcolor="white",
        paper_bgcolor="white",

        font=dict(
            family="Arial",
            size=13,
            color="#333333",
        ),

        title=dict(
            x=0.5,
            xanchor="center",
            font=dict(size=20),
        ),

        margin=dict(l=60, r=30, t=70, b=100),

        legend=dict(
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#DDDDDD",
            borderwidth=1,
        ),
    )

    fig.show()

import math
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def visualize_hidden_states(
    cosine_similarities,
    tokens,
    cosine_threshold,
):
    if len(cosine_similarities) == 0:
        return

    layer_names = list(cosine_similarities[0].keys())

    df = pd.DataFrame({
        layer: [
            step[layer].item() if hasattr(step[layer], "item") else step[layer]
            for step in cosine_similarities
        ]
        for layer in layer_names
    })

    df["position"] = range(1, len(df) + 1)
    df["token"] = tokens[1:len(df) + 1]

    cols = 2
    rows = math.ceil(len(layer_names) / cols)

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=layer_names,
        vertical_spacing=0.08,
    )

    color = "#2E6FBB"

    for idx, layer in enumerate(layer_names):

        r = idx // cols + 1
        c = idx % cols + 1

        fig.add_trace(
            go.Scatter(
                x=df["position"],
                y=df[layer],
                mode="lines",
                line=dict(color=color, width=2),
                fill="tozeroy",
                fillcolor="rgba(46,111,187,0.12)",
                customdata=df["token"],
                hovertemplate=
                "Токен: %{customdata}<br>"
                "Cosine similarity: %{y:.4f}<extra></extra>",
                showlegend=False,
            ),
            row=r,
            col=c,
        )

        fig.add_hline(
            y=cosine_threshold,
            line_dash="dash",
            line_color="#D62728",
            line_width=2,
            row=r,
            col=c,
        )

        high = df[df[layer] < cosine_threshold]

        if len(high):

            fig.add_trace(
                go.Scatter(
                    x=high["position"],
                    y=high[layer],
                    mode="markers",
                    marker=dict(
                        color="#D62728",
                        size=8,
                        line=dict(color="white", width=1),
                    ),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=r,
                col=c,
            )

    fig.update_layout(
        template="plotly_white",
        title="Косинусное сходство скрытых состояний",
        title_x=0.5,
        width=1300,
        height=350 * rows,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=12),
    )

    fig.update_xaxes(
        gridcolor="#E5E5E5",
        tickmode="array",
        tickvals=df["position"],
        ticktext=df["token"],
        tickangle=-45,
    )

    fig.update_yaxes(
        gridcolor="#E5E5E5",
        range=[0, 1.05],
    )

    fig.show()

def visualize_attention_rollout(attentions, tokens):

    if len(attentions) == 0:
        return

    rollout = attentions[-1]

    if hasattr(rollout, "detach"):
        rollout = rollout.detach().cpu().numpy()

    fig = px.imshow(
        rollout,
        x=tokens,
        y=tokens,
        color_continuous_scale="Blues",
        aspect="equal",
    )

    fig.update_layout(
        template="plotly_white",
        title="Attention Rollout",
        title_x=0.5,
        width=850,
        height=800,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(size=12),
    )

    fig.update_xaxes(
        tickangle=-45,
        showgrid=False,
    )

    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
    )

    fig.update_traces(
        hovertemplate=
        "Источник: %{y}<br>"
        "Назначение: %{x}<br>"
        "Attention: %{z:.4f}<extra></extra>"
    )

    fig.show()