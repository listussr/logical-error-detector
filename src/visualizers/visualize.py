import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.visualizers.theme import (
    ACCENT,
    ACCENT_FILL,
    ALERT,
    DIVERGING,
    INK,
    MUTED,
    SEQUENTIAL,
    SERIES,
    TEMPLATE,
    colorbar,
    finalize,
    prepare_labels,
    thin_ticks,
    titled,
    to_numpy,
)


def _short_layer_name(name: str) -> str:
    """Оставляет от `model.layers.27.mlp` хвост `layers.27.mlp`."""
    parts = str(name).split(".")
    return ".".join(parts[-3:]) if len(parts) > 3 else str(name)


def _hex_to_rgba(color: str, alpha: float) -> str:
    """Переводит `#RRGGBB` в `rgba(...)` с заданной прозрачностью."""
    value = color.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _hover_matrix(row_labels: Sequence[str], col_labels: Sequence[str]) -> np.ndarray:
    """Готовые строки hover'а «токен-источник → токен-приёмник» для тепловой карты."""
    return np.array(
        [[f"«{col}»  →  «{row}»" for col in col_labels] for row in row_labels],
        dtype=object,
    )


def visualize_entropy(
    entropy_series: List[float],
    tokens: List[str],
    entropy_threshold: float,
    show: bool = True,
) -> Optional[go.Figure]:
    """
    Энтропия Шэннона по шагам генерации.
    ---

    Линия энтропии с заливкой, пунктирный порог и подсветка позиций выше
    порога — мест, где модель выбирала следующий токен наименее уверенно.

    Args:
        entropy_series (List[float]): Значения энтропии по шагам генерации.
        tokens (List[str]): Токены, соответствующие шагам.
        entropy_threshold (float): Порог, выше которого позиция считается «неуверенной».
        show (bool, optional): Вызывать ли `fig.show()`. Defaults to True.

    Returns:
        Optional[go.Figure]: Фигура Plotly (None, если данных нет).
    """
    values = to_numpy(entropy_series).reshape(-1)
    if values.size == 0:
        return None

    labels = prepare_labels(tokens, values.size)
    positions = np.arange(values.size)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=positions,
            y=values,
            mode="lines",
            line=dict(color=ACCENT, width=2.4, shape="spline", smoothing=0.6),
            fill="tozeroy",
            fillcolor=ACCENT_FILL,
            name="Энтропия",
            customdata=labels,
            hovertemplate="«%{customdata}»<br>Энтропия: %{y:.3f} бит<extra></extra>",
            showlegend=False,
        )
    )

    above = values > entropy_threshold
    if above.any():
        fig.add_trace(
            go.Scatter(
                x=positions[above],
                y=values[above],
                mode="markers",
                marker=dict(
                    size=9,
                    color=ALERT,
                    line=dict(color="white", width=1.6),
                ),
                name=f"Выше порога ({int(above.sum())})",
                customdata=[labels[i] for i in np.flatnonzero(above)],
                hovertemplate="«%{customdata}»<br>Энтропия: %{y:.3f} бит<extra></extra>",
            )
        )

    fig.add_hline(
        y=entropy_threshold,
        line_dash="dot",
        line_color=ALERT,
        line_width=1.6,
        opacity=0.75,
        annotation_text=f"порог {entropy_threshold:.2f} бит",
        annotation_position="top left",
        annotation_font=dict(size=11, color=ALERT),
    )

    peak = int(np.argmax(values))
    fig.add_annotation(
        x=peak,
        y=values[peak],
        text=f"max {values[peak]:.2f}",
        showarrow=True,
        arrowhead=0,
        arrowwidth=1,
        arrowcolor=MUTED,
        ax=0,
        ay=-26,
        font=dict(size=11, color=MUTED),
    )

    fig.update_xaxes(
        title="Токен",
        tickangle=-45,
        **thin_ticks(labels),
    )
    fig.update_yaxes(title="Энтропия, бит", rangemode="tozero")

    fig.update_layout(
        template=TEMPLATE,
        title=titled(
            "Энтропия Шэннона по токенам",
            "выше — модель менее уверена в выборе следующего токена",
        ),
        height=520,
        hovermode="x unified",
    )

    return finalize(fig, show)


def visualize_hidden_states(
    cosine_similarities: List[Dict[str, Any]],
    tokens: List[str],
    cosine_threshold: float,
    cols: int = 2,
    show: bool = True,
) -> Optional[go.Figure]:
    """
    Косинусное сходство скрытых состояний соседних токенов по слоям.
    ---

    По подграфику на слой; провалы ниже порога подсвечены — это места
    резкой смены смыслового представления.

    Args:
        cosine_similarities (List[Dict[str, Any]]): Сходства по слоям для каждого шага.
        tokens (List[str]): Полный список токенов.
        cosine_threshold (float): Порог, ниже которого сходство считается «разрывом».
        cols (int, optional): Число колонок в сетке подграфиков. Defaults to 2.
        show (bool, optional): Вызывать ли `fig.show()`. Defaults to True.

    Returns:
        Optional[go.Figure]: Фигура Plotly (None, если данных нет).
    """
    if len(cosine_similarities) == 0:
        return None

    layer_names = list(cosine_similarities[0].keys())
    if not layer_names:
        return None

    series = {
        layer: to_numpy(
            [
                step[layer].item() if hasattr(step[layer], "item") else step[layer]
                for step in cosine_similarities
                if layer in step
            ]
        ).reshape(-1)
        for layer in layer_names
    }

    n_steps = min(len(v) for v in series.values())
    if n_steps == 0:
        return None

    positions = np.arange(1, n_steps + 1)
    labels = prepare_labels(list(tokens)[1:], n_steps)

    cols = max(1, min(cols, len(layer_names)))
    rows = math.ceil(len(layer_names) / cols)

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[_short_layer_name(name) for name in layer_names],
        vertical_spacing=0.16 / rows if rows > 1 else 0.1,
        horizontal_spacing=0.08,
    )

    lowest = min(float(np.min(v[:n_steps])) for v in series.values())
    y_min = min(0.0, lowest) - 0.05

    for idx, layer in enumerate(layer_names):
        values = series[layer][:n_steps]
        row, col = idx // cols + 1, idx % cols + 1
        color = SERIES[idx % len(SERIES)]

        fig.add_trace(
            go.Scatter(
                x=positions,
                y=values,
                mode="lines",
                line=dict(color=color, width=2, shape="spline", smoothing=0.6),
                fill="tozeroy",
                fillcolor=_hex_to_rgba(color, 0.12),
                customdata=labels,
                hovertemplate="«%{customdata}»<br>cos = %{y:.4f}<extra></extra>",
                showlegend=False,
            ),
            row=row,
            col=col,
        )

        fig.add_hline(
            y=cosine_threshold,
            line_dash="dot",
            line_color=ALERT,
            line_width=1.4,
            opacity=0.7,
            row=row,
            col=col,
        )

        drops = values < cosine_threshold
        if drops.any():
            fig.add_trace(
                go.Scatter(
                    x=positions[drops],
                    y=values[drops],
                    mode="markers",
                    marker=dict(size=8, color=ALERT, line=dict(color="white", width=1.4)),
                    customdata=[labels[i] for i in np.flatnonzero(drops)],
                    hovertemplate="«%{customdata}»<br>cos = %{y:.4f}<extra></extra>",
                    showlegend=False,
                ),
                row=row,
                col=col,
            )

        is_bottom = row == rows or idx + cols >= len(layer_names)
        fig.update_xaxes(
            row=row,
            col=col,
            tickangle=-45,
            showticklabels=is_bottom,
            **(thin_ticks(labels, max_ticks=max(12, 40 // cols)) if is_bottom else {}),
        )
        fig.update_yaxes(
            row=row,
            col=col,
            range=[y_min, 1.03],
            title="cos" if col == 1 else None,
        )

    for annotation in fig.layout.annotations:
        annotation.font = dict(size=12.5, color=INK)

    fig.update_layout(
        template=TEMPLATE,
        title=titled(
            "Косинусное сходство скрытых состояний",
            f"провалы ниже {cosine_threshold:g} — резкие смысловые «скачки» между соседними токенами",
        ),
        height=110 + 300 * rows,
        margin=dict(l=70, r=40, t=110, b=90),
    )

    return finalize(fig, show)


def visualize_attention_rollout(
    attentions: List[Any],
    tokens: List[str],
    step: int = -1,
    show: bool = True,
) -> Optional[go.Figure]:
    """
    Тепловая карта attention rollout N×N для одного шага генерации.
    ---

    Args:
        attentions (List[Any]): Список rollout-матриц по шагам генерации.
        tokens (List[str]): Полный список токенов.
        step (int, optional): Индекс шага. Defaults to -1 (последний).
        show (bool, optional): Вызывать ли `fig.show()`. Defaults to True.

    Returns:
        Optional[go.Figure]: Фигура Plotly (None, если данных нет).
    """
    if len(attentions) == 0:
        return None

    rollout = to_numpy(attentions[step])
    if rollout.ndim != 2:
        return None

    n_rows, n_cols = rollout.shape
    row_labels = prepare_labels(tokens, n_rows)
    col_labels = prepare_labels(tokens, n_cols)

    fig = go.Figure(
        go.Heatmap(
            z=rollout,
            x=np.arange(n_cols),
            y=np.arange(n_rows),
            colorscale=SEQUENTIAL,
            customdata=_hover_matrix(row_labels, col_labels),
            hovertemplate="%{customdata}<br>Attention: %{z:.4f}<extra></extra>",
            colorbar=colorbar("вклад"),
            xgap=0.5,
            ygap=0.5,
        )
    )

    fig.update_xaxes(
        title="Токен-источник (key)",
        tickangle=-45,
        constrain="domain",
        **thin_ticks(col_labels, max_ticks=45),
    )
    fig.update_yaxes(
        title="Токен-приёмник (query)",
        autorange="reversed",
        scaleanchor="x",
        constrain="domain",
        **thin_ticks(row_labels, max_ticks=45),
    )

    fig.update_layout(
        template=TEMPLATE,
        title=titled(
            "Attention Rollout",
            "накопленное по слоям внимание между позициями последовательности",
        ),
        height=780,
        width=880,
        margin=dict(l=110, r=40, t=96, b=110),
    )

    return finalize(fig, show)


def _looks_relative(matrix: np.ndarray) -> bool:
    """
    Отличает relative-flow (отношение к бейзлайну) от абсолютного.
    ---

    Абсолютный max-flow ограничен сверху единицей — строки внимания
    нормированы, поэтому минимальный разрез не превышает 1. Значения
    заметно выше 1 бывают только у `attention_flow_relative`.
    """
    finite = matrix[np.isfinite(matrix)]
    return bool(finite.size and finite.max() > 1.05)


def visualize_attention_flow(
    attention_flows: List[Any],
    tokens: List[str],
    relative: Optional[bool] = None,
    show: bool = True,
) -> Optional[go.Figure]:
    """
    Тепловая карта attention flow по всем шагам генерации.
    ---

    Строки — сгенерированные токены, столбцы — токены контекста.
    Для relative-версии автоматически берётся расходящаяся палитра с
    нейтральной точкой 1.0: тёплое — «внимания меньше структурной нормы»,
    холодное — «больше».

    Args:
        attention_flows (List[Any]): Flow-векторы, по одному на шаг генерации.
        tokens (List[str]): Полный список токенов (промпт + сгенерированные).
        relative (Optional[bool], optional): Считать ли значения relative-метрикой.
            Defaults to None (определяется по данным).
        show (bool, optional): Вызывать ли `fig.show()`. Defaults to True.

    Returns:
        Optional[go.Figure]: Фигура Plotly (None, если данных нет).
    """
    if len(attention_flows) == 0:
        return None

    flows = [to_numpy(f).reshape(-1) for f in attention_flows]
    max_len = max(f.size for f in flows)

    matrix = np.full((len(flows), max_len), np.nan)
    for i, flow in enumerate(flows):
        matrix[i, : flow.size] = flow

    if relative is None:
        relative = _looks_relative(matrix)

    col_labels = prepare_labels(tokens, max_len)
    row_labels = [
        col_labels[flow.size - 1] if flow.size - 1 < len(col_labels) else f"шаг {i}"
        for i, flow in enumerate(flows)
    ]

    heatmap = dict(
        z=matrix,
        x=np.arange(max_len),
        y=np.arange(len(flows)),
        customdata=_hover_matrix(row_labels, col_labels),
        hovertemplate="%{customdata}<br>Flow: %{z:.3f}<extra></extra>",
        xgap=0.5,
        ygap=0.5,
    )

    if relative:
        finite = matrix[np.isfinite(matrix)]
        span = max(abs(float(finite.max()) - 1.0), abs(1.0 - float(finite.min())), 0.1)
        heatmap.update(
            colorscale=DIVERGING,
            zmid=1.0,
            zmin=1.0 - span,
            zmax=1.0 + span,
            colorbar=colorbar("flow / baseline"),
        )
        subtitle = (
            "относительно равномерного causal-внимания: "
            "&gt; 1 — модель выделяет токен сверх структурной нормы, &lt; 1 — меньше ожидаемого"
        )
    else:
        heatmap.update(colorscale=SEQUENTIAL, colorbar=colorbar("flow"))
        subtitle = "вклад токенов контекста в каждый сгенерированный токен"

    fig = go.Figure(go.Heatmap(**heatmap))

    fig.update_xaxes(
        title="Токены контекста",
        tickangle=-45,
        **thin_ticks(col_labels, max_ticks=55),
    )
    fig.update_yaxes(
        title="Сгенерированный токен",
        autorange="reversed",
        **thin_ticks(row_labels, max_ticks=40),
    )

    fig.update_layout(
        template=TEMPLATE,
        title=titled("Attention Flow", subtitle),
        height=max(480, 90 + 26 * len(flows)),
        margin=dict(l=110, r=40, t=96, b=110),
    )

    return finalize(fig, show)


def visualize_attention_flow_step(
    attention_flows: List[Any],
    tokens: List[str],
    step: int = -1,
    top_k: int = 8,
    relative: Optional[bool] = None,
    show: bool = True,
) -> Optional[go.Figure]:
    """
    Столбчатая диаграмма attention flow для одного шага генерации.
    ---

    Топ-`top_k` токенов выделены цветом и подписаны, остальные приглушены —
    так видно, на что именно опиралась модель, без визуального шума.

    Args:
        attention_flows (List[Any]): Flow-векторы, по одному на шаг генерации.
        tokens (List[str]): Полный список токенов (промпт + сгенерированные).
        step (int, optional): Индекс шага генерации. Defaults to -1 (последний).
        top_k (int, optional): Сколько ведущих токенов выделять. Defaults to 8.
        relative (Optional[bool], optional): Считать ли значения relative-метрикой.
            Defaults to None (определяется по данным).
        show (bool, optional): Вызывать ли `fig.show()`. Defaults to True.

    Returns:
        Optional[go.Figure]: Фигура Plotly (None, если данных нет).
    """
    if len(attention_flows) == 0:
        return None

    flow = to_numpy(attention_flows[step]).reshape(-1)
    if flow.size == 0:
        return None

    n = flow.size
    labels = prepare_labels(tokens, n)
    generated = labels[n - 1]
    positions = np.arange(n)

    if relative is None:
        relative = _looks_relative(flow)

    top_k = int(max(0, min(top_k, n)))
    leaders = set(np.argsort(flow)[::-1][:top_k].tolist()) if top_k else set()
    colors = [ACCENT if i in leaders else "#C7D2E0" for i in range(n)]

    fig = go.Figure(
        go.Bar(
            x=positions,
            y=flow,
            marker=dict(color=colors, line=dict(width=0)),
            customdata=labels,
            hovertemplate="«%{customdata}»<br>Flow: %{y:.3f}<extra></extra>",
            showlegend=False,
        )
    )

    if relative:
        fig.add_hline(
            y=1.0,
            line_dash="dot",
            line_color=MUTED,
            line_width=1.4,
            annotation_text="норма = 1.0",
            annotation_position="top left",
            annotation_font=dict(size=11, color=MUTED),
        )

    for i in sorted(leaders, key=lambda j: -flow[j])[: min(top_k, 5)]:
        fig.add_annotation(
            x=int(i),
            y=float(flow[i]),
            text=f"«{labels[i]}»",
            showarrow=False,
            yshift=11,
            font=dict(size=11, color=ACCENT),
        )

    fig.update_xaxes(
        title="Токены контекста",
        tickangle=-45,
        **thin_ticks(labels, max_ticks=55),
    )
    fig.update_yaxes(
        title="Flow / baseline" if relative else "Flow",
        rangemode="tozero",
    )

    fig.update_layout(
        template=TEMPLATE,
        title=titled(
            f"Attention Flow к токену «{generated}»",
            f"выделены {top_k} токенов контекста с наибольшим вкладом"
            if top_k
            else None,
        ),
        height=520,
        bargap=0.25,
    )

    return finalize(fig, show)
