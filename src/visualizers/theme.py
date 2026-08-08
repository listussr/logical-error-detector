from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio


INK = "#1B2733"
MUTED = "#8A94A6"
GRID = "#ECEFF3"
SURFACE = "#FFFFFF"

ACCENT = "#2D6CDF"
ACCENT_FILL = "rgba(45, 108, 223, 0.13)"
ALERT = "#E4572E"
ALERT_FILL = "rgba(228, 87, 46, 0.10)"

SERIES: Tuple[str, ...] = (
    "#2D6CDF", "#7C5CD6", "#0E9F9F", "#E08C2F", "#C4488F", "#3E9B4F",
)

SEQUENTIAL = [
    [0.00, "#F8FBFE"],
    [0.20, "#DDE9F8"],
    [0.45, "#A9C8EC"],
    [0.70, "#5B8FD4"],
    [0.88, "#2A5FA8"],
    [1.00, "#15396B"],
]

DIVERGING = [
    [0.00, "#A83A1E"],
    [0.25, "#E09B77"],
    [0.50, "#F6F4F0"],
    [0.75, "#6E9AD4"],
    [1.00, "#15396B"],
]

FONT_FAMILY = "Inter, Segoe UI, Helvetica Neue, Arial, sans-serif"

_TEMPLATE_NAME = "led"


def _build_template() -> go.layout.Template:
    """Шаблон Plotly с базовой типографикой, сеткой и hover-оформлением."""
    return go.layout.Template(
        layout=dict(
            font=dict(family=FONT_FAMILY, size=13, color=INK),
            paper_bgcolor=SURFACE,
            plot_bgcolor=SURFACE,
            colorway=list(SERIES),
            title=dict(
                x=0.012,
                xanchor="left",
                y=0.965,
                yanchor="top",
                font=dict(size=19, color=INK),
            ),
            margin=dict(l=70, r=40, t=96, b=90),
            hoverlabel=dict(
                bgcolor="rgba(255,255,255,0.96)",
                bordercolor="#D7DDE5",
                font=dict(family=FONT_FAMILY, size=12, color=INK),
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.015,
                xanchor="right",
                x=1.0,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=12, color=MUTED),
            ),
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                showline=True,
                linecolor="#D7DDE5",
                ticks="outside",
                ticklen=4,
                tickcolor="#D7DDE5",
                tickfont=dict(size=11, color=MUTED),
                title=dict(font=dict(size=12, color=MUTED)),
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor=GRID,
                gridwidth=1,
                zeroline=False,
                showline=False,
                tickfont=dict(size=11, color=MUTED),
                title=dict(font=dict(size=12, color=MUTED)),
            ),
        )
    )


def register_template() -> str:
    """
    Регистрирует тему проекта в Plotly и возвращает имя для `template=`.
    ---

    Глобальный `pio.templates.default` не трогается: тема применяется
    только к графикам проекта.

    Returns:
        str: Составное имя шаблона (`"plotly_white+led"`).
    """
    if _TEMPLATE_NAME not in pio.templates:
        pio.templates[_TEMPLATE_NAME] = _build_template()
    return f"plotly_white+{_TEMPLATE_NAME}"


TEMPLATE = register_template()



# служебные символы BPE/SentencePiece
_TOKEN_REPLACEMENTS = (
    ("Ġ", ""),
    ("▁", ""),
    ("Ċ", "⏎"),
    ("ĉ", "⇥"),
    ("</w>", ""),
)


def clean_token(token: Any, max_len: int = 14) -> str:
    """
    Приводит токен к читаемому виду для подписи оси.
    ---

    Args:
        token (Any): Токен как его вернул токенизатор.
        max_len (int, optional): Длина, после которой подпись обрезается. Defaults to 14.

    Returns:
        str: Подпись без служебных символов BPE и без переполнения оси.
    """
    text = str(token)
    for src, dst in _TOKEN_REPLACEMENTS:
        text = text.replace(src, dst)
    text = text.strip()

    if not text:
        return "␣"
    if len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


def prepare_labels(tokens: Sequence[Any], length: int) -> List[str]:
    """
    Готовит ровно `length` подписей: чистит токены, добивает недостающие.
    ---

    Args:
        tokens (Sequence[Any]): Список токенов (может быть короче или длиннее данных).
        length (int): Требуемое число подписей.

    Returns:
        List[str]: Список подписей длины `length`.
    """
    labels = [clean_token(t) for t in list(tokens)[:length]]
    labels += [f"#{i}" for i in range(len(labels), length)]
    return labels


def thin_ticks(labels: Sequence[str], max_ticks: int = 55) -> dict:
    """
    Прореживает подписи оси, чтобы они не сливались в кашу.
    ---

    Args:
        labels (Sequence[str]): Подписи по позициям 0..n-1.
        max_ticks (int, optional): Максимум одновременно показываемых подписей. Defaults to 55.

    Returns:
        dict: Аргументы для `update_xaxes`/`update_yaxes` (`tickmode`, `tickvals`, `ticktext`).
    """
    n = len(labels)
    step = 1 if n <= max_ticks else int(np.ceil(n / max_ticks))
    positions = list(range(0, n, step))
    return {
        "tickmode": "array",
        "tickvals": positions,
        "ticktext": [labels[i] for i in positions],
    }


def to_numpy(value: Any) -> np.ndarray:
    """
    Переводит torch-тензор / список / массив в `np.ndarray` из float.
    ---

    Args:
        value (Any): Тензор, список или массив.

    Returns:
        np.ndarray: Массив вещественных чисел.
    """
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value, dtype=float)


def titled(title: str, subtitle: Optional[str] = None) -> dict:
    """
    Заголовок с приглушённым подзаголовком под ним.
    ---

    Args:
        title (str): Основной заголовок.
        subtitle (Optional[str], optional): Пояснение мелким шрифтом. Defaults to None.

    Returns:
        dict: Значение для `layout.title`.
    """
    text = f"<b>{title}</b>"
    if subtitle:
        text += (
            f"<br><span style='font-size:12.5px;color:{MUTED};font-weight:400'>"
            f"{subtitle}</span>"
        )
    return dict(text=text)


def colorbar(title: str) -> dict:
    """
    Компактная цветовая шкала справа от графика.
    ---

    Args:
        title (str): Подпись шкалы.

    Returns:
        dict: Значение для `colorbar` у трейса.
    """
    return dict(
        title=dict(text=title, side="right", font=dict(size=11, color=MUTED)),
        thickness=12,
        len=0.72,
        outlinewidth=0,
        tickfont=dict(size=10, color=MUTED),
        ticks="outside",
        ticklen=3,
    )


def finalize(fig: go.Figure, show: bool) -> go.Figure:
    """
    Общий финальный штрих: показать график (по желанию) и вернуть его.
    ---

    Args:
        fig (go.Figure): Готовая фигура.
        show (bool): Вызывать ли `fig.show()`.

    Returns:
        go.Figure: Та же фигура — удобно для сохранения в файл или доработки.
    """
    if show:
        fig.show()
    return fig
