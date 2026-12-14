"""Dark-terminal charts for benchmark, OPE, sweep and coverage results.

Style
-----
A phosphor-green-on-near-black terminal look, deliberately distinct from
the usual white-background paper figure: monospace type, ``$``-prompt
panel titles, dashed gridlines and a fixed method colour map
(``METHOD_COLORS``) so a method keeps its colour in every chart.

Backends
--------
matplotlib is *optional* (``pip install offline-reinforcement-learning[plots]``):

* **SVG** is rendered by a small dependency-free writer in this module,
  so SVG charts work in a bare stdlib install and are byte-for-byte
  reproducible.
* **PNG** (and an alternative SVG) go through matplotlib when it is
  installed; without it, requesting PNG raises a clear error naming the
  extra to install.  :func:`save_chart_formats` can instead downgrade a
  missing-matplotlib PNG to a warning, which is what the CLI does for its
  default ``--plot-format both``.

Every ``plot_*`` function takes plain dicts/lists (the exact structures
the benchmark, OPE and extension functions return), builds a
:class:`Chart` spec, and either returns the spec (``out=None``, for
inspection or :func:`chart_to_figure`) or writes it to ``out`` and
returns the path.  Error bars on returns are +-1 standard error of the
mean (``std / sqrt(episodes)``), never the raw episode std.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence, Union
from xml.sax.saxutils import escape

# --------------------------------------------------------------------------
# style
# --------------------------------------------------------------------------

TERMINAL_PALETTE: dict[str, str] = {
    "background": "#060a08",
    "panel": "#0b120e",
    "grid": "#1d3325",
    "spine": "#2e4a38",
    "text": "#c8f7d4",
    "muted": "#7a9b84",
    "phosphor": "#2bff88",
    "amber": "#ffb000",
    "cyan": "#00e5ff",
    "magenta": "#ff4fd8",
    "red": "#ff5252",
    "violet": "#9d7bff",
}

#: One colour per method, reused by every chart in the package.
METHOD_COLORS: dict[str, str] = {
    "random": TERMINAL_PALETTE["muted"],
    "bc": TERMINAL_PALETTE["cyan"],
    "dqn": TERMINAL_PALETTE["red"],
    "cql": TERMINAL_PALETTE["amber"],
    "iql": TERMINAL_PALETTE["phosphor"],
    "td3_bc": TERMINAL_PALETTE["magenta"],
    "wis": TERMINAL_PALETTE["cyan"],
    "fqe": TERMINAL_PALETTE["amber"],
    "dr": TERMINAL_PALETTE["phosphor"],
}

_SERIES_CYCLE = [TERMINAL_PALETTE[k] for k in
                 ("phosphor", "amber", "cyan", "magenta", "violet", "red")]

PathLike = Union[str, Path]


def terminal_rcparams() -> dict[str, Any]:
    """matplotlib rcParams implementing the dark-terminal style."""
    p = TERMINAL_PALETTE
    return {
        "figure.facecolor": p["background"],
        "axes.facecolor": p["panel"],
        "savefig.facecolor": p["background"],
        "axes.edgecolor": p["spine"],
        "axes.labelcolor": p["text"],
        "axes.titlecolor": p["phosphor"],
        "text.color": p["text"],
        "xtick.color": p["muted"],
        "ytick.color": p["muted"],
        "grid.color": p["grid"],
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "monospace",
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }


@contextmanager
def apply_terminal_style() -> Iterator[None]:
    """Context manager applying the terminal style to matplotlib plots.

    Raises ``RuntimeError`` with install instructions when matplotlib is
    not available; the SVG writer in this module needs no dependency.
    """
    plt = _load_pyplot()
    with plt.rc_context(terminal_rcparams()):
        yield


def _load_pyplot() -> Any:
    """Import matplotlib (Agg backend) or raise an actionable error."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise RuntimeError(
            "PNG charts need matplotlib, which is optional: install it "
            "with `pip install offline-reinforcement-learning[plots]` "
            "(SVG charts work without it)"
        ) from exc
    return plt


def matplotlib_available() -> bool:
    """True when matplotlib can be imported (PNG backend usable)."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


# --------------------------------------------------------------------------
# chart spec
# --------------------------------------------------------------------------

@dataclass
class Series:
    """One bar or line series over a panel's categories.

    ``errors`` holds symmetric half-widths or ``(low, high)`` pairs (for
    asymmetric bootstrap CIs); ``colors`` optionally overrides the series
    colour per point (used for the per-method bar colours).
    """

    name: str
    values: list[float]
    kind: str = "bar"  # "bar" | "line"
    color: Optional[str] = None
    colors: Optional[list[str]] = None
    errors: Optional[list[Optional[Union[float, tuple[float, float]]]]] = None
    value_labels: bool = True


@dataclass
class Panel:
    """One axes: categories on x, one or more series, terminal title."""

    title: str
    categories: list[str]
    series: list[Series]
    xlabel: str = ""
    ylabel: str = ""
    ylim: Optional[tuple[float, float]] = None


@dataclass
class Chart:
    """A titled row of panels; the unit both renderers consume."""

    title: str
    panels: list[Panel] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.panels:
            raise ValueError("a chart needs at least one panel")
        for panel in self.panels:
            if not panel.categories or not panel.series:
                raise ValueError(f"panel {panel.title!r} has no data")
            for s in panel.series:
                if s.kind not in ("bar", "line"):
                    raise ValueError(f"unknown series kind {s.kind!r}")
                if len(s.values) != len(panel.categories):
                    raise ValueError(
                        f"series {s.name!r} has {len(s.values)} values for "
                        f"{len(panel.categories)} categories")
                if s.errors is not None and len(s.errors) != len(s.values):
                    raise ValueError(f"series {s.name!r} errors misaligned")
                if s.colors is not None and len(s.colors) != len(s.values):
                    raise ValueError(f"series {s.name!r} colors misaligned")
                if not all(math.isfinite(v) for v in s.values):
                    raise ValueError(
                        f"series {s.name!r} contains non-finite values")
                for err in s.errors or []:
                    lo, hi = _error_pair(err)
                    if not (math.isfinite(lo) and math.isfinite(hi)) \
                            or lo < 0 or hi < 0:
                        raise ValueError(
                            f"series {s.name!r} has invalid error bars")


def _series_color(series: Series, index: int) -> str:
    return series.color or _SERIES_CYCLE[index % len(_SERIES_CYCLE)]


def _error_pair(err: Optional[Union[float, tuple[float, float]]]
                ) -> tuple[float, float]:
    if err is None:
        return 0.0, 0.0
    if isinstance(err, tuple):
        return float(err[0]), float(err[1])
    return float(err), float(err)


def _panel_ylim(panel: Panel) -> tuple[float, float]:
    if panel.ylim is not None:
        return panel.ylim
    lows, highs = [0.0], [0.0]
    for s in panel.series:
        for v, e in zip(s.values, s.errors or [None] * len(s.values)):
            lo, hi = _error_pair(e)
            lows.append(v - lo)
            highs.append(v + hi)
    lo, hi = min(lows), max(highs)
    span = hi - lo or 1.0
    return lo - 0.08 * span, hi + 0.14 * span


def _fmt(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


# --------------------------------------------------------------------------
# dependency-free SVG renderer
# --------------------------------------------------------------------------

def chart_to_svg(chart: Chart, panel_width: int = 430,
                 panel_height: int = 340) -> str:
    """Render ``chart`` to a standalone SVG string (no dependencies)."""
    p = TERMINAL_PALETTE
    width = panel_width * len(chart.panels)
    height = panel_height + 44
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family="ui-monospace, Menlo, Consolas, monospace">',
        f'<rect width="{width}" height="{height}" fill="{p["background"]}"/>',
        f'<text x="14" y="26" font-size="14" fill="{p["phosphor"]}">'
        f'$ {escape(chart.title)}</text>',
    ]
    for pi, panel in enumerate(chart.panels):
        parts.append(_panel_svg(panel, pi * panel_width, 36,
                                panel_width, panel_height))
    parts.append("</svg>")
    return "\n".join(parts)


def _panel_svg(panel: Panel, ox: float, oy: float,
               width: int, height: int) -> str:
    p = TERMINAL_PALETTE
    left, right, top, bottom = ox + 58, ox + width - 14, oy + 34, oy + height - 46
    plot_w, plot_h = right - left, bottom - top
    ylo, yhi = _panel_ylim(panel)

    def ypix(v: float) -> float:
        return bottom - (v - ylo) / (yhi - ylo) * plot_h

    out = [
        f'<rect x="{ox + 6}" y="{oy}" width="{width - 12}" '
        f'height="{height - 6}" fill="{p["panel"]}" '
        f'stroke="{p["spine"]}" stroke-width="1"/>',
        f'<text x="{left}" y="{oy + 20}" font-size="11" '
        f'fill="{p["phosphor"]}">{escape(panel.title)}</text>',
    ]
    # gridlines + y ticks
    for i in range(6):
        v = ylo + (yhi - ylo) * i / 5
        y = ypix(v)
        out.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
            f'stroke="{p["grid"]}" stroke-dasharray="3 3"/>'
            f'<text x="{left - 6}" y="{y + 3:.1f}" font-size="9" '
            f'text-anchor="end" fill="{p["muted"]}">{_fmt(v)}</text>')
    if ylo < 0 < yhi:
        out.append(f'<line x1="{left}" y1="{ypix(0):.1f}" x2="{right}" '
                   f'y2="{ypix(0):.1f}" stroke="{p["muted"]}"/>')
    if panel.ylabel:
        cx, cy = ox + 16, (top + bottom) / 2
        out.append(f'<text x="{cx}" y="{cy}" font-size="9" '
                   f'transform="rotate(-90 {cx} {cy})" text-anchor="middle" '
                   f'fill="{p["text"]}">{escape(panel.ylabel)}</text>')

    n = len(panel.categories)
    slot = plot_w / n
    bar_series = [s for s in panel.series if s.kind == "bar"]
    for si, s in enumerate(panel.series):
        color = _series_color(s, si)
        if s.kind == "bar":
            bi = bar_series.index(s)
            bw = min(92.0, slot * 0.72 / max(1, len(bar_series)))
            for i, v in enumerate(s.values):
                x = left + slot * i + slot * 0.14 + bi * bw
                y0, y1 = ypix(max(v, 0.0)), ypix(min(v, 0.0))
                fill = s.colors[i] if s.colors else color
                out.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bw:.1f}" '
                           f'height="{max(1.0, y1 - y0):.1f}" fill="{fill}"/>')
                out.append(_error_svg(x + bw / 2, v, s, i, ypix))
                if s.value_labels:
                    elo, ehi = _error_pair(s.errors[i]) if s.errors else (0, 0)
                    ly = (ypix(v + ehi) - 5 if v >= 0
                          else ypix(v - elo) + 12)
                    out.append(f'<text x="{x + bw / 2:.1f}" y="{ly:.1f}" '
                               f'font-size="9" text-anchor="middle" '
                               f'fill="{p["text"]}">{_fmt(v)}</text>')
        else:  # line
            pts = [(left + slot * (i + 0.5), ypix(v))
                   for i, v in enumerate(s.values)]
            joined = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            out.append(f'<polyline points="{joined}" fill="none" '
                       f'stroke="{color}" stroke-width="2"/>')
            for i, ((x, y), v) in enumerate(zip(pts, s.values)):
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" '
                           f'fill="{p["background"]}" stroke="{color}" '
                           f'stroke-width="2"/>')
                out.append(_error_svg(x, v, s, i, ypix))
                if s.value_labels:
                    out.append(f'<text x="{x:.1f}" y="{y - 8:.1f}" '
                               f'font-size="9" text-anchor="middle" '
                               f'fill="{p["text"]}">{_fmt(v)}</text>')

    step = max(1, math.ceil(n / 12))
    for i, cat in enumerate(panel.categories):
        if i % step:
            continue
        x = left + slot * (i + 0.5)
        out.append(f'<text x="{x:.1f}" y="{bottom + 16}" font-size="9" '
                   f'text-anchor="middle" fill="{p["muted"]}">'
                   f'{escape(cat)}</text>')
    if panel.xlabel:
        out.append(f'<text x="{(left + right) / 2}" y="{bottom + 34}" '
                   f'font-size="9" text-anchor="middle" fill="{p["text"]}">'
                   f'{escape(panel.xlabel)}</text>')
    if len(panel.series) > 1:
        for si, s in enumerate(panel.series):
            ly = top + 12 + si * 15
            out.append(f'<rect x="{right - 92}" y="{ly - 8}" width="10" '
                       f'height="10" fill="{_series_color(s, si)}"/>'
                       f'<text x="{right - 78}" y="{ly + 1}" font-size="9" '
                       f'fill="{p["text"]}">{escape(s.name)}</text>')
    return "\n".join(out)


def _error_svg(x: float, v: float, s: Series, i: int, ypix: Any) -> str:
    if not s.errors:
        return ""
    lo, hi = _error_pair(s.errors[i])
    if lo == 0 and hi == 0:
        return ""
    p = TERMINAL_PALETTE
    y_top, y_bot = ypix(v + hi), ypix(v - lo)
    return (f'<line x1="{x:.1f}" y1="{y_top:.1f}" x2="{x:.1f}" '
            f'y2="{y_bot:.1f}" stroke="{p["text"]}" stroke-width="1.2"/>'
            f'<line x1="{x - 4:.1f}" y1="{y_top:.1f}" x2="{x + 4:.1f}" '
            f'y2="{y_top:.1f}" stroke="{p["text"]}" stroke-width="1.2"/>'
            f'<line x1="{x - 4:.1f}" y1="{y_bot:.1f}" x2="{x + 4:.1f}" '
            f'y2="{y_bot:.1f}" stroke="{p["text"]}" stroke-width="1.2"/>')


# --------------------------------------------------------------------------
# matplotlib renderer (PNG, alternative SVG)
# --------------------------------------------------------------------------

def chart_to_figure(chart: Chart) -> Any:
    """Build a matplotlib Figure for ``chart`` in the terminal style.

    The caller owns the figure (show it in a notebook, or ``savefig``).
    Raises ``RuntimeError`` when matplotlib is not installed.
    """
    plt = _load_pyplot()
    with plt.rc_context(terminal_rcparams()):
        fig, axes = plt.subplots(
            1, len(chart.panels), figsize=(4.4 * len(chart.panels), 3.6),
            squeeze=False)
        fig.suptitle(f"$ {chart.title}", x=0.02, ha="left",
                     color=TERMINAL_PALETTE["phosphor"],
                     fontfamily="monospace", fontsize=12)
        for ax, panel in zip(axes[0], chart.panels):
            _panel_mpl(ax, panel)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _panel_mpl(ax: Any, panel: Panel) -> None:
    p = TERMINAL_PALETTE
    n = len(panel.categories)
    xs = list(range(n))
    bar_series = [s for s in panel.series if s.kind == "bar"]
    for si, s in enumerate(panel.series):
        color = _series_color(s, si)
        errs = None
        if s.errors and any(_error_pair(e) != (0.0, 0.0) for e in s.errors):
            # NaN for missing intervals (e.g. FQE has no CI): matplotlib
            # then draws no cap instead of a misleading zero-width one.
            pairs = [(float("nan"), float("nan")) if e is None
                     else _error_pair(e) for e in s.errors]
            errs = [[lo for lo, _ in pairs], [hi for _, hi in pairs]]
        if s.kind == "bar":
            bi = bar_series.index(s)
            width = 0.72 / max(1, len(bar_series))
            offset = (bi - (len(bar_series) - 1) / 2) * width
            ax.bar([x + offset for x in xs], s.values, width=width,
                   color=s.colors or color, label=s.name,
                   yerr=errs, error_kw={"ecolor": p["text"], "capsize": 3,
                                        "lw": 1.1})
            if s.value_labels:
                span = _panel_ylim(panel)[1] - _panel_ylim(panel)[0]
                for i, (x, v) in enumerate(zip(xs, s.values)):
                    elo, ehi = (_error_pair(s.errors[i])
                                if s.errors else (0.0, 0.0))
                    ly = v + ehi + 0.02 * span if v >= 0 else v - elo - 0.045 * span
                    ax.text(x + offset, ly, _fmt(v), ha="center",
                            fontsize=8, color=p["text"])
        else:
            ax.plot(xs, s.values, color=color, marker="o", lw=2,
                    markerfacecolor=p["background"], label=s.name)
            if errs:
                ax.errorbar(xs, s.values, yerr=errs, color=color, lw=1.1,
                            capsize=3, fmt="none")
            if s.value_labels:
                for x, v in zip(xs, s.values):
                    ax.annotate(_fmt(v), (x, v), textcoords="offset points",
                                xytext=(0, 7), ha="center", fontsize=8,
                                color=p["text"])
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_xticks(xs)
    step = max(1, math.ceil(n / 12))
    ax.set_xticklabels([c if i % step == 0 else ""
                        for i, c in enumerate(panel.categories)])
    ax.set_title(panel.title, loc="left", fontsize=10)
    ax.set_xlabel(panel.xlabel)
    ax.set_ylabel(panel.ylabel)
    ax.set_ylim(*_panel_ylim(panel))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(p["spine"])
    if len(panel.series) > 1:
        ax.legend(frameon=False, fontsize=8)


# --------------------------------------------------------------------------
# saving
# --------------------------------------------------------------------------

def save_chart(chart: Chart, out: PathLike, dpi: int = 200) -> Path:
    """Write ``chart`` to ``out``; format from the suffix (.svg/.png).

    SVG uses the dependency-free writer; PNG needs matplotlib (see the
    module docstring).  Parent directories are created.
    """
    path = Path(out)
    suffix = path.suffix.lower()
    if suffix not in (".svg", ".png"):
        raise ValueError(f"unsupported chart format {suffix!r}; use .svg or .png")
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".svg":
        path.write_text(chart_to_svg(chart), encoding="utf-8")
    else:
        plt = _load_pyplot()
        fig = chart_to_figure(chart)
        try:
            fig.savefig(path, dpi=dpi)
        finally:
            plt.close(fig)
    return path


def save_chart_formats(
    chart: Chart, out_dir: PathLike, stem: str,
    formats: Sequence[str] = ("svg", "png"),
    strict_png: bool = False,
) -> tuple[list[Path], list[str]]:
    """Write ``chart`` as ``<out_dir>/<stem>.<fmt>`` for each format.

    Returns ``(written_paths, warnings)``.  A PNG request without
    matplotlib becomes a warning (SVG still written) unless
    ``strict_png`` is set, in which case it raises ``RuntimeError`` --
    the CLI uses strict mode only when the user explicitly asked for PNG.
    """
    for fmt in formats:
        if fmt not in ("svg", "png"):
            raise ValueError(f"unsupported chart format {fmt!r}")
    if strict_png and "png" in formats and not matplotlib_available():
        # Fail before writing anything, so a strict caller never gets a
        # partial set of files alongside the error.
        raise RuntimeError(
            "PNG skipped: matplotlib is not installed "
            "(pip install offline-reinforcement-learning[plots])")
    written: list[Path] = []
    warnings: list[str] = []
    for fmt in formats:
        if fmt == "png" and not matplotlib_available():
            warnings.append(
                "PNG skipped: matplotlib is not installed "
                "(pip install offline-reinforcement-learning[plots])")
            continue
        written.append(save_chart(chart, Path(out_dir) / f"{stem}.{fmt}"))
    return written, warnings


def _finish(chart: Chart, out: Optional[PathLike]) -> Union[Chart, Path]:
    return chart if out is None else save_chart(chart, out)


def _se(row: Mapping[str, Any]) -> float:
    """Standard error of a mean-return row (std / sqrt(episodes))."""
    episodes = float(row.get("episodes", 0) or 0)
    return float(row["std"]) / math.sqrt(episodes) if episodes else 0.0


# --------------------------------------------------------------------------
# chart builders (plain dicts in, Chart/Path out)
# --------------------------------------------------------------------------

def plot_benchmark(results: Mapping[str, Any],
                   out: Optional[PathLike] = None) -> Union[Chart, Path]:
    """GridWorld return/success and PointMass return panels.

    ``results`` is the dict returned by
    :func:`offline_rl.benchmark.run_benchmark`.  Return error bars are
    +-1 standard error of the mean over the evaluation episodes.
    """
    panels: list[Panel] = []
    for env_name in ("gridworld", "pointmass"):
        rows = results.get(env_name)
        if not rows:
            continue
        names = list(rows)
        panels.append(Panel(
            title=f"./benchmark --env {env_name}  # return",
            categories=names,
            series=[Series(
                name="mean return",
                values=[float(rows[n]["mean_return"]) for n in names],
                colors=[METHOD_COLORS.get(n, TERMINAL_PALETTE["phosphor"])
                        for n in names],
                errors=[_se(rows[n]) for n in names])],
            ylabel="mean return (±1 SE)"))
        if env_name == "gridworld":
            panels.append(Panel(
                title="./benchmark --env gridworld  # success",
                categories=names,
                series=[Series(
                    name="success rate",
                    values=[float(rows[n]["success_rate"]) for n in names],
                    colors=[METHOD_COLORS.get(n, TERMINAL_PALETTE["cyan"])
                            for n in names])],
                ylabel="success rate", ylim=(0.0, 1.08)))
    if not panels:
        raise ValueError("results contain no gridworld/pointmass rows")
    return _finish(Chart("offline-rl benchmark", panels), out)


def plot_ope(
    estimates: Mapping[str, float],
    cis: Optional[Mapping[str, tuple[float, float]]] = None,
    out: Optional[PathLike] = None,
    title: str = "ope --policy iql  # discounted",
) -> Union[Chart, Path]:
    """Bar chart of OPE point estimates with optional bootstrap CIs.

    ``estimates`` maps estimator name to value (e.g. ``{"wis": ..,
    "fqe": .., "dr": ..}``); ``cis`` maps name to ``(low, high)`` and is
    drawn as asymmetric error bars.
    """
    if not estimates:
        raise ValueError("estimates must be non-empty")
    names = list(estimates)
    errors: list[Optional[tuple[float, float]]] = []
    for n in names:
        if cis and n in cis:
            lo, hi = cis[n]
            if not lo <= float(estimates[n]) <= hi:
                raise ValueError(
                    f"CI ({lo}, {hi}) does not bracket estimate "
                    f"{estimates[n]} for {n!r}")
            errors.append((float(estimates[n]) - lo, hi - float(estimates[n])))
        else:
            errors.append(None)
    panel = Panel(
        title=title, categories=[n.upper() for n in names],
        series=[Series(
            name="estimate",
            values=[float(estimates[n]) for n in names],
            colors=[METHOD_COLORS.get(n.lower(), TERMINAL_PALETTE["cyan"])
                    for n in names],
            errors=errors if any(errors) else None)],
        ylabel="estimated discounted return")
    return _finish(Chart("off-policy evaluation", [panel]), out)


def plot_sweep(
    rows: Sequence[Mapping[str, Any]],
    title: str = "sweep  # mean return vs alpha",
    xlabel: str = "alpha",
    out: Optional[PathLike] = None,
) -> Union[Chart, Path]:
    """Line chart of a regularisation sweep (alpha -> mean return +-1 SE).

    ``rows`` are the dicts returned by
    :func:`offline_rl.extensions.pessimism_sweep` or
    :func:`offline_rl.extensions.bc_regularization_path`.
    """
    if not rows:
        raise ValueError("rows must be non-empty")
    panel = Panel(
        title=title,
        categories=[f"{float(r['alpha']):g}" for r in rows],
        series=[Series(
            name="mean return", kind="line",
            values=[float(r["mean_return"]) for r in rows],
            errors=[_se(r) for r in rows])],
        xlabel=xlabel, ylabel="mean return (±1 SE)")
    return _finish(Chart("regularisation sweep", [panel]), out)


def plot_bc_path(rows: Sequence[Mapping[str, Any]],
                 out: Optional[PathLike] = None) -> Union[Chart, Path]:
    """TD3+BC path: return and logged-action deviation vs alpha.

    Smaller alpha = stronger cloning (see
    :func:`offline_rl.extensions.bc_regularization_path`); the deviation
    panel makes that visible next to the return panel.
    """
    if not rows:
        raise ValueError("rows must be non-empty")
    cats = [f"{float(r['alpha']):g}" for r in rows]
    panels = [
        Panel(title="td3+bc  # return vs alpha", categories=cats,
              series=[Series(name="mean return", kind="line",
                             values=[float(r["mean_return"]) for r in rows],
                             errors=[_se(r) for r in rows],
                             color=TERMINAL_PALETTE["magenta"])],
              xlabel="alpha (smaller = stronger cloning)",
              ylabel="mean return (±1 SE)"),
        Panel(title="td3+bc  # deviation from logged actions",
              categories=cats,
              series=[Series(
                  name="mean |a - a_data|", kind="line",
                  values=[float(r["mean_action_deviation"]) for r in rows],
                  color=TERMINAL_PALETTE["cyan"])],
              xlabel="alpha (smaller = stronger cloning)",
              ylabel="mean action deviation"),
    ]
    return _finish(Chart("td3+bc regularisation path", panels), out)


def plot_coverage(diagnostics: Mapping[str, Any],
                  out: Optional[PathLike] = None) -> Union[Chart, Path]:
    """Behavior-action shares and density-ratio quantiles.

    ``diagnostics`` is the dict from
    :func:`offline_rl.extensions.coverage_diagnostics`; the ratio panel
    appears only when a policy was diagnosed.
    """
    panels: list[Panel] = []
    shares = diagnostics.get("action_shares")
    if shares:
        names = sorted(shares, key=lambda k: int(k))
        panels.append(Panel(
            title="dataset  # behavior action shares",
            categories=[f"a={n}" for n in names],
            series=[Series(name="share",
                           values=[float(shares[n]) for n in names],
                           color=TERMINAL_PALETTE["cyan"])],
            ylabel="share of transitions", ylim=(0.0, 1.0)))
    ratio = diagnostics.get("density_ratio")
    if ratio:
        keys = [("p50", "step_ratio_p50"), ("p90", "step_ratio_p90"),
                ("p95", "step_ratio_p95"), ("p99", "step_ratio_p99"),
                ("max", "step_ratio_max")]
        panels.append(Panel(
            title="overlap  # pi(a|s)/mu(a|s) quantiles",
            categories=[k for k, _ in keys],
            series=[Series(name="density ratio",
                           values=[float(ratio[v]) for _, v in keys],
                           color=TERMINAL_PALETTE["amber"])],
            ylabel="per-step density ratio"))
    if not panels:
        raise ValueError("diagnostics contain no action shares or ratios")
    return _finish(Chart("dataset coverage", panels), out)


def plot_weight_distribution(
    weights: Sequence[float],
    bins: int = 24,
    out: Optional[PathLike] = None,
) -> Union[Chart, Path]:
    """Histogram of trajectory importance weights on a log10 axis.

    A heavy right tail (mass at large log10 weight) is the visual
    signature of poor overlap; read it together with the ESS.
    Non-positive weights are excluded and counted in the panel title.
    """
    positive = [float(w) for w in weights if w > 0]
    if not positive:
        raise ValueError("no positive weights to plot")
    if bins < 4:
        raise ValueError("bins must be >= 4")
    logs = [math.log10(w) for w in positive]
    lo, hi = min(logs), max(logs)
    if hi == lo:
        hi = lo + 1.0
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in logs:
        counts[min(bins - 1, int((v - lo) / width))] += 1
    excluded = len(weights) - len(positive)
    note = f"  # {excluded} non-positive excluded" if excluded else ""
    panel = Panel(
        title=f"ope  # trajectory weights{note}",
        categories=[f"{lo + i * width:.1f}" for i in range(bins)],
        series=[Series(name="trajectories",
                       values=[float(c) for c in counts],
                       color=TERMINAL_PALETTE["phosphor"],
                       value_labels=False)],
        xlabel="log10 importance weight", ylabel="trajectories")
    return _finish(Chart("importance weights", [panel]), out)
