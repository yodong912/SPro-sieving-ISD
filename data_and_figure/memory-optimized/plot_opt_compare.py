from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D

@dataclass(frozen=True)
class CurveSpec:
    label: str
    x_file: str
    y_file: str
    color: str
    marker: str
    linestyle: object = "-"
    swap_axes: bool = False


@dataclass(frozen=True)
class CurveData:
    label: str
    x: list[float]
    y: list[float]
    color: str
    marker: str
    linestyle: object


@dataclass(frozen=True)
class HighlightSpec:
    y: float
    pro_labels: tuple[str, ...]
    sisd_labels: tuple[str, ...]
    text: str
    text_xy: tuple[float, float]
    arrow_xy: tuple[float, float]

SS_CH = CurveSpec("sPRO-CH-OPT", "sPRO-CH-OPT_c_T.txt", "sPRO-CH-OPT_c_M.txt", "#CC79A7", "^")
SS_RPC = CurveSpec("sPRO-RPC-OPT", "sPRO-RPC-OPT_c_T.txt", "sPRO-RPC-OPT_c_M.txt", "#D55E00", "P")
SS_GJN = CurveSpec("sPRO-GJN-OPT", "sPRO-GJN-OPT_c_T.txt", "sPRO-GJN-OPT_c_M.txt", "#56B4E9", "X")
SISD_GJN = CurveSpec("SISD-GJN", "SISD-GJN_c_T.txt", "SISD-GJN_c_M.txt", "#0072B2", "o", linestyle=(0, (5, 2)))
SISD_CH = CurveSpec("SISD-HASH-OPT", "SISD-HASH-OPT_c_T.txt", "SISD-HASH-OPT_c_M.txt", "#E69F00", "s", linestyle=(0, (5, 2)))
SISD_RPC = CurveSpec("SISD-RPC-OPT", "SISD-RPC-OPT_c_T.txt", "SISD-RPC-OPT_c_M.txt", "#009E73", "D", linestyle=(0, (5, 2)))

RIGHT_PANEL = (
    SS_CH,
    SS_RPC,
    SS_GJN,
    SISD_GJN,
    SISD_CH,
    SISD_RPC,
)

LEGEND_ORDER = (
    SS_GJN,
    SS_CH,
    SS_RPC,
    SISD_GJN,
    SISD_CH,
    SISD_RPC,
)

HIGHLIGHTS = (
    HighlightSpec(
        y=0.04,
        pro_labels=("sPRO-RPC-OPT", "sPRO-CH-OPT"),
        sisd_labels=("SISD-RPC-OPT", "SISD-HASH-OPT"),
        text="", 
        text_xy=(0.1115, 0.062),
        arrow_xy=(0.1040, 0.040),
    ),
    HighlightSpec(
        y=0.015,
        pro_labels=("sPRO-GJN-OPT",),
        sisd_labels=("SISD-RPC-OPT", "SISD-HASH-OPT"),
        text="", 
        text_xy=(0.0988, 0.023),
        arrow_xy=(0.1127, 0.015),
    ),
)


def read_values(path: Path) -> list[float]:
    values = [float(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if not values:
        raise ValueError(f"No numeric data found in {path}.")
    return values


def sort_pairs(x_values: list[float], y_values: list[float]) -> tuple[list[float], list[float]]:
    ordered_pairs = sorted(zip(x_values, y_values))
    sorted_x, sorted_y = zip(*ordered_pairs)
    return list(sorted_x), list(sorted_y)


def load_curve(root: Path, spec: CurveSpec) -> CurveData:
    raw_x = read_values(root / spec.x_file)
    raw_y = read_values(root / spec.y_file)
    if len(raw_x) != len(raw_y):
        raise ValueError(
            f"Mismatched lengths for {spec.label}: "
            f"{spec.x_file} has {len(raw_x)} values while "
            f"{spec.y_file} has {len(raw_y)} values."
        )

    if spec.swap_axes:
        raw_x, raw_y = raw_y, raw_x

    x_values, y_values = sort_pairs(raw_x, raw_y)
    return CurveData(
        label=spec.label,
        x=x_values,
        y=y_values,
        color=spec.color,
        marker=spec.marker,
        linestyle=spec.linestyle,
    )


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 12.5,
            "axes.labelsize": 15,
            "axes.titlesize": 14,
            "legend.fontsize": 10.5,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.linewidth": 0.9,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def padded_limits(values: list[float], pad_ratio: float, lower_clip: float | None = None) -> tuple[float, float]:
    v_min = min(values)
    v_max = max(values)
    span = v_max - v_min
    pad = span * pad_ratio if span else pad_ratio
    lower = v_min - pad
    upper = v_max + pad
    if lower_clip is not None:
        lower = max(lower_clip, lower)
    return lower, upper


def interpolate_x_at_y(curve: CurveData, y_target: float) -> float:
    points = sorted(zip(curve.y, curve.x))
    for (y0, x0), (y1, x1) in zip(points, points[1:]):
        if y0 <= y_target <= y1:
            if y0 == y1:
                return (x0 + x1) / 2
            return x0 + (y_target - y0) * (x1 - x0) / (y1 - y0)
    raise ValueError(f"{curve.label} does not cover c_M={y_target}.")


def make_legend_handles() -> list[Line2D]:
    handles: list[Line2D] = []
    for spec in LEGEND_ORDER:
        handles.append(
            Line2D(
                [0],
                [0],
                label=spec.label,
                color=spec.color,
                linewidth=2.15,
                linestyle=spec.linestyle,
                marker=spec.marker,
                markersize=6.0,
                markerfacecolor="white",
                markeredgewidth=1.0,
                dash_capstyle="butt",
            )
        )
    return handles


def plot_panel(ax: plt.Axes, curves: list[CurveData], title: str) -> None:
    for curve in curves:
        ax.plot(
            curve.x,
            curve.y,
            color=curve.color,
            linewidth=2.15,
            linestyle=curve.linestyle,
            marker=curve.marker,
            markersize=5.8,
            markerfacecolor="white",
            markeredgewidth=1.0,
            alpha=0.98,
        )

    ax.set_title(title, pad=14)
    ax.set_xlabel("Time Exponent $c_T$")
    ax.set_ylabel("Memory Exponent $c_M$")
    ax.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.7, color="#cfcfcf")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.45, color="#e8e8e8")
    ax.minorticks_on()
    ax.tick_params(direction="in", length=4.8, width=0.9)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.005))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.01))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.02f"))


def mark_highlights(ax: plt.Axes, curves: list[CurveData]) -> None:
    curves_by_label = {curve.label: curve for curve in curves}
    _, x_max = ax.get_xlim()

    for highlight in HIGHLIGHTS:
        ax.axhline(
            highlight.y,
            color="#4d4d4d",
            linewidth=1.0,
            linestyle=(0, (2, 2)),
            alpha=0.7,
            zorder=1,
        )
        ax.text(
            x_max - 0.0002,
            highlight.y + 0.0012,
            f"$c_M={highlight.y:.3f}$",
            ha="right",
            va="bottom",
            fontsize=9.8,
            color="#333333",
        )

        for label in highlight.sisd_labels:
            curve = curves_by_label[label]
            x_value = interpolate_x_at_y(curve, highlight.y)
            ax.scatter(
                [x_value],
                [highlight.y],
                s=62,
                marker=curve.marker,
                facecolors="white",
                edgecolors="#222222",
                linewidths=1.25,
                zorder=6,
            )

        for label in highlight.pro_labels:
            curve = curves_by_label[label]
            x_value = interpolate_x_at_y(curve, highlight.y)
            ax.scatter(
                [x_value],
                [highlight.y],
                s=74,
                marker=curve.marker,
                facecolors=curve.color,
                edgecolors="white",
                linewidths=1.0,
                zorder=7,
            )

        ax.annotate(
            highlight.text,
            xy=highlight.arrow_xy,
            xytext=highlight.text_xy,
            ha="left",
            va="center",
            fontsize=9.8,
            linespacing=1.12,
            color="#222222",
            bbox={
                "boxstyle": "round,pad=0.24",
                "facecolor": "white",
                "edgecolor": "#666666",
                "linewidth": 0.7,
                "alpha": 0.92,
            },
        )


def plot_tmto(root: Path, output_prefix: Path) -> None:
    configure_style()

    right_curves = [load_curve(root, spec) for spec in RIGHT_PANEL]

    all_x = [value for curve in right_curves for value in curve.x]
    all_y = [value for curve in right_curves for value in curve.y]
    x_limits = padded_limits(all_x, pad_ratio=0.04)
    y_limits = padded_limits(all_y, pad_ratio=0.08, lower_clip=0.0)

    fig, ax = plt.subplots(figsize=(7.2, 6.4), constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.13, top=0.78)

    plot_panel(ax, right_curves, "Compared with SISD Variants in [DEEK24]")
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    mark_highlights(ax, right_curves)

    fig.legend(
        handles=make_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=3,
        frameon=False,
        handlelength=3.6,
        columnspacing=1.2,
    )

    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    output_prefix = root / "plot_opt_compare"
    plot_tmto(root, output_prefix)
    print(f"Saved figure to {output_prefix.with_suffix('.pdf')} and {output_prefix.with_suffix('.png')}")


if __name__ == "__main__":
    main()
