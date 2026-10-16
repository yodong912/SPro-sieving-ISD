from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.lines import Line2D


@dataclass(frozen=True)
class SeriesSpec:
    label: str
    y_file: str
    color: str
    marker: str
    linestyle: str = "-"


@dataclass(frozen=True)
class Series:
    label: str
    x: list[float]
    y: list[float]
    color: str
    marker: str
    linestyle: str


SERIES_SPECS = (
    SeriesSpec("BJMM", "T_BJMM_full.txt", "#CC79A7", "s", linestyle="--"),
    SeriesSpec("May-Ozerov", "T_MO_full.txt", "#9467BD", "v", linestyle="--"),
    SeriesSpec("Both-May", "T_BM_full.txt", "#8C564B", "<", linestyle="--"),
    SeriesSpec("SISD-GJN", "T_SISD-GJN_full.txt", "#009E73", "D", linestyle="--"),
    SeriesSpec("SISD-CH-OPT", "T_SISD-HASH-OPT_full.txt", "#F0E442", "^", linestyle="--"),
    
    SeriesSpec("sPRO-GJN", "T_sPRO-GJN_full.txt", "#0072B2", "D"),
    SeriesSpec("MMT", "T_MMT_full.txt", "#E69F00", "o", linestyle="--"),
    SeriesSpec("sPRO-CH", "T_sPRO-CH_full.txt", "#D55E00", "^"),
    SeriesSpec("sPRO-RPC", "T_sPRO-RPC_full.txt", "#009E73", "P"),
    SeriesSpec("SISD-RPC-OPT", "T_SISD-RPC-OPT_full.txt", "#56B4E9", "X", linestyle="--"),
)


def read_values(path: Path) -> list[float]:
    values = [float(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if not values:
        raise ValueError(f"No numeric data found in {path}.")
    return values


def build_rate_axis(num_points: int) -> list[float]:
    return [index / 100 for index in range(1, num_points + 1)]


def load_series(root: Path) -> list[Series]:
    expected_length = 99
    rate_axis = build_rate_axis(expected_length)
    series_list: list[Series] = []

    for spec in SERIES_SPECS:
        y_values = read_values(root / spec.y_file)
        if len(y_values) != expected_length:
            raise ValueError(
                f"{spec.y_file} contains {len(y_values)} points, "
                f"but 99 values are required for R = 0.01, ..., 0.99."
            )
        series_list.append(
            Series(
                label=spec.label,
                x=rate_axis,
                y=y_values,
                color=spec.color,
                marker=spec.marker,
                linestyle=spec.linestyle,
            )
        )
    return series_list


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 13,
            "axes.labelsize": 15,
            "legend.fontsize": 11.5,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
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


def plot_curves(series_list: list[Series], output_prefix: Path) -> None:
    configure_style()

    fig, ax = plt.subplots(figsize=(8.2, 5.4), constrained_layout=True)

    all_y = [value for series in series_list for value in series.y]
    legend_handles: list[Line2D] = []

    for series in series_list:
        ax.plot(
            series.x,
            series.y,
            label=series.label,
            color=series.color,
            linewidth=2.2,
            linestyle=series.linestyle,
            marker=series.marker,
            markersize=5.1,
            markevery=6,
            markerfacecolor="white",
            markeredgewidth=1.05,
            alpha=0.98,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                label=series.label,
                color=series.color,
                linewidth=2.2,
                linestyle=series.linestyle,
                marker=series.marker,
                markersize=6.0,
                markerfacecolor="white",
                markeredgewidth=1.05,
            )
        )

    ax.set_xlabel("Code Rate $R$")
    ax.set_ylabel("Time Exponent $c_T$")
    ax.set_xlim(0.01, 0.99)
    ax.set_ylim(*padded_limits(all_y, pad_ratio=0.08, lower_clip=0.0))
    ax.grid(True, which="major", linestyle=(0, (3, 3)), linewidth=0.7, color="#cfcfcf")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.45, color="#e8e8e8")
    ax.minorticks_on()
    ax.tick_params(direction="in", length=5.0, width=0.9)
    ax.set_xticks([0.1 * i for i in range(1, 10)])
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        handlelength=3.0,
        columnspacing=1.2,
    )

    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    output_prefix = root / "plot_full_distance"
    series_list = load_series(root)
    plot_curves(series_list, output_prefix)
    print(f"Saved figure to {output_prefix.with_suffix('.pdf')} and {output_prefix.with_suffix('.png')}")


if __name__ == "__main__":
    main()
