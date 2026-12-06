"""Plot the output of init_diagnostics.py.

Usage: python plot_init_diagnostics.py <results.jsonl> <output_prefix>
Writes:
- <prefix>_by_block.png: one row per variant, quantities against block index,
  one line per sigma_w (light to dark blue = small to large sigma_w);
- <prefix>_by_sigma.png: last-block quantities against sigma_w, one line per variant;
- <prefix>_by_sigma.csv: the numbers behind the second figure.
"""

import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FixedLocator,
    FormatStrFormatter,
    MaxNLocator,
    NullLocator,
)

# Quantities that live in [0, 1]; drawn on a fixed 0-1 axis so small wiggles don't look large.
BOUNDED_KEYS = ["token_similarity", "two_sample_abs_c", "rotated_abs_c"]

# Sequential blue ramp, steps 250 to 700 (ordinal: the lightest still clears 2:1 on white).
SIGMA_RAMP = ["#84b9f3", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
# Categorical order, fixed per variant so a variant keeps its colour in every figure.
VARIANT_COLOURS = {
    "D": "#257de0",
    "G": "#f47230",
    "A": "#00b894",
    "C": "#f2a600",
    "E": "#ee7fac",
    "G2": "#008a17",
    "B": "#7f7f7f",
}
TEXT = "#333333"
GRID = "#e6e6e6"

PANELS = [
    ("order_parameter", "order parameter (mean |z|)"),
    ("token_similarity", "token similarity"),
    ("two_sample_abs_c", "|C| between samples"),
    ("rotated_abs_c", "|C| plain vs rotated input"),
    ("grad_norm", "gradient norm per block"),
]


def mean(values):
    if isinstance(values, list):
        return sum(values) / len(values)
    return values


def load(path):
    results = []
    with open(path) as handle:
        for line in handle:
            if line.strip():
                results.append(json.loads(line))
    return results


def group_by_variant(results):
    groups = {}
    for result in results:
        groups.setdefault(result["variant"], []).append(result)
    for variant in groups:
        groups[variant].sort(key=sigma_of)
    return groups


def sigma_of(result):
    return result["sigma_w"]


def style_axis(axis):
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_color("#999999")
    axis.tick_params(colors=TEXT, labelsize=8)


def series(result, key):
    xs = []
    ys = []
    for entry in result["blocks"]:
        if key in entry:
            xs.append(entry["block"])
            ys.append(mean(entry[key]))
    return xs, ys


def ramp_colour(index, count):
    if count == 1:
        return SIGMA_RAMP[4]
    position = round(index * (len(SIGMA_RAMP) - 1) / (count - 1))
    return SIGMA_RAMP[position]


def plot_by_block(groups, path):
    variants = sorted(groups)
    figure, axes = plt.subplots(len(variants), len(PANELS), figsize=(3.2 * len(PANELS), 2.6 * len(variants)), squeeze=False)
    for row, variant in enumerate(variants):
        runs = groups[variant]
        for column, (key, title) in enumerate(PANELS):
            axis = axes[row][column]
            for index, result in enumerate(runs):
                xs, ys = series(result, key)
                axis.plot(xs, ys, color=ramp_colour(index, len(runs)), linewidth=2, marker="o", markersize=4,
                          label=f"σ_w = {result['sigma_w']:g}")
            if key == "grad_norm":
                axis.set_yscale("log")
            else:
                axis.ticklabel_format(axis="y", useOffset=False, style="plain")
            if key in BOUNDED_KEYS:
                axis.set_ylim(0.0, 1.05)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            style_axis(axis)
            axis.set_title(f"{variant}: {title}", fontsize=9, color=TEXT)
            axis.set_xlabel("block (0 = processor input)", fontsize=8, color=TEXT)
        axes[row][0].legend(fontsize=7, frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def swept_sigmas(groups):
    # A and B have no sigma_w (they use Walrus's own init), so their placeholder value
    # gets no tick.
    values = []
    for variant, runs in groups.items():
        if variant in ("A", "B"):
            continue
        for result in runs:
            if result["sigma_w"] not in values:
                values.append(result["sigma_w"])
    values.sort()
    return values


def last_block_value(result, key):
    return mean(result["blocks"][-1][key])


def plot_by_sigma(groups, path):
    figure, axes = plt.subplots(1, len(PANELS), figsize=(3.2 * len(PANELS), 2.8), squeeze=False)
    for column, (key, title) in enumerate(PANELS):
        axis = axes[0][column]
        for variant in sorted(groups):
            runs = groups[variant]
            sigmas = []
            values = []
            for result in runs:
                sigmas.append(result["sigma_w"])
                values.append(last_block_value(result, key))
            axis.plot(sigmas, values, color=VARIANT_COLOURS.get(variant, "#7f7f7f"), linewidth=2, marker="o",
                      markersize=4, label=variant)
        axis.set_xscale("log")
        # Ticks at the swept values only; log axes otherwise print crowded minor labels.
        axis.xaxis.set_major_locator(FixedLocator(swept_sigmas(groups)))
        axis.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.tick_params(axis="x", labelrotation=45)
        if key == "grad_norm":
            axis.set_yscale("log")
        else:
            axis.ticklabel_format(axis="y", useOffset=False, style="plain")
        if key in BOUNDED_KEYS:
            axis.set_ylim(0.0, 1.05)
        style_axis(axis)
        axis.set_title(f"last block: {title}", fontsize=9, color=TEXT)
        axis.set_xlabel("σ_w", fontsize=8, color=TEXT)
    axes[0][0].legend(fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def write_table(groups, path):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        header = ["variant", "sigma_w", "loss"]
        for key, _ in PANELS:
            header.append(key)
        writer.writerow(header)
        for variant in sorted(groups):
            for result in groups[variant]:
                row = [variant, result["sigma_w"], round(result["loss"], 6)]
                for key, _ in PANELS:
                    row.append(round(last_block_value(result, key), 6))
                writer.writerow(row)


def main():
    results = load(sys.argv[1])
    prefix = sys.argv[2]
    groups = group_by_variant(results)
    plot_by_block(groups, f"{prefix}_by_block.png")
    plot_by_sigma(groups, f"{prefix}_by_sigma.png")
    write_table(groups, f"{prefix}_by_sigma.csv")
    print(f"wrote {prefix}_by_block.png, {prefix}_by_sigma.png, {prefix}_by_sigma.csv")


if __name__ == "__main__":
    main()
