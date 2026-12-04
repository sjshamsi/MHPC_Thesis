"""
Interactive Plotly charts for the tables made by readers.py.

Every function returns a plotly Figure. Call .show() to draw it, or change it first, for example
fig.update_layout(height=600). Charts can colour by any column (color_by, usually "run") and split into
panels by any column (panel_by, usually "dataset"), so the same function works for one run or many.

Before plotting in a notebook, call setup() once.
"""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots
from readers import (  # readers.py is in this folder
    newest_job_only,
    sorted_step_ranges,
    step_range_label,
)

BLUE = "#2a78d6"
GREY = "#52514e"
LIGHT_GREY = "#c3c2b7"
SHADE = "#f0efec"

# Colours for up to 7 runs (or other groups), always in this order. With more groups, or for
# ordered values such as epochs, colors_for() uses shades of blue from light to dark instead.
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#e34948"]

# Line style for each statistic
DASHES = {"mean": "solid", "median": "dash", "median curve": "dash", "std": "dot"}

# Markers for each statistic: (symbol, hollow)
MARKERS = {"mean": ("circle", False), "median": ("circle", True), "median curve": ("circle", True), "std": ("square", True)}


# ---------------------------------------------------------------- setup and helpers

def setup(renderer="vscode"):
    """Choose how charts are shown. "vscode" saves interactive charts in the notebook."""
    pio.renderers.default = renderer
    pio.templates.default = "simple_white"  # white background and plain axes


def colors_for(values, ordered=False):
    """Give each value a colour, as a dictionary.

    Up to 7 unordered values (such as runs) get distinct colours. Ordered values (such as epochs),
    or more than 7 values, get shades of blue from light to dark.
    """
    values = list(dict.fromkeys(values))  # keep the order, drop repeats
    if not ordered and len(values) <= len(RUN_COLORS):
        return dict(zip(values, RUN_COLORS))
    positions = [0.3 + 0.7 * i / max(len(values) - 1, 1) for i in range(len(values))]
    return dict(zip(values, sample_colorscale("Blues", positions)))


def dots(x, y, name, hover, text=None, customdata=None, hollow=False, symbol="circle", color=BLUE, size=9,
         error=None, show_legend=True):
    """Points without lines. hover is the tooltip, such as "%{text}: %{x:.4g}". hollow=True draws open markers."""
    if hollow:
        symbol = symbol + "-open"
    error_bars = None if error is None else dict(type="data", array=error, color=color, thickness=1.5, width=4)
    return go.Scatter(
        x=x, y=y, mode="markers", name=name, legendgroup=name, showlegend=show_legend,
        text=text, customdata=customdata, error_x=error_bars,
        marker=dict(symbol=symbol, color=color, size=size, line=dict(width=1.5, color=color)),
        hovertemplate=hover + f"<extra>{name}</extra>",  # <extra> shows the trace's name next to the tooltip
    )


def line(x, y, name, hover, dash="solid", color=BLUE, markers=False, show_legend=True):
    """A line. dash can be "solid", "dash" or "dot". markers=True also draws a dot at each point."""
    return go.Scatter(
        x=x, y=y, mode="lines+markers" if markers else "lines", name=name, legendgroup=name,
        showlegend=show_legend, line=dict(color=color, width=2, dash=dash), marker=dict(size=7, color=color),
        hovertemplate=hover + f"<extra>{name}</extra>",
    )


def shade_epochs(fig, windows):
    """Shade ranges of epochs in every panel, such as [(0, 10), (90, 100)] for warmup and cooldown."""
    for start, end in windows or []:
        fig.add_vrect(x0=start, x1=end, fillcolor=SHADE, line_width=0, layer="below", row="all", col="all")


def make_panels(names, ncols=3, shared_x=True, shared_y=False, height_per_row=260, width=1100):
    """Make a grid of panels, one per name. Returns the figure and {name: (row, col)}."""
    names = list(names)
    ncols = min(ncols, len(names))
    nrows = math.ceil(len(names) / ncols)
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[str(n) for n in names], shared_xaxes=shared_x,
                        shared_yaxes=shared_y, vertical_spacing=min(0.08, 0.3 / nrows), horizontal_spacing=0.07)
    positions = {name: (i // ncols + 1, i % ncols + 1) for i, name in enumerate(names)}
    fig.update_layout(width=width, height=max(380, height_per_row * nrows))
    return fig, positions


def check_one_value(df, keys, hint):
    """Raise an error if some rows share the same keys, which usually means the table wasn't filtered enough."""
    if df.duplicated(keys).any():
        raise ValueError(f"More than one value for some {keys}. {hint}")


def run_color(color_by_value, colors, n_groups):
    """Black for a single run (the notebooks' style), otherwise the run's colour."""
    return "black" if n_groups == 1 else colors[color_by_value]


# ---------------------------------------------------------------- scores for one epoch

def plot_by_dataset(scores, statistics=("mean", "median"), compare=None, se_n=None, label="dataset",
                    color_by="run", log_x=True, hline=None, title=None, x_title="VRMSE (lower is better)"):
    """
    Dots for each dataset (or field): one row per dataset, one dot per statistic and run.

    scores: one value per (run, dataset, statistic), so filter it to one split, epoch, field, metric
    and steps first. Filled dots are means and open circles are medians.
    compare: another table in the same shape, drawn as diamonds just below, such as full validation.
    se_n: the number of windows or rollouts; adds mean ± 2 standard errors (2 std / sqrt(se_n)) bars.
    label: "dataset", or "field" to show one row per field as "dataset: field".
    """
    def add_label(df):
        df = df.copy()
        df["label"] = df["dataset"] + ": " + df["field"] if label == "field" else df["dataset"]
        return df

    scores = add_label(scores)
    check_one_value(scores, [color_by, "label", "statistic"], "Filter to one split, epoch, field, metric and steps.")
    groups = list(dict.fromkeys(scores[color_by]))
    colors = colors_for(groups)

    # Order the rows by the first group's first statistic, smallest at the bottom.
    first = scores[(scores[color_by] == groups[0]) & (scores["statistic"] == statistics[0])]
    labels = list(first.sort_values("value")["label"]) + sorted(set(scores["label"]) - set(first["label"]))
    position = {name: i for i, name in enumerate(labels)}

    fig = go.Figure()
    for g, group in enumerate(groups):
        offset = (g - (len(groups) - 1) / 2) * 0.2  # spread the runs out a little
        color = BLUE if len(groups) == 1 else colors[group]
        rows = scores[scores[color_by] == group].set_index(["label", "statistic"])["value"]
        for statistic in statistics:
            values = rows.xs(statistic, level="statistic") if statistic in rows.index.get_level_values(1) else pd.Series(dtype=float)
            y = [position[name] + offset for name in values.index]
            symbol, hollow = MARKERS.get(statistic, ("circle", False))
            error = None
            if se_n and statistic == "mean" and "std" in rows.index.get_level_values(1):
                error = 2 * rows.xs("std", level="statistic").reindex(values.index) / np.sqrt(se_n)
            name = f"{group}: {statistic}" if len(groups) > 1 else statistic + (" ± 2 SE" if error is not None else "")
            fig.add_trace(dots(values, y, name, "%{text}: %{x:.4g}", text=list(values.index), hollow=hollow,
                               symbol=symbol, color=color, error=error, size=8))
        if compare is not None:
            compare_rows = add_label(compare)
            compare_rows = compare_rows[compare_rows[color_by] == group].set_index(["label", "statistic"])["value"]
            for statistic in statistics:
                if statistic not in compare_rows.index.get_level_values(1):
                    continue
                values = compare_rows.xs(statistic, level="statistic")
                y = [position[name] + offset - 0.3 for name in values.index if name in position]
                values = values[[name in position for name in values.index]]
                name = f"{group}: compare {statistic}" if len(groups) > 1 else f"compare: {statistic}"
                fig.add_trace(dots(values, y, name, "%{text}: %{x:.4g}", text=list(values.index), symbol="diamond",
                                   hollow=MARKERS.get(statistic, ("", False))[1], color=run_color(group, colors, len(groups)),
                                   size=7))
    if hline is not None:
        fig.add_vline(x=hline, line_dash="dash", line_color=GREY, line_width=1)
    fig.update_xaxes(type="log" if log_x else "linear", title=x_title, showgrid=True)
    fig.update_yaxes(tickvals=list(range(len(labels))), ticktext=labels, range=[-1, len(labels)], showgrid=True)
    fig.update_layout(title=title, width=800, height=max(400, 25 * len(labels) + 150))
    return fig


def plot_by_field(scores, **options):
    """Like plot_by_dataset, with one row per field ("dataset: field"). Filter out field == "full" first."""
    return plot_by_dataset(scores, label="field", **options)


def plot_metric_panels(scores, metrics=("VRMSE", "NRMSE", "MAE", "PearsonR"), statistics=("mean",), color_by="run",
                       title=None):
    """
    One panel per metric, with the datasets in the same order in each, to see whether the metrics agree.

    scores: one value per (run, dataset, metric, statistic), so filter to one split, epoch, field and steps.
    PearsonR uses a linear axis; the others use log axes.
    """
    check_one_value(scores, [color_by, "dataset", "metric", "statistic"], "Filter to one split, epoch, field and steps.")
    groups = list(dict.fromkeys(scores[color_by]))
    colors = colors_for(groups)
    metrics = [m for m in metrics if m in set(scores["metric"])]
    first = scores[(scores[color_by] == groups[0]) & (scores["metric"] == metrics[0]) & (scores["statistic"] == statistics[0])]
    order = list(first.sort_values("value")["dataset"])

    fig = make_subplots(rows=1, cols=len(metrics), shared_yaxes=True, subplot_titles=metrics)
    for col, metric in enumerate(metrics, start=1):
        for group in groups:
            for statistic in statistics:
                rows = scores[(scores[color_by] == group) & (scores["metric"] == metric) & (scores["statistic"] == statistic)]
                rows = rows.set_index("dataset")["value"].reindex(order)
                symbol, hollow = MARKERS.get(statistic, ("circle", False))
                name = f"{group}: {statistic}" if len(groups) > 1 else statistic
                fig.add_trace(dots(rows, order, name, f"%{{y}}: {metric} " + "%{x:.4g}", hollow=hollow, symbol=symbol,
                                   color=BLUE if len(groups) == 1 else colors[group], show_legend=col == 1), row=1, col=col)
        if metric != "PearsonR":
            fig.update_xaxes(type="log", row=1, col=col)
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True, autorange="reversed")  # the first dataset at the top
    fig.update_layout(title=title, width=330 * len(metrics), height=max(420, 28 * len(order) + 150))
    return fig


# ---------------------------------------------------------------- scores during training

def plot_over_epochs(scores, panel_by="dataset", color_by="run", statistics=("mean", "median"), compare=None,
                     x="epoch", shade=None, log_y=True, log_x=False, hline=None, ncols=3, title=None, y_title="VRMSE"):
    """
    Lines over epochs (or another x column), one panel per value of panel_by.

    scores: filter to one split, field, metric and steps first, so each (panel, colour, statistic, x) has
    one value. Solid lines are means and dashed lines are medians.
    compare: another table drawn as diamonds (filled for means, open for medians), such as spot-checks.
    x: the x column, such as "epoch" or "flops" (see add_flops).
    shade: epoch ranges to shade, such as [(0, 10), (90, 100)].
    hline: draw a dotted line at this y value, such as 1.
    """
    check_one_value(scores, [panel_by, color_by, "statistic", x], "Filter to one split, field, metric and steps.")
    panels = list(dict.fromkeys(scores[panel_by]))
    groups = list(dict.fromkeys(scores[color_by]))
    colors = colors_for(groups, ordered=color_by == "epoch")
    fig, positions = make_panels(panels, ncols)
    shown = set()  # legend entries already added
    x_format = "%{x:.4g}" if pd.api.types.is_numeric_dtype(scores[x]) else "%{x}"  # numbers, or labels such as "3-8"

    for panel in panels:
        row, col = positions[panel]
        for group in groups:
            for statistic in statistics:
                rows = scores[(scores[panel_by] == panel) & (scores[color_by] == group) & (scores["statistic"] == statistic)]
                if len(rows) == 0:
                    continue
                rows = rows.sort_values(x)
                name = f"{group}: {statistic}" if len(groups) > 1 else statistic
                fig.add_trace(line(rows[x], rows["value"], name, f"{panel}, {x} {x_format}: " + "%{y:.4g}",
                                   dash=DASHES.get(statistic, "solid"),
                                   color=colors[group] if len(groups) > 1 or color_by == "epoch" else BLUE,
                                   show_legend=name not in shown), row=row, col=col)
                shown.add(name)
            if compare is not None:
                for statistic in statistics:
                    rows = compare[(compare[panel_by] == panel) & (compare[color_by] == group) & (compare["statistic"] == statistic)]
                    if len(rows) == 0:
                        continue
                    name = f"{group}: compare {statistic}" if len(groups) > 1 else f"compare: {statistic}"
                    fig.add_trace(dots(rows[x], rows["value"], name, f"{panel}, {x} {x_format}: " + "%{y:.4g}",
                                       symbol="diamond", hollow=MARKERS.get(statistic, ("", False))[1],
                                       color=run_color(group, colors, len(groups)), size=7, show_legend=name not in shown),
                                  row=row, col=col)
                    shown.add(name)

    shade_epochs(fig, shade)
    if hline is not None:
        fig.add_hline(y=hline, line_dash="dot", line_color=GREY, line_width=1, row="all", col="all")
    fig.update_yaxes(type="log" if log_y else "linear", showgrid=True)
    fig.update_xaxes(type="log" if log_x else "linear", showgrid=True)
    fig.update_xaxes(title=x, row=max(r for r, _ in positions.values()))
    fig.update_yaxes(title=y_title, col=1)
    fig.update_layout(title=title)
    return fig


def plot_overall_over_epochs(overall_scores, statistics=("mean", "median"), compare=None, **options):
    """
    The equal-weight average over datasets (from readers.overall), one panel per statistic.

    Takes the same options as plot_over_epochs, such as shade, hline and log_y.
    """
    data = overall_scores[overall_scores["statistic"].isin(statistics)]  # one panel for each statistic asked for
    data = data.assign(panel=data["statistic"])
    compare = compare.assign(panel=compare["statistic"]) if compare is not None else None
    fig = plot_over_epochs(data, panel_by="panel", statistics=statistics, compare=compare, ncols=len(statistics), **options)
    fig.update_layout(height=420)
    return fig


def add_flops(scores, metadata):
    """
    Add a "flops" column: the training FLOPs used by each epoch, from readers.read_metadata.

    FLOPs between checkpoints are filled in with a straight line, which is exact when every epoch costs
    the same. Use plot_over_epochs(..., x="flops", log_x=True) to compare runs by compute.
    """
    parts = []
    for run, rows in scores.groupby("run"):
        known = metadata[metadata["run"] == run].sort_values("epoch")
        epochs = np.concatenate([[0], known["epoch"].to_numpy()])
        flops = np.concatenate([[0], known["flops"].to_numpy()])
        parts.append(rows.assign(flops=np.interp(rows["epoch"], epochs, flops)))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- rollouts: step ranges and curves

def plot_step_ranges(scores, panel_by="dataset", color_by="run", statistics=("mean", "median"), ncols=3, title=None):
    """
    How the error grows over a rollout, using the loss-dict step ranges (such as steps 3-8).

    scores: filter to one split, epoch, field and metric first. "all" is left out.
    """
    data = scores[scores["steps"] != "all"]
    ranges = sorted_step_ranges(data["steps"])
    labels = [step_range_label(r) for r in ranges]
    data = data.assign(step_label=data["steps"].map(dict(zip(ranges, labels))))
    data["order"] = data["steps"].map({r: i for i, r in enumerate(ranges)})
    fig = plot_over_epochs(data.sort_values("order"), panel_by=panel_by, color_by=color_by, statistics=statistics,
                           x="step_label", hline=1, ncols=ncols, title=title)
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=labels, title=None)
    fig.update_traces(mode="lines+markers")
    return fig


def plot_curves(time_logs, panel_by="dataset", color_by="run", statistics=("mean",), last_step=None, log_y=True,
                hline=1, ncols=3, title=None):
    """
    Time-log curves: the error at each rollout step, one panel per value of panel_by.

    time_logs: filter to one split, field and metric, and to one epoch unless color_by="epoch".
    Use color_by="epoch" to compare epochs (light to dark blue), or "field" to compare fields.
    last_step: only show steps 1 to last_step.
    """
    data = time_logs if last_step is None else time_logs[time_logs["step"] <= last_step]
    return plot_over_epochs(data, panel_by=panel_by, color_by=color_by, statistics=statistics, x="step",
                            log_y=log_y, hline=hline, ncols=ncols, title=title)


def plot_log_heatmap(table, title=None, x_title=None, y_title=None, zmin=0.01, zmax=100, height=None):
    """
    A heatmap of a table (rows on the y-axis, columns on the x-axis), coloured on a log scale.

    Values outside zmin to zmax get the end colours, so a blow-up doesn't hide everything else.
    Hovering shows the real value.
    """
    clipped = table.astype(float).clip(zmin, zmax)
    ticks = list(range(int(np.floor(np.log10(zmin))), int(np.ceil(np.log10(zmax))) + 1))
    fig = go.Figure(go.Heatmap(
        z=np.log10(clipped), x=[str(c) for c in table.columns], y=[str(i) for i in table.index], customdata=table,
        colorscale="Blues", zmin=np.log10(zmin), zmax=np.log10(zmax),
        colorbar=dict(title="value", tickvals=ticks, ticktext=[f"{10 ** t:g}" for t in ticks]),
        hovertemplate="%{y}, %{x}: %{customdata:.4g}<extra></extra>",
    ))
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=y_title, autorange="reversed")  # the first row at the top
    fig.update_layout(title=title, width=1000, height=height or max(400, 16 * len(table) + 150))
    return fig


# ---------------------------------------------------------------- SLURM .out tables

def plot_training_loss(phases, per_gpu=True, color_by="run", shade=None, log_y=True, title="Training loss"):
    """
    Each epoch's training loss from .out: a dot per GPU (per_gpu=True) and a line for their average.

    Repeated epochs keep the newest job. The loss is 100 x the MAE of the normalised one-step changes.
    """
    losses = newest_job_only(phases[(phases["phase"] == "training") & (phases["event"] == "end")], ["run", "epoch"])
    groups = list(dict.fromkeys(losses[color_by]))
    colors = colors_for(groups)
    fig = go.Figure()
    for group in groups:
        rows = losses[losses[color_by] == group]
        average = rows.groupby("epoch")["value"].mean()
        color = BLUE if len(groups) == 1 else colors[group]
        if per_gpu:
            fig.add_trace(dots(rows["epoch"], rows["value"], f"{group}: one GPU" if len(groups) > 1 else "one GPU",
                               "epoch %{x}: %{y:.4f}", size=4, color=color))
        fig.add_trace(line(average.index, average, f"{group}: average" if len(groups) > 1 else "average of the GPUs",
                           "epoch %{x}: %{y:.4f}", color=color))
    shade_epochs(fig, shade)
    fig.update_yaxes(type="log" if log_y else "linear", title="training loss (100 x MAE)", showgrid=True)
    fig.update_xaxes(title="epoch", showgrid=True)
    fig.update_layout(title=title, width=850, height=450)
    return fig


def plot_job_timeline(phases, title="When each epoch started training"):
    """Each epoch's training start against the date, coloured by run and job. Gaps are time in the queue."""
    starts = phases[(phases["phase"] == "training") & (phases["event"] == "start")]
    starts = starts.groupby(["run", "job", "epoch"], as_index=False)["time"].min()
    starts["label"] = starts["run"] + ", job " + starts["job"]
    colors = colors_for(list(dict.fromkeys(starts["label"])))
    fig = go.Figure()
    for label, rows in starts.groupby("label", sort=False):
        fig.add_trace(dots(rows["time"], rows["epoch"], label, "%{x}: epoch %{y}", color=colors[label], size=6))
    fig.update_xaxes(title="date", showgrid=True)
    fig.update_yaxes(title="epoch", showgrid=True)
    fig.update_layout(title=title, width=950, height=450)
    return fig


def plot_batch_timing(batches, skip_first=True, title="Average time per logged micro-batch"):
    """
    Stacked bars of the average time per micro-batch for each dataset: loading data, forward and backward.

    One panel per run. skip_first leaves out each epoch's first batch, which is much slower. The
    optimiser time is left out: logged batches don't include an optimiser step when log_interval is a
    multiple of the gradient accumulation steps.
    """
    data = batches[batches["batch"] > 1] if skip_first else batches
    parts = {"data_s": ("loading data", LIGHT_GREY), "fwd_s": ("forward", BLUE), "bw_s": ("backward", "#eb6834")}
    runs = list(dict.fromkeys(data["run"]))
    fig = make_subplots(rows=len(runs), cols=1, subplot_titles=runs, shared_xaxes=True)
    for r, run in enumerate(runs, start=1):
        averages = data[data["run"] == run].groupby("dataset")[list(parts)].mean()
        averages = averages.loc[averages.sum(axis=1).sort_values().index]
        for column, (name, color) in parts.items():
            fig.add_trace(go.Bar(x=averages[column], y=averages.index, orientation="h", name=name, marker_color=color,
                                 legendgroup=name, showlegend=r == 1,
                                 hovertemplate=f"{run}, " + "%{y}, " + name + ": %{x:.3f} s<extra></extra>"), row=r, col=1)
    fig.update_layout(barmode="stack", title=title, width=900, height=max(400, 330 * len(runs)))
    fig.update_xaxes(title="seconds", showgrid=True, row=len(runs))
    return fig


def plot_memory(batches, color_by="run", title="Peak GPU memory of each logged micro-batch (GB)"):
    """Box plots of peak GPU memory for each dataset, with one box per run."""
    groups = list(dict.fromkeys(batches[color_by]))
    colors = colors_for(groups)
    fig = go.Figure()
    for group in groups:
        rows = batches[batches[color_by] == group]
        fig.add_trace(go.Box(x=rows["dataset"], y=rows["mem_GB"], name=str(group), boxpoints=False,
                             marker_color=BLUE if len(groups) == 1 else colors[group]))
    fig.update_layout(boxmode="group", title=title, width=900, height=450)
    fig.update_yaxes(title="GB", showgrid=True)
    return fig


def plot_phase_minutes(durations, phases=("training", "valid", "rollout valid"), title="Minutes in each phase"):
    """
    Stacked bars of the minutes spent in each phase of each epoch, one panel per run.

    durations: from readers.phase_durations (use readers.newest_job_only for repeated epochs).
    """
    colors = dict(zip(phases, RUN_COLORS))
    runs = list(dict.fromkeys(durations["run"]))
    fig = make_subplots(rows=len(runs), cols=1, subplot_titles=runs, shared_xaxes=True)
    for r, run in enumerate(runs, start=1):
        for phase in phases:
            rows = durations[(durations["run"] == run) & (durations["phase"] == phase)]
            fig.add_trace(go.Bar(x=rows["epoch"], y=rows["minutes"], name=phase, marker_color=colors[phase],
                                 legendgroup=phase, showlegend=r == 1,
                                 hovertemplate=f"{run}, epoch " + "%{x}, " + phase + ": %{y:.1f} min<extra></extra>"),
                          row=r, col=1)
    fig.update_layout(barmode="stack", title=title, width=1000, height=max(420, 300 * len(runs)))
    fig.update_xaxes(title="epoch", showgrid=True, row=len(runs))
    fig.update_yaxes(title="minutes", showgrid=True)
    return fig


def plot_rollouts_strip(scores, epoch, kind="rollout_valid", color_by="run", log_y=True, title=None):
    """
    Every rollout's score at one epoch (one dot per rollout), with a box per dataset and run.

    scores: from read_out_files. Hovering shows the rollout's GPU and batch, which identify it.
    """
    data = scores[(scores["kind"] == kind) & (scores["epoch"] == epoch)]
    groups = list(dict.fromkeys(data[color_by]))
    colors = colors_for(groups)
    fig = go.Figure()
    for group in groups:
        rows = data[data[color_by] == group]
        fig.add_trace(go.Box(
            x=rows["dataset"], y=rows["vrmse"], name=str(group), boxpoints="all", jitter=0.5, pointpos=0,
            marker=dict(size=4, color=BLUE if len(groups) == 1 else colors[group]), line=dict(width=1),
            fillcolor="rgba(0,0,0,0)", customdata=np.stack([rows["rank"], rows["batch"]], axis=1),
            hovertemplate="%{x}, GPU %{customdata[0]}, batch %{customdata[1]}: %{y:.4g}<extra></extra>",
        ))
    fig.add_hline(y=1, line_dash="dot", line_color=GREY, line_width=1)
    fig.update_yaxes(type="log" if log_y else "linear", title="VRMSE (one score per rollout)", showgrid=True)
    fig.update_layout(boxmode="group", title=title or f"Every rollout at epoch {epoch}", width=1000, height=480)
    return fig


def plot_rollout_heatmap(scores, dataset, run=None, kind="rollout_valid", title=None):
    """
    Each rollout's score at each epoch for one dataset, to see whether the same rollouts stay hard.

    A rollout is identified by its GPU and batch, which stay the same while the number of GPUs, the
    batch size and the validation cap don't change. Rows are sorted by their median, hardest at the top.
    """
    data = scores[(scores["kind"] == kind) & (scores["dataset"] == dataset)]
    if run is not None:
        data = data[data["run"] == run]
    data = newest_job_only(data, ["run", "epoch"])
    data = data.assign(rollout="GPU " + data["rank"].astype(str) + ", batch " + data["batch"].astype(str))
    table = data.pivot_table(index="rollout", columns="epoch", values="vrmse", aggfunc="first")
    table = table.loc[table.median(axis=1).sort_values(ascending=False).index]
    return plot_log_heatmap(table, title=title or f"{dataset}: each rollout's VRMSE at each epoch", x_title="epoch")


# ---------------------------------------------------------------- W&B

def plot_wandb_series(wandb_rows, keys=("lr",), color_by="run", log_y=False, shade=None, title=None):
    """W&B values over steps (epochs), one panel per key, such as "lr" or "param_norm"."""
    data = wandb_rows[wandb_rows["key"].isin(keys)]
    data = data.drop_duplicates(["run", "key", "step"], keep="last").assign(statistic="value", epoch=data["step"])
    fig = plot_over_epochs(data, panel_by="key", color_by=color_by, statistics=("value",), log_y=log_y, shade=shade,
                           ncols=min(3, len(keys)), title=title, y_title="value")
    return fig
