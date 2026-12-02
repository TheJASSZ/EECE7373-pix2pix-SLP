"""summary.json, summary.md and the chain-length curves figure, written from each method's metrics.json."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from viewgan.evaluate import CHAIN_LENGTH, METRICS  # noqa: E402
from viewgan.methods import METHODS  # noqa: E402
from viewgan.profiles import Profile  # noqa: E402
from viewgan.utils import save_json  # noqa: E402

GROUPS = ("seen", "unseen")
METRIC_LABELS = {
    "psnr": "PSNR, dB (higher is better)",
    "ssim": "SSIM (higher is better)",
    "lpips": "LPIPS (lower is better)",
    "same_toy_acc": "same-toy accuracy (higher is better)",
}
SHORT_LABELS = {"psnr": "PSNR dB, higher better", "ssim": "SSIM, higher better",
                "lpips": "LPIPS, lower better", "same_toy_acc": "same toy, higher better"}
# Validated categorical slots 1-4 (dataviz reference palette), in fixed method order.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SERIES_MARKERS = ["o", "s", "^", "D"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _curve_summary(curve: list[float]) -> dict:
    return {"k1": curve[0], f"k{len(curve)}": curve[-1], "mean": sum(curve) / len(curve), "curve": curve}


def method_entry(metrics: dict) -> dict:
    entry = {
        "description": metrics["description"],
        "eval_mode": metrics["eval_mode"],
        "train_steps": metrics["train"]["step"],
        "train_seconds": metrics["train"]["train_seconds"],
        "steps_per_sec": metrics["train"]["steady_steps_per_sec"],
        "samples": metrics["samples"],
    }
    for group in GROUPS:
        g = metrics[group]
        entry[group] = {m: _curve_summary(g[m]) for m in METRICS}
        entry[group]["source_same_toy_acc"] = g["source_same_toy_acc"]
        entry[group]["n_sources"] = g["n_sources"]
    return entry


def _seconds_per_sample(train: dict) -> float:
    return 1.0 / (train["steady_steps_per_sec"] * train["batch_size"])


def estimate_seconds(method_metrics: dict[str, dict], classifier: dict | None, method_names: list[str],
                     target: Profile, step_seconds: dict[str, float] | None = None) -> dict:
    """Wall time of `target` from the throughput measured in these runs.

    `step_seconds` holds seconds per step timed at the target's batch size, where the GPU had room
    for it. Otherwise training time is scaled linearly by samples (steps x batch) from the runs'
    own batch size; a larger batch usually runs faster per sample, so that overestimates. Methods
    not run yet borrow the slowest measured one. Data download and preparation are not included.
    """
    per_method = {}
    for name, m in method_metrics.items():
        steps = METHODS[name].train_steps(target.train_steps)
        if step_seconds and name in step_seconds:
            train = steps * step_seconds[name]
        else:
            train = steps * target.batch_size * _seconds_per_sample(m["train"])
        n_eval = sum(m[g]["n_sources"] for g in GROUPS)
        eval_per_source = m["eval_seconds"] / n_eval
        per_method[name] = train + eval_per_source * target.eval_sources * len(GROUPS)
    if not per_method:
        return {}
    slowest = max(per_method.values())
    per_method = {n: per_method.get(n, slowest) for n in method_names}
    total = sum(per_method.values())
    if classifier and classifier["train"]["steady_steps_per_sec"]:
        per_sample = _seconds_per_sample(classifier["train"])
        per_method["_classifier"] = target.classifier_steps * target.classifier_batch_size * per_sample
        total += per_method["_classifier"]
    return {"profile": target.name, "total_seconds": total, "total_hours": total / 3600, "per_part_seconds": per_method,
            "basis": "timed at target batch size" if step_seconds else "scaled linearly from this run's batch size"}


def plot_curves(method_metrics: dict[str, dict], method_names: list[str], path: Path) -> Path:
    ks = list(range(1, CHAIN_LENGTH + 1))
    fig, axes = plt.subplots(len(GROUPS), len(METRICS), figsize=(15, 7), dpi=150)
    for row, group in enumerate(GROUPS):
        for col, metric in enumerate(METRICS):
            ax = axes[row][col]
            for slot, name in enumerate(method_names):
                if name not in method_metrics:
                    continue  # colour follows the method, so a missing method leaves its slot empty
                ax.plot(ks, method_metrics[name][group][metric], color=SERIES_COLORS[slot],
                        marker=SERIES_MARKERS[slot], markersize=5, linewidth=1.25,
                        markeredgecolor="white", markeredgewidth=0.8, label=name)
            ax.set_title(f"{group} objects: {SHORT_LABELS[metric]}", fontsize=8.5, color=INK, loc="left")
            ax.grid(True, color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=INK_2, labelsize=7.5)
            ax.set_xticks(ks)
            if row == len(GROUPS) - 1:
                ax.set_xlabel("chain length k (turn of k x 20 degrees)", fontsize=8, color=INK_2)
    for row, group in enumerate(GROUPS):
        _direct_labels(axes[row][0], method_metrics, method_names, group, METRICS[0])
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8.5,
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def _direct_labels(ax, method_metrics, method_names, group, metric) -> None:
    """Name each line at its right end, nudged apart so labels never overlap."""
    ends = sorted((method_metrics[n][group][metric][-1], n) for n in method_names if n in method_metrics)
    lo, hi = ax.get_ylim()
    gap = 0.07 * (hi - lo)
    placed: list[float] = []
    for y, name in ends:
        y_text = max(y, placed[-1] + gap) if placed else y
        placed.append(y_text)
        ax.annotate(name, xy=(CHAIN_LENGTH, y), xytext=(CHAIN_LENGTH + 0.25, y_text), fontsize=6.5,
                    color=INK_2, va="center", annotation_clip=False)
    ax.set_xlim(0.6, CHAIN_LENGTH + 2.6)


def _fmt(x: float) -> str:
    return f"{x:.3f}" if abs(x) < 10 else f"{x:.2f}"


def write_summary(out_dir: Path, profile: Profile, seed: int, method_names: list[str],
                  method_metrics: dict[str, dict], classifier: dict | None, estimate: dict) -> dict:
    out_dir = Path(out_dir)
    ordered = [n for n in method_names if n in method_metrics]
    missing = [n for n in method_names if n not in method_metrics]
    curves = plot_curves(method_metrics, method_names, out_dir / "chain_curves.png")
    summary = {
        "profile": profile.name,
        "seed": seed,
        "chain_lengths": list(range(1, CHAIN_LENGTH + 1)),
        "turn_degrees_per_step": 20,
        "metrics": {"psnr": "dB vs true view", "ssim": "vs true view", "lpips": "AlexNet LPIPS vs true view",
                    "same_toy_acc": "object classifier still predicts the source object"},
        "classifier_holdout_acc": classifier["holdout_acc"] if classifier else None,
        "methods": {n: method_entry(method_metrics[n]) for n in ordered},
        "missing_methods": missing,
        "chain_curves": curves.name,
        "full_profile_estimate": estimate,
    }
    save_json(out_dir / "summary.json", summary)

    lines = [f"# ViewGAN results: profile `{profile.name}`, seed {seed}", ""]
    lines += [profile.report_note, ""]
    lines += [
        "Each source view is turned k azimuth steps of 20 degrees (k = 1..9, up to 180 degrees). Chained methods",
        "make k single-step calls, each on the previous output; the upper bound makes one direct call.",
        "Metrics compare with the exact true view. *Same toy*: the object classifier still names the source object.",
        "",
    ]
    if classifier:
        lines += [f"Object classifier accuracy on held-out real views: {classifier['holdout_acc']:.3f}", ""]
    lines += [f"![error vs chain length]({curves.name})", ""]
    for group in GROUPS:
        lines += [f"## {group.capitalize()} objects", "",
                  "| method | eval | PSNR k=1 | PSNR k=9 | SSIM k=1 | SSIM k=9 | LPIPS k=1 | LPIPS k=9 "
                  "| same toy k=1 | same toy k=9 | same toy (real source) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in ordered:
            g = method_metrics[n][group]
            cells = [_fmt(g[m][i]) for m in METRICS for i in (0, -1)]
            lines.append(f"| {n} | {method_metrics[n]['eval_mode']} | " + " | ".join(cells)
                         + f" | {_fmt(g['source_same_toy_acc'])} |")
        lines.append("")
        for metric in METRICS:
            lines += [f"{METRIC_LABELS[metric]} by chain length, {group} objects:", "",
                      "| method | " + " | ".join(f"k={k}" for k in range(1, CHAIN_LENGTH + 1)) + " |",
                      "|---|" + "---|" * CHAIN_LENGTH]
            for n in ordered:
                lines.append(f"| {n} | " + " | ".join(_fmt(v) for v in method_metrics[n][group][metric]) + " |")
            lines.append("")
    lines += ["## Sample grids", "",
              "`chain_*.png`: per source, the true views (top row, k = 0..9) above the generated ones (bottom row).",
              "`turntable_*.png` / `.gif`: a full 360 degree turn from one photo, true above / left of generated.", ""]
    for n in ordered:
        lines.append(f"- **{n}** ({method_metrics[n]['description']}): "
                     + ", ".join(f"[{Path(p).name}]({p})" for p in method_metrics[n]["samples"]))
    if missing:
        lines += ["", f"Not run yet: {', '.join(missing)}"]
    if estimate:
        lines += ["", "## Full-profile wall time estimate", "",
                  f"About {estimate['total_hours']:.1f} h on the GPU of this run (training {estimate['basis']}; "
                  "downloads not included)."]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
