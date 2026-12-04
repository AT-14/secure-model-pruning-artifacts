"""Build the manuscript figures from released measurements (Matplotlib)."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis_tables import ARCH, CONDITIONS, CORE, RESULTS

FIGURES = Path(__file__).resolve().parents[1] / "figures"
COLORS = ["#176487", "#b65719", "#658532"]
METADATA = {"CreationDate": None, "ModDate": None}
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8})


def main():
    budget = {}
    for path in sorted((RESULTS / "technical_reports").glob("*.json")):
        unit = json.loads(path.read_text())
        for row in unit["conditions"]:
            if row["target_budget"] is not None:
                key = (row["architecture"], unit["seed"], row["target_budget"], row["condition"])
                assert key not in budget and row["technical_pass"]
                budget[key] = 100 * row["achieved_budget"]
    accuracy = {}
    cells = defaultdict(list)
    for row in json.loads((RESULTS / "sealed_test_release.json").read_text())["rows"]:
        if row["target_budget"] is None:
            continue
        arch, seed, target = row["architecture"], row["seed"], row["target_budget"]
        condition = row["condition_id"].split("__")[2]
        key = (arch, seed, target, condition)
        assert key not in accuracy
        accuracy[key] = row["top1_percent"]
        cells[arch, target, condition].append(row["top1_percent"])
    assert set(accuracy) == set(budget) and len(budget) == 144 and len(cells) == 32

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.5), layout="constrained")
    for col, ((arch, name), color) in enumerate(zip(ARCH.items(), COLORS)):
        for row, target in enumerate((.25, .4)):
            ax = axes[row, col]
            keys = [k for k in accuracy if k[0] == arch and k[2] == target]
            if not keys:
                ax.set_visible(False)
                continue
            ax.scatter([budget[k] for k in keys], [accuracy[k] for k in keys],
                       color=color, alpha=.55, s=16, linewidths=0)
            ax.set_title(f"{name}, {target:.0%}")
            ax.ticklabel_format(axis="x", useOffset=False)
    fig.supxlabel("Achieved MAC reduction (%)", fontsize=10)
    fig.supylabel("Sealed top-1 accuracy (%)", fontsize=10)
    fig.savefig(FIGURES / "pareto_accuracy_macs.pdf", metadata=METADATA)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(7.2, 3.2),
                             layout="constrained")
    labels = ["One-shot, U", "One-shot, P", "Progressive, U", "Progressive, P",
              "Uniform local", "Taylor", "Random protection", "From scratch"]
    assert list(CONDITIONS.values()) == labels
    for ax, (arch, name) in zip(axes, ARCH.items()):
        for target, marker, color in [(.25, "o", COLORS[0]), (.4, "s", COLORS[1])]:
            for i, condition in enumerate(CONDITIONS):
                values = cells.get((arch, target, condition))
                if values:
                    offset = (-.16 if target == .25 else .16) if condition in CORE else 0
                    ax.scatter(max(values) - min(values), i + offset, marker=marker,
                               s=22, color=color, label=f"{target:.0%}" if i == 0 else None)
        ax.set(title=name, xlabel="Spread (pp)", xlim=(-.15, 5.8), xticks=[0, 2, 4])
        ax.grid(axis="x", alpha=.22)
        if arch == next(iter(ARCH)):
            ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, -.42),
                      ncol=2, title="MAC target", fontsize=9)
    axes[0].set(yticks=range(8), yticklabels=labels, ylim=(7.7, -.7))
    fig.savefig(FIGURES / "seed_consistency.pdf", metadata=METADATA)
    plt.close(fig)

    pairs = json.loads((RESULTS / "hardware_efficiency.json").read_text())["paired_results"]
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.2, 2.8),
                             layout="constrained")
    for ax, batch in zip(axes, (1, 32)):
        for (arch, name), color, marker in zip(ARCH.items(), COLORS, ("o", "^", "s")):
            rows = [r for r in pairs if r["batch_size"] == batch
                    and r["condition_artifact"]["architecture"] == arch]
            if rows:
                macs = [100 * (1 - r["condition_artifact"]["macs"] /
                               r["baseline_artifact"]["macs"]) for r in rows]
                ax.scatter(macs, [r["latency_ratio"] for r in rows], marker=marker,
                           color=color, s=16, alpha=.55, label=name)
        ax.axhline(1, color="gray", linewidth=.8)
        ax.set(title=f"Batch {batch}", xlabel="Achieved MAC reduction (%)")
    axes[0].set_ylabel("Paired latency ratio")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1, -.28), ncol=3, frameon=False)
    fig.savefig(FIGURES / "hardware_scatter.pdf", metadata=METADATA,
                bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


if __name__ == "__main__":
    main()
