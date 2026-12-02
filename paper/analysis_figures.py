"""Build the two manuscript figures from released measurements (Matplotlib)."""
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

    fig, ax = plt.subplots(figsize=(3.45, 2.6), layout="constrained")
    for (arch, label), color, marker in zip(ARCH.items(), COLORS, ["o", "^", "s"]):
        keys = [key for key in accuracy if key[0] == arch]
        ax.scatter([budget[k] for k in keys], [accuracy[k] for k in keys],
                   s=14, color=color, alpha=.70, marker=marker, label=label, linewidths=0)
    ax.set(xlabel="Achieved MAC reduction (%)", ylabel="Sealed top-1 accuracy (%)",
           xticks=[25, 30, 35, 40])
    ax.legend(frameon=False, fontsize=6.8, loc="lower left")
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
        ax.legend(frameon=False, loc="lower right", title="MAC target", fontsize=7)
    axes[0].set(yticks=range(8), yticklabels=labels, ylim=(7.7, -.7))
    fig.savefig(FIGURES / "seed_consistency.pdf", metadata=METADATA)
    plt.close(fig)


if __name__ == "__main__":
    main()
