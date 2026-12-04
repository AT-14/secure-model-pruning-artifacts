"""Regenerate the manuscript's paired accuracy and hardware tables, using Python 3."""
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
ARCH = {"vgg16_bn_cifar": "VGG16-BN", "resnet34_cifar": "ResNet34",
        "mobilenet_v3_small_cifar": "MobileNetV3-Small"}
CORE = ["global_l2_" + schedule + "_" + protection
        for schedule in ("one_shot", "progressive")
        for protection in ("unprotected", "protected")]
CONDITIONS = dict(zip(CORE, ["One-shot, U", "One-shot, P", "Progressive, U", "Progressive, P"]))
CONDITIONS.update({
    "uniform_local_l2_one_shot": "Uniform local", "global_taylor_one_shot_unprotected": "Taylor",
    "random_protection_global_l2_one_shot": "Random protection",
    "global_l2_one_shot_architecture_trained_from_scratch": "From scratch"})


def write_table(name, caption, columns, header, lines):
    rows = "\n".join(line + r" \\" for line in lines)
    tex = (r"\begin{table*}[htbp]\centering\footnotesize" + "\n"
           + r"\caption{" + caption + r"}\label{tab:" + name + "}\n"
           + r"\begin{tabular}{" + columns + r"}\toprule" + "\n"
           + header + r" \\ \midrule" + "\n" + rows + "\n"
           + r"\bottomrule\end{tabular}\end{table*}" + "\n")
    (HERE / (name + ".tex")).write_text(tex)


def accuracy():
    rows = json.loads((RESULTS / "sealed_test_release.json").read_text())["rows"]
    baseline = {(r["architecture"], r["seed"]): r["top1_percent"] for r in rows
                if r["condition_id"].split("__")[2] == "dense_recovery_control"}
    cells = defaultdict(dict)
    for r in rows:
        if r["target_budget"] is None:
            continue
        a, seed, condition = r["architecture"], r["seed"], r["condition_id"].split("__")[2]
        cell = cells[a, r["target_budget"], condition]
        assert seed not in cell
        cell[seed] = r["top1_percent"] - baseline[a, seed]
    groups = [(a, t) for a in ARCH for t in (.25, .4) if (a, t, CORE[0]) in cells]
    lines = []
    for c, label in CONDITIONS.items():
        values = [label]
        for a, target in groups:
            if (a, target, c) not in cells:
                values.append("---")
                continue
            delta = mean(cells[a, target, c].values())
            tier = "S" if delta >= -1 else "R" if delta >= -2 else "O"
            values.append(f"${delta:.2f}$ {tier}")
        lines.append(" & ".join(values))
    write_table("accuracy_tiers", "Mean paired top-1 change (percentage points) against "
                "dense recovery. Tiers use unrounded losses: S, at most 1 point; R, above 1 "
                "and at most 2; O, above 2. A dash denotes an unregistered condition. "
                "U and P denote unprotected and sensitivity-protected roots.", "lrrrrr",
                r"Condition & VGG 25\% & VGG 40\% & ResNet 25\% & ResNet 40\% & MobileNet 40\%", lines)

    # Balanced random-intercept REML. Project the eight cell coordinates onto
    # their mean and seven orthogonal contrasts within each architecture-seed.
    ss_between = ss_within = 0.0
    for a in list(ARCH)[:2]:
        keys = [(a, t, c) for t in (.25, .4) for c in CORE]
        for key in keys:
            assert set(cells[key]) == set(range(2026, 2031))
        for seed in range(2026, 2031):
            residuals = [cells[k][seed] - mean(cells[k].values()) for k in keys]
            intercept = mean(residuals)
            ss_between += 8 * intercept ** 2
            ss_within += sum((r - intercept) ** 2 for r in residuals)
    residual_var = ss_within / 56
    seed_var = (ss_between / 8 - residual_var) / 8
    if seed_var < 0:
        seed_var = 0.0
        residual_var = (ss_within + ss_between) / 64
    # A paired protection contrast cancels the random intercept.
    half_width = 1.95996398454 * sqrt(2 * residual_var / 5)
    lines = []
    for a in list(ARCH)[:2]:
        for t in (.25, .4):
            values = [ARCH[a], str(round(100*t))]
            for unprotected, protected in (CORE[:2], CORE[2:]):
                effect = mean(cells[a,t,protected].values()) - mean(cells[a,t,unprotected].values())
                values.append(f"${effect:.3f}\\;[{effect-half_width:.3f}, {effect+half_width:.3f}]$")
            lines.append(" & ".join(values))
    write_table("model_contrasts", "Estimated protection effects (protected minus unprotected, "
                "percentage points) from the internally specified full factorial random-intercept model. "
                "Brackets give approximate pointwise 95\\% Wald intervals. "
                f"REML seed-intercept and residual variances are {seed_var:.4f} and "
                f"{residual_var:.4f} squared percentage points, respectively.", "lrrr",
                r"Architecture & Target (\%) & One-shot & Progressive", lines)

    lines = []
    for a in list(ARCH)[:2]:
        for t in (.25, .4):
            values = [ARCH[a], str(round(100*t))]
            for one_shot, progressive in zip(CORE[:2], CORE[2:]):
                effect = mean(cells[a, t, progressive][s] - cells[a, t, one_shot][s]
                              for s in cells[a, t, one_shot])
                values.append(f"${effect:.3f}\\;[{effect-half_width:.3f}, {effect+half_width:.3f}]$")
            lines.append(" & ".join(values))
    write_table("schedule_contrasts", "Progressive minus one-shot top-1 accuracy at matched "
                "target and protection (percentage points). Brackets give pointwise approximate "
                "95\\% Wald intervals from the same model.", "lrrr",
                r"Architecture & Target (\%) & Unprotected & Protected", lines)


def hardware():
    pairs = json.loads((RESULTS / "hardware_efficiency.json").read_text())["paired_results"]
    groups = defaultdict(list)
    for r in pairs:
        groups[r["batch_size"], r["condition_artifact"]["architecture"]].append(r)
    lines = []
    for (batch, arch), group in sorted(groups.items()):
        values = [ARCH[arch], str(batch), str(len(group)), str(len({r["job_id"] for r in group}))]
        for key, digits in [("baseline_p50_latency_ms", 2), ("condition_p50_latency_ms", 2),
                            ("latency_ratio", 3), ("condition_samples_per_second", 1),
                            ("throughput_ratio", 3)]:
            values.append(f"{median(r[key] for r in group):.{digits}f}")
        lines.append(" & ".join(values))
    write_table("runtime_medians", "Retained hardware measurements by population. Absolute "
                "latencies are medians of per-row p50 values (ms); rates are pruned samples/s. "
                "Ratios are medians of within-block ratios to the bracketing dense recovery "
                "control. Jobs count distinct condition checkpoints by logical job ID.", "lrrrrrrrr",
                "Architecture & Batch & Pairs & Jobs & Dense ms & Pruned ms & Latency ratio & Rate & Rate ratio", lines)


if __name__ == "__main__":
    accuracy()
    hardware()
