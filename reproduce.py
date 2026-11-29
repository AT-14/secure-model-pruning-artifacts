"""One-command reproduction entry point: recompute every headline number in the
paper from the shipped artifacts and check it against the stated values."""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKS = []


def check(name, expected, observed, tol=0.0):
    ok = abs(observed - expected) <= tol
    CHECKS.append((name, expected, observed, ok))
    return ok


def main():
    registry = json.loads((ROOT / "results/experiment_registry.json").read_text(encoding="utf-8"))
    release = json.loads((ROOT / "results/sealed_test_release.json").read_text(encoding="utf-8"))
    hw = json.loads((ROOT / "results/hardware_efficiency.json").read_text(encoding="utf-8"))

    rows = release["rows"]

    def cond(row):
        parts = row["condition_id"].split("__")
        return "__".join(parts[2:-1])

    # ---- study scale ----
    check("units (13)", 13, registry["audited_unit_count"])
    check("jobs (170)", 170, registry["audited_logical_job_count"])
    check("sealed rows (170)", 170, len(rows))

    # ---- dense baselines ----
    dense = defaultdict(list)
    for r in rows:
        if r["target_budget"] is None and cond(r) == "dense_baseline":
            dense[r["architecture"]].append(r["top1_percent"])
    for arch, val in (("vgg16_bn_cifar", 73.81), ("resnet34_cifar", 78.67),
                      ("mobilenet_v3_small_cifar", 45.48)):
        check(f"dense mean {arch}", val, sum(dense[arch]) / len(dense[arch]), 0.005)

    # ---- tier means ----
    tiers = defaultdict(list)
    for r in rows:
        if r["target_budget"] is not None:
            tiers[(r["architecture"], r["target_budget"])].append(r["top1_percent"])
    for (arch, target), val in (
        (("vgg16_bn_cifar", 0.25), 73.26), (("vgg16_bn_cifar", 0.4), 72.85),
        (("resnet34_cifar", 0.25), 77.77), (("resnet34_cifar", 0.4), 77.43),
        (("mobilenet_v3_small_cifar", 0.4), 41.21),
    ):
        check(f"tier mean {arch}@{target}", val, sum(tiers[(arch, target)]) / len(tiers[(arch, target)]), 0.005)

    # ---- hardware ----
    pairs = hw["paired_results"]
    check("paired measurements (288)", 288, len(pairs))
    for b, val in ((1, 0.971), (32, 0.983)):
        lr = [r["latency_ratio"] for r in pairs if r["batch_size"] == b]
        check(f"median latency ratio batch {b}", val, statistics.median(lr), 0.0005)
    macs_red = [((r["baseline_artifact"]["macs"] - r["condition_artifact"]["macs"])
                 / r["baseline_artifact"]["macs"]) for r in pairs]
    lat = [r["latency_ratio"] for r in pairs]
    sx, sy = statistics.stdev(macs_red), statistics.stdev(lat)
    mx, my = statistics.mean(macs_red), statistics.mean(lat)
    cov = sum((m - mx) * (l - my) for m, l in zip(macs_red, lat)) / (len(pairs) - 1)
    check("pearson r (macs vs latency)", -0.069, cov / (sx * sy), 0.0005)

    # ---- report ----
    width = max(len(n) for n, *_ in CHECKS)
    failures = 0
    for name, expected, observed, ok in CHECKS:
        mark = "PASS" if ok else "FAIL"
        failures += not ok
        print(f"{mark}  {name:<{width}}  expected={expected}  observed={observed:.6g}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} headline numbers reproduce from the shipped artifacts")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
