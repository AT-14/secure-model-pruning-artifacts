"""Export supplementary tables from the released test scores and retained T4 pairs."""
import csv
import json
from collections import defaultdict
from statistics import mean, median

from analysis_tables import HERE, RESULTS, write_table

OUT = HERE / "supplement"


def save(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    scores = json.loads((RESULTS / "sealed_test_release.json").read_text())["rows"]
    cells = defaultdict(list)
    for row in scores:
        cells[row["architecture"], row["target_budget"], row["condition_id"].split("__")[2]].append(row)
    performance, classes = [], []
    for (arch, target, condition), rows in cells.items():
        key = dict(architecture=arch, target=target, condition=condition, seeds=len(rows))
        metrics = ("top1_percent", "top5_percent", "macro_f1", "negative_log_likelihood", "ece_15_equal_width")
        performance.append({**key, **{m: round(mean(r[m] for r in rows), 7) for m in metrics}})
        assert all(len(r["per_class_accuracy"]) == 100 for r in rows)
        for index in range(100):
            classes.append({**key, "class_index": index, "mean_accuracy_percent":
                            round(mean(r["per_class_accuracy"][index] for r in rows), 6)})
    save("accuracy.csv", performance)
    save("per_class.csv", classes)

    hw = json.loads((RESULTS / "hardware_efficiency.json").read_text())
    groups, counts = defaultdict(list), defaultdict(int)
    for row in hw["paired_results"]:
        artifact = row["condition_artifact"]
        groups[artifact["architecture"], artifact["target_budget"], artifact["condition"], row["batch_size"]].append(row)
        counts[row["session_id"], row["batch_size"]] += 1
    resource = []
    for (arch, target, condition, batch), rows in sorted(groups.items()):
        entry = dict(architecture=arch, target=target, condition=condition, batch=batch,
                     retained_pairs=len(rows), unique_jobs=len({r["job_id"] for r in rows}))
        for arm in ("baseline", "condition"):
            # Weight each checkpoint once for structural properties.
            artifacts = {r[arm + "_artifact"]["seed"]: r[arm + "_artifact"] for r in rows}
            for m in ("parameters", "state_dict_bytes"):
                entry[arm + "_mean_" + m] = mean(a[m] for a in artifacts.values())
            entry[arm + "_median_peak_allocated_bytes"] = median(r[arm + "_memory"]["peak_allocated_bytes"] for r in rows)
        for m in ("peak_allocated_memory_ratio", "state_dict_bytes_ratio"):
            entry["median_" + m] = median(r[m] for r in rows)
        resource.append(entry)
    save("resources.csv", resource)
    planned = sum(r["target_budget"] is not None for r in scores)
    lines = []
    for session in sorted({j["session_id"] for j in hw["jobs"]}):
        lines.append(" & ".join([str(int(session[-2:])), str(planned)] +
                                [str(counts[session, b]) for b in (1, 32, 128)]))
    write_table("coverage", "Planned and retained condition--control pairs per T4 allocation. "
                "The plan included 144 pruning jobs at each batch size in each allocation. "
                "Retained counts reflect valid blocks within each allocation.", "rrrrr",
                "Session & Planned per batch & Batch 1 & Batch 32 & Batch 128", lines)

    roots = []
    for p in sorted((RESULTS / "technical_reports").glob("*.json")):
        report = json.loads(p.read_text())
        row = next(r for r in report["conditions"] if r["random_protection_check"])
        comparison = {r["condition_id"].split("__")[2]: r["checkpoint_sha256"] for r in scores
                      if r["architecture"] == row["architecture"] and r["seed"] == report["seed"]
                      and r["target_budget"] == .4}
        roots.append(dict(architecture=row["architecture"], seed=report["seed"],
                          roots_per_set=row["random_protection_check"]["protected_root_count"],
                          identical_checkpoint=comparison[row["condition"]] == comparison["global_l2_one_shot_protected"],
                          root_names_and_overlap="unavailable in public reports"))
    save("protection.csv", roots)


if __name__ == "__main__":
    main()
