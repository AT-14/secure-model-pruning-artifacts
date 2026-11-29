#!/usr/bin/env python3
"""Frozen aggregate-only CIFAR-100 final evaluator.

This module has no default dataset path. Development tests call metric functions
with synthetic tensors; sealed data may only be supplied by the evaluation guard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch_pruning as tp


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gate5.pilot import build_model, verify_artifact  # noqa: E402


EVALUATOR_VERSION = "1.0"
NUM_CLASSES = 100
EXPECTED_SAMPLES = 10_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: dict[str, Any], *, excluded: str | None = None) -> str:
    payload = {key: child for key, child in value.items() if key != excluded}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
        raise ValueError("logits must have shape [N, 100]")
    if labels.ndim != 1 or len(labels) != len(logits):
        raise ValueError("labels must have shape [N]")
    if len(labels) == 0 or labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("labels must be a nonempty integral tensor")
    logits = logits.detach().cpu().to(torch.float64)
    labels = labels.detach().cpu().to(torch.int64)
    if not bool(torch.isfinite(logits).all()) or bool(((labels < 0) | (labels >= NUM_CLASSES)).any()):
        raise ValueError("logits must be finite and labels must be in [0,99]")
    # Stable sorting retains ascending class-index order for exact logit ties.
    ranking = torch.argsort(logits, dim=1, descending=True, stable=True)
    predictions = ranking[:, 0]
    correct = predictions == labels
    top5_correct = (ranking[:, :5] == labels[:, None]).any(dim=1)
    confusion = torch.bincount(labels * NUM_CLASSES + predictions, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    support = confusion.sum(dim=1)
    correct_by_class = confusion.diag()
    predicted = confusion.sum(dim=0)
    true_positive = correct_by_class.to(torch.float64)
    denominator = (2 * correct_by_class + (predicted - correct_by_class) + (support - correct_by_class)).to(torch.float64)
    class_f1 = torch.where(denominator > 0, 2.0 * true_positive / denominator, torch.zeros_like(denominator))
    log_probabilities = torch.log_softmax(logits, dim=1)
    nll = -log_probabilities[torch.arange(len(labels)), labels].mean()
    probabilities = torch.softmax(logits, dim=1)
    confidence = probabilities.gather(1, predictions[:, None]).squeeze(1)
    bin_indices = torch.clamp(torch.floor(confidence * 15).to(torch.int64), max=14)
    ece = torch.tensor(0.0, dtype=torch.float64)
    for bin_index in range(15):
        selected = bin_indices == bin_index
        count = int(selected.sum())
        if count:
            bin_accuracy = correct[selected].to(torch.float64).mean()
            bin_confidence = confidence[selected].mean()
            ece += (count / len(labels)) * torch.abs(bin_accuracy - bin_confidence)
    per_class_accuracy = torch.where(
        support > 0,
        correct_by_class.to(torch.float64) * 100.0 / support,
        torch.zeros(NUM_CLASSES, dtype=torch.float64),
    )
    result = {
        "top1_percent": float(correct.to(torch.float64).mean() * 100.0),
        "top5_percent": float(top5_correct.to(torch.float64).mean() * 100.0),
        "macro_f1": float(class_f1.to(torch.float64).mean()),
        "negative_log_likelihood": float(nll),
        "ece_15_equal_width": float(ece),
        "sample_count": len(labels),
        "support_n": [int(value) for value in support.tolist()],
        "correct_n": [int(value) for value in correct_by_class.tolist()],
        "per_class_accuracy": [float(value) for value in per_class_accuracy.tolist()],
    }
    if any(not math.isfinite(value) for key, value in result.items() if isinstance(value, float)):
        raise ValueError("computed metrics are nonfinite")
    return result


def _load_model(manifest_path: Path) -> tuple[torch.nn.Module, dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = build_model(manifest["architecture"], manifest["seed"])
    if manifest["pruning_history"]:
        graph = tp.DependencyGraph().build_dependency(model, example_inputs=torch.zeros(1, 3, 32, 32))
        graph.load_pruning_history(manifest["pruning_history"])
    state_path = (manifest_path.parent / manifest["state_dict"]).resolve(strict=True)
    if state_path.parent != manifest_path.parent.resolve() or state_path.is_symlink():
        raise ValueError("checkpoint path escapes its artifact directory")
    model.load_state_dict(torch.load(state_path, map_location="cpu", weights_only=True), strict=True)
    return model, manifest


def _evaluate_model(
    manifest_path: Path,
    expected_manifest_sha256: str,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    audit = verify_artifact(
        manifest_path, device=device, expected_manifest_sha256=expected_manifest_sha256
    )
    if not audit["pass"]:
        raise RuntimeError("frozen artifact audit failed")
    model, manifest = _load_model(manifest_path)
    model = model.to(device).eval()
    output_batches = []
    with torch.inference_mode():
        for start in range(0, len(inputs), 128):
            output = model(inputs[start : start + 128].to(device)).cpu()
            if not bool(torch.isfinite(output).all()):
                raise RuntimeError("model produced nonfinite holdout logits")
            output_batches.append(output)
    return compute_metrics(torch.cat(output_batches), labels), manifest


def evaluate_freeze_package(package_path: Path, output_path: Path) -> dict[str, Any]:
    package_path = package_path.resolve(strict=True)
    package = json.loads(package_path.read_text(encoding="utf-8"))
    evaluator_path = Path(__file__).resolve()
    if package.get("format") != "cifar100-final-evaluation-freeze-v1":
        raise ValueError("unsupported final-evaluation freeze package")
    if package.get("evaluator_sha256") != sha256_file(evaluator_path):
        raise ValueError("evaluator does not match frozen SHA-256")
    sealed_test = Path(package["sealed_test_path"]).resolve(strict=True)
    if sealed_test.is_symlink() or not sealed_test.is_file():
        raise ValueError("sealed test must be a regular non-symlink file")
    dataset_sha256 = sha256_file(sealed_test)
    if dataset_sha256 != package["sealed_test_sha256"]:
        raise ValueError("sealed test SHA-256 mismatch")
    with np.load(sealed_test, allow_pickle=False) as payload:
        if set(payload.files) != {"images", "labels"}:
            raise ValueError("sealed test NPZ fields are invalid")
        images = payload["images"]
        labels_array = payload["labels"]
    if images.shape != (EXPECTED_SAMPLES, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("sealed test image array is invalid")
    if labels_array.shape != (EXPECTED_SAMPLES,) or labels_array.dtype.kind not in "iu":
        raise ValueError("sealed test label array is invalid")
    counts = np.bincount(labels_array.astype(np.int64), minlength=NUM_CLASSES)
    if len(counts) != NUM_CLASSES or not np.array_equal(counts, np.full(NUM_CLASSES, 100)):
        raise ValueError("sealed test class support is invalid")
    inputs = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(package["normalization_mean"], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(package["normalization_std"], dtype=torch.float32).view(1, 3, 1, 1)
    inputs.sub_(mean).div_(std)
    labels = torch.from_numpy(labels_array.astype(np.int64, copy=True))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for frozen in package["rows"]:
        common = {
            "condition_id": frozen["condition_id"],
            "architecture": frozen["architecture"],
            "seed": frozen["seed"],
            "budget_percent": frozen["budget_percent"],
            "paired_dense_id": frozen["paired_dense_id"],
            "evaluator_version": EVALUATOR_VERSION,
            "dataset_sha256": dataset_sha256,
            "checkpoint_sha256": frozen["checkpoint_sha256"],
            "evaluator_sha256": package["evaluator_sha256"],
        }
        if frozen["status"] == "excluded":
            row = {
                **common, "status": "excluded", "exclusion_reason": frozen["exclusion_reason"],
                "top1_percent": None, "top5_percent": None, "macro_f1": None,
                "negative_log_likelihood": None, "ece_15_equal_width": None,
                "sample_count": 0, "support_n": None, "correct_n": None,
                "per_class_accuracy": None,
            }
        else:
            manifest_path = Path(frozen["artifact_manifest"]).resolve(strict=True)
            metrics, manifest = _evaluate_model(
                manifest_path, frozen["artifact_manifest_sha256"], inputs, labels, device
            )
            state_path = (manifest_path.parent / manifest["state_dict"]).resolve(strict=True)
            if sha256_file(state_path) != frozen["checkpoint_sha256"]:
                raise ValueError("checkpoint does not match frozen submission")
            row = {**common, "status": "valid", "exclusion_reason": None, **metrics}
        row["row_sha256"] = canonical_hash(row)
        rows.append(row)
    release = {"schema_version": "1.0", "rows": rows}
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite final release: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(release, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return release


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    release = evaluate_freeze_package(args.freeze_package, args.output)
    print(json.dumps({"row_count": len(release["rows"]), "output_sha256": sha256_file(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
