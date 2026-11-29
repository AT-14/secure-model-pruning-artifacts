from __future__ import annotations

import copy
import hashlib
import itertools
import importlib.metadata
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_pruning as tp
import torchvision
from torchvision.models import mobilenet_v3_small


PILOT_SEED = 2025
CONFIRMATORY_SEEDS = (2026, 2027, 2028, 2029, 2030)
EXPLORATORY_SEEDS = (2026, 2027, 2028)
NUM_CLASSES = 100
ROUND_TO = 8
MAX_PRUNING_RATIO = 0.8
SEARCH_ITERATIONS = 12
RECOVERY_BOUNDARIES = (1, 8, 16, 23)
STATE_SIZE_CAP_BYTES = 1_073_741_824
MAX_RECEIPT_BYTES = 64 * 1024
EXPECTED_BUNDLE_FILES = {
    "manifest.json",
    "train.npz",
    "class_names.json",
    "train_indices.npy",
    "validation_indices.npy",
    "calibration_indices.npy",
}
TEST_LIKE = re.compile(r"(^|[._\-/])test([._\-/]|$)", re.IGNORECASE)
OFFICIAL_URL = "https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz"
OFFICIAL_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
ARCHITECTURES = ("vgg16_bn_cifar", "resnet34_cifar", "mobilenet_v3_small_cifar")
CORE_MODES = (
    "global_l2_one_shot_unprotected",
    "global_l2_one_shot_protected",
    "global_l2_progressive_unprotected",
    "global_l2_progressive_protected",
)
CONTROL_MODES = (
    "uniform_local_l2_one_shot",
    "global_taylor_one_shot_unprotected",
    "random_protection_global_l2_one_shot",
    "global_l2_one_shot_architecture_trained_from_scratch",
)
MODES = (
    *CORE_MODES,
    *CONTROL_MODES,
    "dense_recovery_control",
)
TRAIN_BATCH_SIZE = 128
BASELINE_EPOCHS = 160
RECOVERY_EPOCHS = 30
SCRATCH_EPOCHS = 190


@dataclass(frozen=True)
class PilotConfig:
    output_dir: Path = Path("results/gate5_pilot")
    bundle: Path | None = None
    transfer_receipt: Path | None = None
    expected_receipt_sha256: str | None = None
    synthetic: bool = False
    fast: bool = False
    integration_smoke: bool = False
    scientific: bool = False
    seed: int = PILOT_SEED
    architectures: tuple[str, ...] = ARCHITECTURES
    modes: tuple[str, ...] = MODES
    target: float = 0.40
    calibration_batch_size: int = 128
    search_iterations: int = SEARCH_ITERATIONS
    keep_artifacts: bool = True


@dataclass(frozen=True)
class DevelopmentBundle:
    images: np.ndarray
    labels: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    calibration_indices: np.ndarray
    manifest: dict[str, Any]
    manifest_path: Path
    source_path: Path
    split_hashes: dict[str, str]
    normalization_mean: tuple[float, float, float]
    normalization_std: tuple[float, float, float]


class _SyntheticPilotNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(24, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)).flatten(1))


class _DeterministicSpatialMean(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs.mean(dim=(-2, -1), keepdim=True)


def _replace_adaptive_global_pool(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.AdaptiveAvgPool2d):
            if child.output_size not in (1, (1, 1)):
                raise ValueError("only 1x1 adaptive global pooling can be replaced deterministically")
            setattr(module, name, _DeterministicSpatialMean())
        else:
            _replace_adaptive_global_pool(child)


def set_determinism(seed: int = PILOT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def build_model(architecture: str, seed: int = PILOT_SEED) -> nn.Module:
    """Build exactly one frozen protocol constructor without pretrained weights."""
    set_determinism(seed)
    if architecture == "vgg16_bn_cifar":
        model = timm.create_model("vgg16_bn", pretrained=False)
        model.pre_logits = nn.Identity()
        model.head.fc = nn.Linear(512, NUM_CLASSES)
        _replace_adaptive_global_pool(model)
        return model
    if architecture == "resnet34_cifar":
        model = timm.create_model("resnet34", pretrained=False)
        model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(512, NUM_CLASSES)
        _replace_adaptive_global_pool(model)
        return model
    if architecture == "mobilenet_v3_small_cifar":
        model = mobilenet_v3_small(weights=None, num_classes=NUM_CLASSES)
        _replace_adaptive_global_pool(model)
        return model
    if architecture == "synthetic_pilot_net":
        model = _SyntheticPilotNet()
        _replace_adaptive_global_pool(model)
        return model
    raise ValueError(f"unknown architecture: {architecture}")


def _classifier(model: nn.Module, architecture: str) -> nn.Linear:
    if architecture == "vgg16_bn_cifar":
        return model.head.fc
    if architecture == "resnet34_cifar":
        return model.fc
    if architecture == "mobilenet_v3_small_cifar":
        return model.classifier[-1]
    if architecture == "synthetic_pilot_net":
        return model.classifier
    raise ValueError(architecture)


def structural_audit(architecture: str, model: nn.Module | None = None, *, seed: int = PILOT_SEED) -> dict[str, Any]:
    model = build_model(architecture, seed) if model is None else model
    model.eval()
    classifier = _classifier(model, architecture)
    with torch.inference_mode():
        output = model(torch.zeros(2, 3, 32, 32))
    checks: dict[str, bool] = {
        "output_shape": list(output.shape) == [2, NUM_CLASSES],
        "output_finite": bool(torch.isfinite(output).all()),
        "classifier_100": classifier.out_features == NUM_CLASSES,
        "deterministic_global_pool": not any(
            isinstance(module, nn.AdaptiveAvgPool2d) for module in model.modules()
        ),
    }
    if architecture == "vgg16_bn_cifar":
        checks.update(
            pre_logits_identity=isinstance(model.pre_logits, nn.Identity),
            classifier_in_512=classifier.in_features == 512,
        )
    elif architecture == "resnet34_cifar":
        checks.update(
            stem_3x3_stride1=model.conv1.kernel_size == (3, 3) and model.conv1.stride == (1, 1),
            stem_64_bias_free=model.conv1.out_channels == 64 and model.conv1.bias is None,
            maxpool_identity=isinstance(model.maxpool, nn.Identity),
            classifier_in_512=classifier.in_features == 512,
        )
    result = {
        "architecture": architecture,
        "pass": all(checks.values()),
        "checks": checks,
        "input_shape": [2, 3, 32, 32],
        "output_shape": list(output.shape),
        "nan_or_inf": not bool(torch.isfinite(output).all()),
    }
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_runtime_versions(version_getter: Any = importlib.metadata.version) -> dict[str, str]:
    expected = {"torch-pruning": "1.6.1", "timm": "1.0.21", "torchvision": "0.25.0"}
    installed = {name: version_getter(name).split("+")[0] for name in expected}
    mismatches = [f"{name}=={installed[name]} (required {required})" for name, required in expected.items() if installed[name] != required]
    if mismatches:
        raise RuntimeError("Gate 5 distribution version mismatch: " + ", ".join(mismatches))
    return installed


def _deterministic_bundle_digest(bundle: Path) -> str:
    digest = hashlib.sha256(b"cifar100-development-bundle-v1\0")
    for relative in sorted(EXPECTED_BUNDLE_FILES):
        path = bundle / relative
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def verify_transfer_receipt(bundle: Path, receipt_path: Path, expected_sha256: str) -> dict[str, Any]:
    bundle = bundle.resolve(strict=True)
    if not bundle.is_dir():
        raise ValueError("development bundle must be a directory")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected receipt SHA-256 must be 64 hexadecimal characters")
    if not receipt_path.exists():
        raise ValueError("transfer receipt is missing")
    if receipt_path.is_symlink():
        raise ValueError("transfer receipt must be a regular non-symlink file")
    receipt_path = receipt_path.resolve(strict=True)
    if receipt_path == bundle or bundle in receipt_path.parents:
        raise ValueError("transfer receipt must be outside the development bundle")
    if not receipt_path.is_file():
        raise ValueError("transfer receipt must be a regular non-symlink file")
    if receipt_path.stat().st_size > MAX_RECEIPT_BYTES:
        raise ValueError("transfer receipt exceeds its safety size limit")
    if _sha256(receipt_path) != expected_sha256:
        raise ValueError("transfer receipt SHA-256 does not match the recorded digest")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    expected_keys = {
        "format",
        "publisher_md5",
        "archive_sha256",
        "archive_size_bytes",
        "train_member_sha256",
        "manifest_sha256",
        "payloads",
        "whole_bundle_sha256",
    }
    if not isinstance(receipt, dict) or set(receipt) != expected_keys:
        raise ValueError("transfer receipt fields are incomplete or unexpected")
    if receipt["format"] != "cifar100-transfer-receipt-v1":
        raise ValueError("unsupported transfer receipt format")
    if receipt["publisher_md5"] != OFFICIAL_MD5:
        raise ValueError("transfer receipt publisher MD5 is incorrect")
    for key in ("archive_sha256", "train_member_sha256", "manifest_sha256", "whole_bundle_sha256"):
        if not isinstance(receipt[key], str) or not re.fullmatch(r"[0-9a-f]{64}", receipt[key]):
            raise ValueError(f"transfer receipt {key} is not a SHA-256 digest")
    if not isinstance(receipt["archive_size_bytes"], int) or receipt["archive_size_bytes"] <= 0:
        raise ValueError("transfer receipt archive size must be a positive integer")
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("receipt references a bundle without manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("bundle manifest source record is missing")
    source_cross_check = {
        "publisher_md5": source.get("publisher_md5"),
        "archive_sha256": source.get("archive_sha256"),
        "archive_size_bytes": source.get("archive_size_bytes"),
        "train_member_sha256": source.get("train_member_sha256"),
    }
    for key, expected in source_cross_check.items():
        if receipt[key] != expected:
            raise ValueError(f"transfer receipt {key} does not match bundle source provenance")
    if receipt["manifest_sha256"] != _sha256(manifest_path):
        raise ValueError("transfer receipt does not pin this bundle manifest")
    payload_names = EXPECTED_BUNDLE_FILES - {"manifest.json"}
    manifest_payloads = manifest.get("files")
    if not isinstance(manifest_payloads, dict) or set(manifest_payloads) != payload_names:
        raise ValueError("bundle manifest payload records are incomplete or unexpected")
    if receipt["payloads"] != manifest_payloads:
        raise ValueError("transfer receipt payload records do not match the manifest")
    for relative in sorted(payload_names):
        record = receipt["payloads"].get(relative)
        path = bundle / relative
        if not isinstance(record, dict) or set(record) != {"sha256", "size_bytes"}:
            raise ValueError(f"transfer receipt payload record is invalid: {relative}")
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"transfer receipt payload is missing or unsafe: {relative}")
        if record["sha256"] != _sha256(path) or record["size_bytes"] != path.stat().st_size:
            raise ValueError(f"transfer receipt payload hash or size mismatch: {relative}")
    for path in bundle.rglob("*"):
        if path.is_symlink():
            raise ValueError("transfer receipt bundle contains a forbidden symlink")
    actual_files = {path.relative_to(bundle).as_posix() for path in bundle.rglob("*") if path.is_file()}
    if actual_files != EXPECTED_BUNDLE_FILES:
        raise ValueError("transfer receipt bundle file allowlist mismatch")
    if receipt["whole_bundle_sha256"] != _deterministic_bundle_digest(bundle):
        raise ValueError("transfer receipt whole-bundle digest mismatch")
    return receipt


def _contains_test_like_key(value: object) -> bool:
    if isinstance(value, dict):
        return any(TEST_LIKE.search(str(key)) or _contains_test_like_key(child) for key, child in value.items())
    if isinstance(value, list):
        return any(_contains_test_like_key(child) for child in value)
    return False


def _stratified_indices(labels: np.ndarray, validation_count: int, class_count: int) -> tuple[np.ndarray, np.ndarray]:
    if validation_count % class_count:
        raise ValueError("validation count must divide evenly across classes")
    rng = np.random.Generator(np.random.PCG64(12026))
    validation_parts, training_parts = [], []
    for label in range(class_count):
        order = rng.permutation(np.flatnonzero(labels == label))
        split = validation_count // class_count
        validation_parts.append(order[:split])
        training_parts.append(order[split:])
    return np.sort(np.concatenate(training_parts)), np.sort(np.concatenate(validation_parts))


def _balanced_calibration(labels: np.ndarray, population: np.ndarray, count: int, class_count: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(22026))
    base, remainder = divmod(count, class_count)
    extras = set(rng.permutation(class_count)[:remainder].tolist())
    parts = []
    for label in range(class_count):
        candidates = population[labels[population] == label]
        parts.append(rng.permutation(candidates)[: base + (label in extras)])
    return np.sort(np.concatenate(parts))


def _validate_source_manifest(source: object) -> None:
    required = {
        "url", "license", "retrieved_at_utc", "archive_filename", "archive_sha256",
        "archive_md5", "publisher_md5", "archive_size_bytes", "train_member", "train_member_sha256",
    }
    if not isinstance(source, dict) or set(source) != required:
        raise ValueError("source provenance fields are incomplete or unexpected")
    if source["train_member"] != "cifar-100-python/train":
        raise ValueError("source train member is not the official training member")
    if not isinstance(source["archive_size_bytes"], int) or source["archive_size_bytes"] <= 0:
        raise ValueError("source archive size must be positive")
    for key in required - {"archive_size_bytes"}:
        if not isinstance(source[key], str) or not source[key]:
            raise ValueError("source provenance text fields must be non-empty")
    for key in ("archive_sha256", "train_member_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", source[key]):
            raise ValueError(f"source {key} is not a SHA-256 digest")
    for key in ("archive_md5", "publisher_md5"):
        if not re.fullmatch(r"[0-9a-f]{32}", source[key]):
            raise ValueError(f"source {key} is not an MD5 digest")
    if source["url"] != OFFICIAL_URL or source["license"] != "NOASSERTION":
        raise ValueError("source URL or license does not match the data-isolation contract")
    if source["archive_md5"] != OFFICIAL_MD5 or source["publisher_md5"] != OFFICIAL_MD5:
        raise ValueError("source archive MD5 does not match the publisher digest")
    try:
        timestamp = datetime.fromisoformat(source["retrieved_at_utc"].replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("source retrieval timestamp is not ISO 8601") from error
    if timestamp.tzinfo is None:
        raise ValueError("source retrieval timestamp must include a UTC offset")


def load_development_bundle(source: Path, *, synthetic_contract: bool = False) -> DevelopmentBundle:
    """Verify and load only the isolated official training-partition bundle."""
    source = source.resolve()
    if not source.is_dir():
        raise ValueError("development bundle must be a verified directory")
    for path in source.rglob("*"):
        relative = path.relative_to(source).as_posix()
        if path.is_symlink():
            raise ValueError(f"symlinks are forbidden in the bundle: {relative}")
        if path.is_dir():
            raise ValueError(f"unexpected directory in flat development bundle: {relative}")
        if TEST_LIKE.search(relative):
            raise ValueError(f"test-like material is forbidden in the bundle: {relative}")
    actual_files = {path.relative_to(source).as_posix() for path in source.rglob("*") if path.is_file()}
    if actual_files != EXPECTED_BUNDLE_FILES:
        raise ValueError(f"bundle file allowlist mismatch: {sorted(actual_files)}")
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_manifest_keys = {"format", "dataset", "source", "contract", "splits", "files", "normalization"}
    if set(manifest) != expected_manifest_keys:
        raise ValueError("development bundle manifest fields are incomplete or unexpected")
    if manifest.get("format") != "cifar100-development-bundle-v1" or manifest.get("dataset") != "CIFAR-100":
        raise ValueError("unsupported development bundle manifest")
    if _contains_test_like_key(manifest):
        raise ValueError("test-like manifest key is forbidden")
    _validate_source_manifest(manifest.get("source"))
    contract = manifest.get("contract")
    required_contract_keys = {
        "train_count", "class_count", "train_per_class", "development_train_count",
        "validation_count", "calibration_count", "image_shape", "image_dtype",
    }
    if not isinstance(contract, dict) or set(contract) != required_contract_keys:
        raise ValueError("manifest contract fields are incorrect")
    production_contract = {
        "train_count": 50000, "class_count": 100, "train_per_class": 500,
        "development_train_count": 45000, "validation_count": 5000,
        "calibration_count": 1024, "image_shape": [32, 32, 3], "image_dtype": "uint8",
    }
    if not synthetic_contract and contract != production_contract:
        raise ValueError("manifest does not contain the frozen CIFAR-100 contract")
    if manifest.get("splits") != {
        "split_seed": 12026, "calibration_seed": 22026,
        "algorithm": "numpy-pcg64-per-class-permutation-v1",
    }:
        raise ValueError("manifest split specification is incorrect")
    records = manifest.get("files")
    hashed_files = EXPECTED_BUNDLE_FILES - {"manifest.json"}
    if not isinstance(records, dict) or set(records) != hashed_files:
        raise ValueError("manifest file records do not match the allowlist")
    for relative in hashed_files:
        record = records[relative]
        path = source / relative
        if not isinstance(record, dict) or set(record) != {"sha256", "size_bytes"}:
            raise ValueError(f"invalid file record for {relative}")
        if record["sha256"] != _sha256(path) or record["size_bytes"] != path.stat().st_size:
            raise ValueError(f"hash or size mismatch: {relative}")

    normalization = manifest.get("normalization")
    normalization_keys = {
        "population", "pixel_scale", "standard_deviation", "accumulation_dtype",
        "algorithm", "channel_mean", "channel_std",
    }
    if not isinstance(normalization, dict) or set(normalization) != normalization_keys:
        raise ValueError("normalization record is incomplete or unexpected")
    expected_normalization = {
        "population": "development_train_indices",
        "pixel_scale": "uint8-divided-by-255",
        "standard_deviation": "population-ddof-0",
        "accumulation_dtype": "float64",
        "algorithm": "ordered-batches-256-sum-and-square-sum-v1",
    }
    if any(normalization.get(key) != value for key, value in expected_normalization.items()):
        raise ValueError("normalization method does not match the custody contract")
    mean = np.asarray(normalization["channel_mean"], dtype=np.float64)
    std = np.asarray(normalization["channel_std"], dtype=np.float64)
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("normalization mean/std must contain three finite channels with positive std")

    with np.load(source / "train.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"images", "labels"}:
            raise ValueError("train NPZ keys must be exactly images and labels")
        images, labels = archive["images"], archive["labels"]
    train_count = int(contract["train_count"])
    class_count = int(contract["class_count"])
    expected_shape = (train_count, *contract["image_shape"])
    if images.dtype != np.uint8 or images.shape != expected_shape:
        raise ValueError("train images have an invalid dtype or shape")
    if labels.shape != (train_count,) or labels.dtype.kind not in "iu":
        raise ValueError("train labels have an invalid dtype or shape")
    counts = np.bincount(labels.astype(np.int64), minlength=class_count)
    if np.any(labels < 0) or np.any(labels >= class_count) or not np.all(counts == contract["train_per_class"]):
        raise ValueError("train labels must have the required count for every class")
    names = json.loads((source / "class_names.json").read_text(encoding="utf-8"))
    if not isinstance(names, list) or len(names) != class_count or len(set(names)) != class_count or not all(isinstance(name, str) and name for name in names):
        raise ValueError("class names must be unique non-empty strings in class-index order")
    train = np.load(source / "train_indices.npy", allow_pickle=False)
    val = np.load(source / "validation_indices.npy", allow_pickle=False)
    calibration = np.load(source / "calibration_indices.npy", allow_pickle=False)
    for name, value in (("train", train), ("validation", val), ("calibration", calibration)):
        if not isinstance(value, np.ndarray) or value.ndim != 1 or value.dtype.kind not in "iu":
            raise ValueError(f"invalid {name} index array")
    expected_train, expected_val = _stratified_indices(labels, int(contract["validation_count"]), class_count)
    expected_calibration = _balanced_calibration(labels, expected_train, int(contract["calibration_count"]), class_count)
    if not np.array_equal(train, expected_train) or not np.array_equal(val, expected_val):
        raise ValueError("train/validation indices do not match the deterministic split")
    if not np.array_equal(calibration, expected_calibration):
        raise ValueError("calibration indices do not match the deterministic subset")
    channel_sum = np.zeros(images.shape[-1], dtype=np.float64)
    channel_square_sum = np.zeros(images.shape[-1], dtype=np.float64)
    pixel_count = 0
    for start in range(0, expected_train.size, 256):
        batch = images[expected_train[start : start + 256]].astype(np.float64)
        channel_sum += batch.sum(axis=(0, 1, 2), dtype=np.float64)
        channel_square_sum += np.square(batch).sum(axis=(0, 1, 2), dtype=np.float64)
        pixel_count += batch.shape[0] * batch.shape[1] * batch.shape[2]
    expected_mean = channel_sum / (pixel_count * 255.0)
    second_moment = channel_square_sum / (pixel_count * 255.0 * 255.0)
    expected_std = np.sqrt(np.maximum(second_moment - np.square(expected_mean), 0.0))
    if not np.allclose(mean, expected_mean, rtol=0.0, atol=1e-15):
        raise ValueError("channel mean does not match the development-training population")
    if not np.allclose(std, expected_std, rtol=0.0, atol=1e-15):
        raise ValueError("channel standard deviation does not match the development-training population")
    split_hashes = {
        "train_indices": _sha256(source / "train_indices.npy"),
        "validation_indices": _sha256(source / "validation_indices.npy"),
        "calibration_indices": _sha256(source / "calibration_indices.npy"),
    }
    return DevelopmentBundle(
        images, labels, train, val, calibration, manifest, manifest_path, source, split_hashes,
        tuple(float(value) for value in mean), tuple(float(value) for value in std),
    )


def _fixed_synthetic_data() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(PILOT_SEED)
    inputs = torch.rand(8, 3, 32, 32, generator=generator)
    labels = torch.arange(8, dtype=torch.long) % NUM_CLASSES
    return inputs, labels


def _calibration_tensors(bundle: DevelopmentBundle, limit: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    indices = bundle.calibration_indices if limit is None else bundle.calibration_indices[:limit]
    images = torch.from_numpy(bundle.images[indices].copy()).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(bundle.normalization_mean, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.tensor(bundle.normalization_std, dtype=images.dtype).view(1, 3, 1, 1)
    images.sub_(mean).div_(std)
    labels = torch.from_numpy(bundle.labels[indices].astype(np.int64, copy=True))
    return images, labels


def _split_tensors(bundle: DevelopmentBundle, indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    images = torch.from_numpy(bundle.images[indices].copy()).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(bundle.normalization_mean, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.tensor(bundle.normalization_std, dtype=images.dtype).view(1, 3, 1, 1)
    images.sub_(mean).div_(std)
    labels = torch.from_numpy(bundle.labels[indices].astype(np.int64, copy=True))
    return images, labels


def _channels(model: nn.Module) -> list[dict[str, Any]]:
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            rows.append({"name": name, "type": "Conv2d", "in": module.in_channels, "out": module.out_channels, "groups": module.groups})
        elif isinstance(module, nn.Linear):
            rows.append({"name": name, "type": "Linear", "in": module.in_features, "out": module.out_features})
    return rows


def _channel_vector(model: nn.Module) -> tuple[str, ...]:
    return tuple(f"{row['name']}:{row['in']}:{row['out']}" for row in _channels(model))


def _metrics(model: nn.Module, example: torch.Tensor) -> tuple[int, int]:
    device = next(model.parameters()).device
    macs, params = tp.utils.count_ops_and_params(model.eval(), example[:1].to(device))
    return int(macs), int(params)


def _importance(kind: str) -> Any:
    if kind == "taylor":
        return tp.importance.GroupTaylorImportance(
            group_reduction="mean", normalizer="mean", multivariable=False, bias=False
        )
    return tp.importance.GroupMagnitudeImportance(
        p=2, group_reduction="mean", normalizer="mean", bias=False
    )


def _prepare_taylor(model: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, batch_size: int) -> None:
    device = next(model.parameters()).device
    model.eval()
    model.zero_grad(set_to_none=True)
    for start in range(0, len(inputs), batch_size):
        logits = model(inputs[start : start + batch_size].to(device))
        F.cross_entropy(logits, labels[start : start + batch_size].to(device), reduction="mean").backward()


def _prune_once(
    model: nn.Module,
    example: torch.Tensor,
    ratio: float,
    kind: str,
    global_pruning: bool,
    protected_names: Iterable[str],
    original_root_channels: dict[str, int] | None = None,
) -> tuple[nn.Module, list[list[Any]]]:
    candidate = copy.deepcopy(model)
    if kind == "taylor":
        source_parameters = dict(model.named_parameters())
        for name, parameter in candidate.named_parameters():
            source_gradient = source_parameters[name].grad
            if source_gradient is not None:
                parameter.grad = source_gradient.detach().clone()
    if ratio <= 0:
        return candidate, []
    named = dict(candidate.named_modules())
    classifier_names = [name for name, module in named.items() if isinstance(module, nn.Linear) and module.out_features == NUM_CLASSES]
    ignored_names = set(protected_names).union(classifier_names)
    ignored = [named[name] for name in sorted(ignored_names) if name in named]
    pruner = tp.pruner.MetaPruner(
        candidate,
        example.to(next(candidate.parameters()).device),
        importance=_importance(kind),
        global_pruning=global_pruning,
        pruning_ratio=ratio,
        max_pruning_ratio=MAX_PRUNING_RATIO,
        iterative_steps=1,
        ignored_layers=ignored,
        round_to=ROUND_TO,
        isomorphic=False,
        root_module_types=[nn.Conv2d],
    )
    original_channels = original_root_channels or {
        name: module.out_channels for name, module in model.named_modules() if isinstance(module, nn.Conv2d)
    }
    module_names = {module: name for name, module in candidate.named_modules()}
    for group in pruner.step(interactive=True):
        root_dependency, selected_indices = group[0]
        root_module = root_dependency.target.module
        root_pruning_fn = root_dependency.handler
        selected_indices = list(selected_indices)
        current_root_channels = pruner.DG.get_out_channels(root_module)
        full_group = pruner.DG.get_pruning_group(
            root_module, root_pruning_fn, list(range(current_root_channels))
        )
        root_importance = pruner.estimate_importance(full_group)
        if root_importance is not None and len(root_importance) > max(selected_indices, default=-1):
            selected_indices.sort(key=lambda index: (float(root_importance[index]), index))

        def capped_group(count: int) -> Any:
            return pruner.DG.get_pruning_group(root_module, root_pruning_fn, selected_indices[:count])

        count = len(selected_indices)
        while count > 0:
            proposed = capped_group(count)
            legal = True
            for dependency, indices in proposed:
                module = dependency.target.module
                name = module_names.get(module)
                if name not in original_channels or not pruner.DG.is_out_channel_pruning_fn(dependency.handler):
                    continue
                minimum = math.ceil(original_channels[name] * (1.0 - MAX_PRUNING_RATIO))
                current = pruner.DG.get_out_channels(module)
                if current - len(set(indices)) < minimum:
                    legal = False
                    break
            if legal:
                proposed.prune()
                break
            count -= ROUND_TO
    history = [[name, bool(is_out), list(indices)] for name, is_out, indices in pruner.pruning_history()]
    return candidate, history


def deterministic_ratio_search(
    model: nn.Module,
    example: torch.Tensor,
    target_reduction: float,
    *,
    original_macs: int | None = None,
    kind: str = "l2",
    global_pruning: bool = True,
    protected_names: Iterable[str] = (),
    iterations: int = SEARCH_ITERATIONS,
    original_root_channels: dict[str, int] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Run the frozen endpoint-retaining bisection and deterministic selection."""
    if not 0 <= target_reduction < 1:
        raise ValueError("target_reduction must be in [0,1)")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    baseline_macs = original_macs or _metrics(model, example)[0]
    original_channels = original_root_channels or {
        name: module.out_channels for name, module in model.named_modules() if isinstance(module, nn.Conv2d)
    }
    trials: list[dict[str, Any]] = []
    best_candidate: tuple[nn.Module, list[list[Any]], dict[str, Any]] | None = None

    def evaluate(ratio: float) -> float:
        nonlocal best_candidate
        candidate, history = _prune_once(
            model, example, ratio, kind, global_pruning, protected_names, original_channels
        )
        macs, params = _metrics(candidate, example)
        achieved = 1.0 - macs / baseline_macs
        candidate_modules = dict(candidate.named_modules())
        root_cap_pass = all(
            name in candidate_modules
            and isinstance(candidate_modules[name], nn.Conv2d)
            and candidate_modules[name].out_channels >= math.ceil(original_out * (1.0 - MAX_PRUNING_RATIO))
            for name, original_out in original_channels.items()
        )
        row = {
            "ratio": ratio,
            "parameters": params,
            "macs": macs,
            "achieved_reduction": achieved,
            "channel_vector": list(_channel_vector(candidate)),
            "dependency_groups": history,
            "root_cap_pass": root_cap_pass,
        }
        trials.append(row)
        if root_cap_pass:
            key = (
                abs(row["achieved_reduction"] - target_reduction),
                row["ratio"],
                tuple(row["channel_vector"]),
            )
            if best_candidate is None:
                best_candidate = (candidate, history, row)
            else:
                current = best_candidate[2]
                current_key = (
                    abs(current["achieved_reduction"] - target_reduction),
                    current["ratio"],
                    tuple(current["channel_vector"]),
                )
                if key < current_key:
                    best_candidate = (candidate, history, row)
        return achieved if root_cap_pass else 1.0

    evaluate(0.0)
    evaluate(MAX_PRUNING_RATIO)
    low, high = 0.0, MAX_PRUNING_RATIO
    for _ in range(iterations):
        midpoint = (low + high) / 2.0
        achieved = evaluate(midpoint)
        if achieved < target_reduction:
            low = midpoint
        else:
            high = midpoint
    if best_candidate is None:
        raise RuntimeError("budget search produced no legal pruning candidate")
    best_model, history, best = best_candidate
    return best_model, {"selected": best, "trials": trials, "pruning_history": history}


def _mean_loss(model: nn.Module, inputs: torch.Tensor, labels: torch.Tensor, batch_size: int) -> float:
    total = 0.0
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            logits = model(inputs[start : start + batch_size].to(device))
            total += float(F.cross_entropy(logits, labels[start : start + batch_size].to(device), reduction="sum"))
    return total / len(inputs)


def select_protected_roots(
    model: nn.Module, example: torch.Tensor, inputs: torch.Tensor, labels: torch.Tensor, batch_size: int
) -> tuple[str, ...]:
    baseline_hash = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    baseline_loss = _mean_loss(model, inputs, labels, batch_size)
    root_names = sorted(name for name, module in model.named_modules() if isinstance(module, nn.Conv2d))
    scored: list[tuple[float, str]] = []
    for root in root_names:
        probe, _ = _prune_once(model, example, 0.1, "l2", False, set(root_names).difference({root}))
        if _channel_vector(probe) != _channel_vector(model):
            scored.append((_mean_loss(probe, inputs, labels, batch_size) - baseline_loss, root))
    after_hash = hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    if baseline_hash != after_hash:
        raise RuntimeError("sensitivity probes modified the baseline")
    count = math.ceil(0.25 * len(scored))
    return tuple(name for _, name in sorted(scored, key=lambda item: (-item[0], item[1]))[:count])


def _conv_root_macs(model: nn.Module, example: torch.Tensor) -> dict[str, int]:
    """Audit each baseline Conv2d root's direct MAC contribution from output shapes."""
    contributions: dict[str, int] = {}
    hooks = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue

        def record(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor, *, root: str = name) -> None:
            conv = _module
            output_elements = int(output[0].numel())
            kernel_macs = conv.kernel_size[0] * conv.kernel_size[1] * conv.in_channels // conv.groups
            contributions[root] = output_elements * kernel_macs

        hooks.append(module.register_forward_hook(record))
    try:
        with torch.inference_mode():
            model.eval()(example[:1].to(next(model.parameters()).device))
    finally:
        for hook in hooks:
            hook.remove()
    return contributions


def select_random_protected_roots(
    model: nn.Module,
    example: torch.Tensor,
    sensitivity_names: Iterable[str],
) -> tuple[str, ...]:
    selected, _ = _random_protection_selection(model, example, sensitivity_names)
    return selected


def _random_protection_selection(
    model: nn.Module,
    example: torch.Tensor,
    sensitivity_names: Iterable[str],
    seed: int = PILOT_SEED,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    contributions = _conv_root_macs(model, example)
    roots = tuple(sorted(contributions))
    sensitivity = tuple(sorted(sensitivity_names))
    cardinality = len(sensitivity)
    if cardinality > len(roots):
        raise ValueError("sensitivity protection cardinality exceeds eligible roots")
    candidate_count = math.comb(len(roots), cardinality)
    if candidate_count <= 1000:
        candidates = list(itertools.combinations(roots, cardinality))
    else:
        generator = random.Random(seed)
        unique: set[tuple[str, ...]] = set()
        while len(unique) < 1000:
            unique.add(tuple(sorted(generator.sample(roots, cardinality))))
        candidates = sorted(unique)
    target_contribution = sum(contributions[name] for name in sensitivity)
    selected = min(
        candidates,
        key=lambda candidate: (
            abs(sum(contributions[name] for name in candidate) - target_contribution),
            candidate,
        ),
    )
    target = sum(contributions[name] for name in sensitivity)
    audit = {
        "seed": seed,
        "eligible_roots": list(roots),
        "root_mac_contributions": contributions,
        "sensitivity_set": list(sensitivity),
        "cardinality": cardinality,
        "candidate_count": len(candidates),
        "candidates": [
            {
                "roots": list(candidate),
                "protected_macs": sum(contributions[name] for name in candidate),
                "absolute_difference": abs(sum(contributions[name] for name in candidate) - target),
            }
            for candidate in candidates
        ],
        "selected": list(selected),
        "target_protected_macs": target,
    }
    return selected, audit


def _reinitialize_retained_modules(model: nn.Module, seed: int = PILOT_SEED) -> bool:
    before = hashlib.sha256(
        b"".join(value.detach().cpu().numpy().tobytes() for value in model.state_dict().values())
    ).hexdigest()
    set_determinism(seed)
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            module.reset_parameters()
    after = hashlib.sha256(
        b"".join(value.detach().cpu().numpy().tobytes() for value in model.state_dict().values())
    ).hexdigest()
    return before != after


def _state_hash(model: nn.Module) -> str:
    return hashlib.sha256(
        b"".join(value.detach().cpu().contiguous().numpy().tobytes() for value in model.state_dict().values())
    ).hexdigest()


def _augment_batch(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    padded = F.pad(batch, (4, 4, 4, 4), mode="reflect")
    augmented = torch.empty_like(batch)
    tops = torch.randint(0, 9, (len(batch),), generator=generator)
    lefts = torch.randint(0, 9, (len(batch),), generator=generator)
    flips = torch.randint(0, 2, (len(batch),), generator=generator)
    for index, (top, left, flip) in enumerate(zip(tops.tolist(), lefts.tolist(), flips.tolist())):
        image = padded[index, :, top : top + 32, left : left + 32]
        augmented[index] = image.flip(-1) if flip else image
    return augmented


def _train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    epoch: int,
    *,
    capped: bool,
    seed: int = PILOT_SEED,
) -> tuple[bool, int, int]:
    generator = torch.Generator().manual_seed(seed * 1000 + epoch)
    order = torch.randperm(len(inputs), generator=generator)
    finite = True
    sample_count = 0
    batch_count = 0
    model.train()
    device = next(model.parameters()).device
    for start in range(0, len(order), TRAIN_BATCH_SIZE):
        indices = order[start : start + TRAIN_BATCH_SIZE]
        batch = _augment_batch(inputs[indices].clone(), generator).to(device)
        targets = labels[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        objective = F.cross_entropy(model(batch), targets)
        objective.backward()
        finite = finite and all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        )
        optimizer.step()
        finite = finite and all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())
        sample_count += len(indices)
        batch_count += 1
        if capped:
            break
    model.eval()
    return finite, sample_count, batch_count


def _validation_score(model: nn.Module, inputs: torch.Tensor, labels: torch.Tensor) -> int:
    correct = 0
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(inputs), TRAIN_BATCH_SIZE):
            logits = model(inputs[start : start + TRAIN_BATCH_SIZE].to(device))
            correct += int((logits.argmax(1) == labels[start : start + TRAIN_BATCH_SIZE].to(device)).sum())
    return correct


def _selection_record(scores: list[tuple[int, int]], selected_epoch: int, expected_epochs: list[int]) -> dict[str, Any]:
    best = max(score for _, score in scores)
    expected_selected = min(epoch for epoch, score in scores if score == best)
    return {
        "pass": [epoch for epoch, _ in scores] == expected_epochs and selected_epoch == expected_selected,
        "candidate_epochs": expected_epochs,
        "selected_epoch": selected_epoch,
        "all_candidates_evaluated": [epoch for epoch, _ in scores] == expected_epochs,
        "earliest_exact_tie_rule": selected_epoch == expected_selected,
        "values_blinded": True,
    }


def _training_record(
    epochs: int,
    sample_counts: list[int],
    batch_counts: list[int],
    finite: bool,
    capped: bool,
    seed: int = PILOT_SEED,
) -> dict[str, Any]:
    expected_batches = batch_counts[0] if batch_counts else 0
    # Full execution is proven against the caller's split size below; capped smoke is never eligible.
    return {
        "pass": finite,
        "epoch_indices": list(range(1, epochs + 1)),
        "update_epoch_indices": list(range(1, epochs + 1)),
        "epoch_count": epochs,
        "update_count": sum(batch_counts),
        "batch_size": TRAIN_BATCH_SIZE,
        "epoch_sample_counts": sample_counts,
        "epoch_batch_counts": batch_counts,
        "expected_batches_per_epoch": expected_batches,
        "execution": "capped_update_smoke" if capped else "full_split_epoch",
        "capped_update_smoke": capped,
        "full_data_epoch_execution": False if capped else len(set(sample_counts)) == 1,
        "deterministic_per_epoch_shuffling": True,
        "shuffle_seed_formula": f"{seed}*1000+epoch",
        "global_cosine_epochs": list(range(epochs)),
    }


def _baseline_control_flow(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    validation_inputs: torch.Tensor,
    validation_labels: torch.Tensor,
    epochs: int,
    *,
    capped: bool,
    seed: int = PILOT_SEED,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    optimizer = torch.optim.SGD(model.parameters(), 0.1, momentum=0.9, weight_decay=0.0005)
    finite = True
    sample_counts: list[int] = []
    batch_counts: list[int] = []
    scores: list[tuple[int, int]] = []
    selected_epoch = 0
    selected_score = -1
    selected_state: dict[str, torch.Tensor] = {}
    for epoch in range(1, epochs + 1):
        learning_rate = 0.1 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / epochs))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        epoch_finite, samples, batches = _train_epoch(
            model, optimizer, inputs, labels, epoch, capped=capped, seed=seed
        )
        finite = finite and epoch_finite
        sample_counts.append(samples)
        batch_counts.append(batches)
        score = _validation_score(model, validation_inputs, validation_labels)
        scores.append((epoch, score))
        if score > selected_score:
            selected_score = score
            selected_epoch = epoch
            selected_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(selected_state, strict=True)
    record = _training_record(epochs, sample_counts, batch_counts, finite, capped, seed)
    record["expected_samples_per_epoch"] = min(TRAIN_BATCH_SIZE, len(inputs)) if capped else len(inputs)
    record["expected_batches_per_epoch"] = 1 if capped else math.ceil(len(inputs) / TRAIN_BATCH_SIZE)
    record["full_data_epoch_execution"] = (not capped and all(value == len(inputs) for value in sample_counts))
    record["pass"] = record["pass"] and all(value == record["expected_samples_per_epoch"] for value in sample_counts)
    record["pass"] = record["pass"] and all(value == record["expected_batches_per_epoch"] for value in batch_counts)
    record["validation_selection"] = _selection_record(scores, selected_epoch, list(range(1, epochs + 1)))
    record["pass"] = record["pass"] and record["validation_selection"]["pass"]
    return record, selected_state


def _expected_artifact_config() -> dict[str, Any]:
    return {
        "training_batch_size": TRAIN_BATCH_SIZE,
        "round_to": ROUND_TO,
        "max_pruning_ratio": MAX_PRUNING_RATIO,
        "root_module_types": ["torch.nn.Conv2d"],
        "isomorphic": False,
        "recovery_boundaries": list(RECOVERY_BOUNDARIES),
        "recovery_optimizer": "SGD",
        "recovery_schedule": "single_cosine_30_epochs",
        "baseline_epochs": BASELINE_EPOCHS,
        "recovery_epochs": RECOVERY_EPOCHS,
        "scratch_epochs": SCRATCH_EPOCHS,
    }


def _save_artifact(
    model: nn.Module,
    architecture: str,
    output_dir: Path,
    condition: str,
    histories: list[list[list[Any]]],
    achieved: float,
    split_hashes: dict[str, str],
    fixed_input: torch.Tensor,
    searches: list[dict[str, Any]],
    random_audit: dict[str, Any] | None,
    *,
    target: float | None,
    original_macs: int,
    selected_epoch: int,
    training_execution: str,
    seed: int = PILOT_SEED,
    artifact_dir: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    artifact_dir = artifact_dir or output_dir / "artifacts" / architecture / condition
    artifact_dir.mkdir(parents=True, exist_ok=True)
    state_path = artifact_dir / "state_dict.pt"
    input_path = artifact_dir / "reload_input.pt"
    reference_path = artifact_dir / "reference_logits.pt"
    manifest_path = artifact_dir / "manifest.json"
    torch.save(model.state_dict(), state_path)
    if state_path.stat().st_size > STATE_SIZE_CAP_BYTES:
        raise ValueError("state_dict exceeds the Gate 5 size cap")
    reload_input = fixed_input[:2].detach().cpu().contiguous()
    torch.save(reload_input, input_path)
    with torch.inference_mode():
        logits = model.eval()(reload_input.to(next(model.parameters()).device)).cpu()
    torch.save(logits, reference_path)
    macs, parameters = _metrics(model, fixed_input)
    artifact_config = _expected_artifact_config()
    manifest = {
        "architecture": architecture,
        "seed": seed,
        "condition": condition,
        "target_budget": target,
        "selected_epoch": selected_epoch,
        "training_execution": training_execution,
        "state_dict": state_path.name,
        "state_dict_sha256": _sha256(state_path),
        "state_dict_bytes": state_path.stat().st_size,
        "reload_input": input_path.name,
        "reload_input_sha256": _sha256(input_path),
        "reload_input_bytes": input_path.stat().st_size,
        "reference_logits": reference_path.name,
        "reference_logits_sha256": _sha256(reference_path),
        "reference_logits_bytes": reference_path.stat().st_size,
        "channels": _channels(model),
        "macs": macs,
        "original_macs": original_macs,
        "parameters": parameters,
        "dependency_groups": histories,
        "pruning_history": [record for stage in histories for record in stage],
        "budget_search_trials": [search["trials"] for search in searches],
        "random_protection_audit": random_audit,
        "achieved_budget": achieved,
        "split_hashes": split_hashes,
        "fixed_input_sha256": hashlib.sha256(reload_input.numpy().tobytes()).hexdigest(),
        "versions": {
            "timm": importlib.metadata.version("timm").split("+")[0],
            "torchvision": importlib.metadata.version("torchvision").split("+")[0],
            "torch-pruning": importlib.metadata.version("torch-pruning").split("+")[0],
        },
        "config": artifact_config,
        "config_sha256": hashlib.sha256(json.dumps(artifact_config, sort_keys=True).encode()).hexdigest(),
        "code_sha256": _sha256(Path(__file__)),
        "environment_identifier": f"torch-{torch.__version__}_torchvision-{torchvision.__version__}_timm-{timm.__version__}",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (artifact_dir / "manifest.sha256").write_text(_sha256(manifest_path) + "\n", encoding="ascii")
    return state_path, manifest_path, manifest


def _confined_file(parent: Path, name: str) -> Path:
    if Path(name).name != name:
        raise ValueError("artifact path must be a confined filename")
    path = (parent / name).resolve(strict=True)
    if path.parent != parent.resolve() or path.is_symlink() or not path.is_file():
        raise ValueError("artifact path escapes its manifest directory")
    return path


def verify_artifact(
    manifest_path: Path,
    fixed_input: torch.Tensor | None = None,
    *,
    device: str = "cpu",
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve(strict=True)
    manifest_digest = _sha256(manifest_path)
    if expected_manifest_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256):
            raise ValueError("expected artifact manifest SHA-256 is invalid")
        if manifest_digest != expected_manifest_sha256:
            raise ValueError("artifact manifest does not match the retained report digest")
    anchor_path = _confined_file(manifest_path.parent, "manifest.sha256")
    anchor = anchor_path.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", anchor) or anchor != manifest_digest:
        raise ValueError("artifact manifest SHA-256 anchor mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_fields = {
        "architecture", "seed", "condition", "target_budget", "selected_epoch",
        "training_execution",
        "state_dict", "state_dict_sha256", "state_dict_bytes", "reload_input",
        "reload_input_sha256", "reload_input_bytes", "reference_logits",
        "reference_logits_sha256", "reference_logits_bytes", "channels", "macs",
        "original_macs", "parameters", "dependency_groups", "pruning_history",
        "budget_search_trials", "random_protection_audit", "achieved_budget",
        "split_hashes", "fixed_input_sha256", "versions", "config", "config_sha256",
        "code_sha256", "environment_identifier",
    }
    if not isinstance(manifest, dict) or set(manifest) != expected_fields:
        raise ValueError("artifact manifest fields are incomplete or unexpected")
    valid_seeds = {PILOT_SEED, *CONFIRMATORY_SEEDS, *EXPLORATORY_SEEDS}
    if manifest["seed"] not in valid_seeds or manifest["architecture"] not in (*ARCHITECTURES, "synthetic_pilot_net"):
        raise ValueError("artifact identity fields are not registered")
    if manifest["condition"] not in (*MODES, "dense_baseline"):
        raise ValueError("artifact condition is not registered")
    if not isinstance(manifest["selected_epoch"], int) or manifest["selected_epoch"] < 1:
        raise ValueError("artifact selected epoch is invalid")
    if manifest["training_execution"] not in ("full_split_epoch", "capped_update_smoke"):
        raise ValueError("artifact training execution mode is invalid")
    if manifest["target_budget"] is not None and manifest["target_budget"] not in (0.25, 0.40):
        raise ValueError("artifact target budget is invalid")
    condition = manifest["condition"]
    target = manifest["target_budget"]
    if condition in ("dense_baseline", "dense_recovery_control") and target is not None:
        raise ValueError("dense artifact must not have a pruning target")
    if condition in CONTROL_MODES and target != 0.40:
        raise ValueError("control artifact must use the frozen 40-percent target")
    if condition in CORE_MODES and target not in (0.25, 0.40):
        raise ValueError("core artifact target is invalid")
    selected_epoch = manifest["selected_epoch"]
    if condition == "dense_baseline" and not 1 <= selected_epoch <= BASELINE_EPOCHS:
        raise ValueError("dense baseline selection epoch is invalid")
    if condition == "global_l2_one_shot_architecture_trained_from_scratch" and selected_epoch != SCRATCH_EPOCHS:
        raise ValueError("scratch artifact is not post-190")
    if condition not in ("dense_baseline", "global_l2_one_shot_architecture_trained_from_scratch") and not 23 <= selected_epoch <= 30:
        raise ValueError("recovery artifact selection epoch is outside the common window")
    state_path = _confined_file(manifest_path.parent, manifest["state_dict"])
    input_path = _confined_file(manifest_path.parent, manifest["reload_input"])
    reference_path = _confined_file(manifest_path.parent, manifest["reference_logits"])
    if state_path.stat().st_size > STATE_SIZE_CAP_BYTES:
        raise ValueError("state_dict exceeds the Gate 5 size cap")
    if _sha256(state_path) != manifest["state_dict_sha256"]:
        raise ValueError("artifact SHA-256 mismatch")
    if _sha256(input_path) != manifest["reload_input_sha256"]:
        raise ValueError("reload-input SHA-256 mismatch")
    if _sha256(reference_path) != manifest["reference_logits_sha256"]:
        raise ValueError("reference-logit SHA-256 mismatch")
    if state_path.stat().st_size != manifest["state_dict_bytes"] or input_path.stat().st_size != manifest["reload_input_bytes"] or reference_path.stat().st_size != manifest["reference_logits_bytes"]:
        raise ValueError("artifact byte count mismatch")
    if manifest["code_sha256"] != _sha256(Path(__file__)):
        raise ValueError("artifact code hash mismatch")
    if manifest["config"] != _expected_artifact_config():
        raise ValueError("artifact config does not match Gate 5")
    if manifest["config_sha256"] != hashlib.sha256(json.dumps(manifest["config"], sort_keys=True).encode()).hexdigest():
        raise ValueError("artifact config hash mismatch")
    installed = verify_runtime_versions()
    if manifest["versions"] != installed:
        raise ValueError("artifact distribution versions mismatch")
    expected_environment = f"torch-{torch.__version__}_torchvision-{torchvision.__version__}_timm-{timm.__version__}"
    if manifest["environment_identifier"] != expected_environment:
        raise ValueError("artifact environment identifier mismatch")
    split_hashes = manifest["split_hashes"]
    if not isinstance(split_hashes, dict) or not split_hashes or any(
        not isinstance(name, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
        for name, value in split_hashes.items()
    ):
        raise ValueError("artifact split hashes are invalid")
    if not isinstance(manifest["dependency_groups"], list) or not isinstance(manifest["pruning_history"], list):
        raise ValueError("artifact pruning provenance is invalid")
    if [record for stage in manifest["dependency_groups"] for record in stage] != manifest["pruning_history"]:
        raise ValueError("artifact pruning history does not match dependency groups")
    if not isinstance(manifest["budget_search_trials"], list) or any(not isinstance(trials, list) for trials in manifest["budget_search_trials"]):
        raise ValueError("artifact budget-search provenance is invalid")
    expected_searches = 0 if condition in ("dense_baseline", "dense_recovery_control") else (4 if "progressive" in condition else 1)
    if len(manifest["budget_search_trials"]) != expected_searches or len(manifest["dependency_groups"]) != expected_searches:
        raise ValueError("artifact pruning-stage provenance is incomplete")
    trial_fields = {"ratio", "parameters", "macs", "achieved_reduction", "channel_vector", "dependency_groups", "root_cap_pass"}
    if any(
        not isinstance(trial, dict) or set(trial) != trial_fields
        for trials in manifest["budget_search_trials"] for trial in trials
    ):
        raise ValueError("artifact budget-search trial fields are invalid")
    if manifest["random_protection_audit"] is not None and not isinstance(manifest["random_protection_audit"], dict):
        raise ValueError("artifact random-protection provenance is invalid")
    if condition == "random_protection_global_l2_one_shot" and manifest["random_protection_audit"] is None:
        raise ValueError("random-protection artifact is missing its audit")
    if condition != "random_protection_global_l2_one_shot" and manifest["random_protection_audit"] is not None:
        raise ValueError("unexpected random-protection audit")
    model = build_model(manifest["architecture"], manifest["seed"])
    history = manifest["pruning_history"]
    if history:
        graph = tp.DependencyGraph().build_dependency(model, example_inputs=torch.zeros(1, 3, 32, 32))
        graph.load_pruning_history(history)
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    saved_inputs = torch.load(input_path, map_location="cpu", weights_only=True)
    if not isinstance(saved_inputs, torch.Tensor) or list(saved_inputs.shape) != [2, 3, 32, 32]:
        raise ValueError("saved reload input has an invalid shape")
    inputs = fixed_input[:2].cpu() if fixed_input is not None else saved_inputs
    if not torch.equal(inputs, saved_inputs):
        raise ValueError("provided reload input does not match the anchored input")
    if hashlib.sha256(inputs[:2].contiguous().numpy().tobytes()).hexdigest() != manifest["fixed_input_sha256"]:
        raise ValueError("fixed reload input hash mismatch")
    measured_macs, measured_parameters = _metrics(model, inputs)
    if not isinstance(manifest["original_macs"], int) or manifest["original_macs"] <= 0:
        raise ValueError("artifact original MAC count is invalid")
    expected_achieved = 1.0 - measured_macs / manifest["original_macs"]
    if not math.isclose(manifest["achieved_budget"], expected_achieved, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("artifact achieved budget is inconsistent with MAC counts")
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA reload requested but CUDA is unavailable")
    model = model.to(device)
    device_inputs = inputs[:2].to(device)
    with torch.inference_mode():
        logits = model.eval()(device_inputs).cpu()
    rtol, atol = ((1e-6, 1e-7) if device == "cpu" else (1e-4, 1e-5))
    checks = {
        "sha256": True,
        "manifest_sha256": True,
        "byte_count": True,
        "input_sha256": True,
        "reference_sha256": True,
        "channels": _channels(model) == manifest["channels"],
        "macs": measured_macs == manifest["macs"],
        "parameters": measured_parameters == manifest["parameters"],
        "input_hash": True,
        "code_hash": True,
        "config_hash": True,
        "versions": True,
        "environment": True,
        "split_hashes": True,
        "provenance_fields": True,
        "achieved_budget": True,
        "output_shape": list(logits.shape) == [2, NUM_CLASSES],
        "finite": bool(torch.isfinite(logits).all()),
        "logits": bool(torch.allclose(logits, reference, rtol=rtol, atol=atol)),
        "top1_identity": torch.equal(logits.argmax(1), reference.argmax(1)),
    }
    return {"pass": all(checks.values()), "checks": checks, "device": device, "output_shape": list(logits.shape), "nan_or_inf": not checks["finite"]}


def _fresh_process_reload(manifest_path: Path, device: str, expected_manifest_sha256: str) -> dict[str, Any]:
    env = os.environ.copy()
    project_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [
            sys.executable, "-m", "gate5.reload_check", str(manifest_path.resolve()),
            "--device", device, "--expected-manifest-sha256", expected_manifest_sha256,
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if completed.returncode:
        raise RuntimeError(f"fresh-process {device} reload failed: {completed.stderr.strip()}")
    return json.loads(completed.stdout)


def _run_mode(
    architecture: str,
    mode: str,
    train_inputs: torch.Tensor,
    train_labels: torch.Tensor,
    validation_inputs: torch.Tensor,
    validation_labels: torch.Tensor,
    calibration_inputs: torch.Tensor,
    calibration_labels: torch.Tensor,
    config: PilotConfig,
    split_hashes: dict[str, str],
    baseline_path: Path,
    baseline_state_hash: str,
    target: float | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    execution_device = "cuda" if not config.synthetic else "cpu"
    model = build_model(architecture, config.seed).to(execution_device).eval()
    model.load_state_dict(torch.load(baseline_path, map_location="cpu", weights_only=True), strict=True)
    start_hash_equal = _state_hash(model) == baseline_state_hash
    example = calibration_inputs[:1]
    original_macs, _ = _metrics(model, example)
    original_root_channels = {
        name: module.out_channels for name, module in model.named_modules() if isinstance(module, nn.Conv2d)
    }
    dense_recovery = mode == "dense_recovery_control"
    scratch = mode == "global_l2_one_shot_architecture_trained_from_scratch"
    random_protection = mode == "random_protection_global_l2_one_shot"
    protected: tuple[str, ...] = ()
    sensitivity_protected: tuple[str, ...] = ()
    random_audit: dict[str, Any] | None = None
    if (mode.endswith("protected") and not mode.endswith("unprotected")) or random_protection:
        sensitivity_protected = select_protected_roots(
            model, example, calibration_inputs, calibration_labels, config.calibration_batch_size
        )
        protected = sensitivity_protected
    if random_protection:
        protected, random_audit = _random_protection_selection(
            model, example, sensitivity_protected, config.seed
        )
    kind = "taylor" if "taylor" in mode else "l2"
    if kind == "taylor":
        _prepare_taylor(model, calibration_inputs, calibration_labels, config.calibration_batch_size)
    global_pruning = "uniform_local" not in mode
    progressive = "progressive" in mode
    histories: list[list[list[Any]]] = []
    searches: list[dict[str, Any]] = []
    prune_before_segments: list[int] = []
    scratch_reinitialized = False
    scratch_control: dict[str, Any] | None = None
    recovery_epochs = list(range(1, RECOVERY_EPOCHS + 1))
    recovery_updates: list[int] = []
    reset_epochs: list[int] = []
    recovery_finite = True
    optimizer: torch.optim.SGD | None = None
    sample_counts: list[int] = []
    batch_counts: list[int] = []
    selection_scores: list[tuple[int, int]] = []
    selected_epoch = 0
    selected_score = -1
    selected_state: dict[str, torch.Tensor] = {}
    capped = (config.synthetic and config.fast) or config.integration_smoke
    for epoch in recovery_epochs:
        if epoch in RECOVERY_BOUNDARIES:
            stage_index = RECOVERY_BOUNDARIES.index(epoch)
            if not dense_recovery and (progressive or stage_index == 0):
                fraction = (stage_index + 1) / 4.0 if progressive else 1.0
                model, search = deterministic_ratio_search(
                    model,
                    example,
                    float(target) * fraction,
                    original_macs=original_macs,
                    kind=kind,
                    global_pruning=global_pruning,
                    protected_names=protected,
                    iterations=config.search_iterations,
                    original_root_channels=original_root_channels,
                )
                histories.append(search["pruning_history"])
                searches.append(search)
                prune_before_segments.append(epoch)
                if scratch:
                    scratch_reinitialized = _reinitialize_retained_modules(model, config.seed)
                    break
            learning_rate = 0.01 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / 30.0))
            optimizer = torch.optim.SGD(model.parameters(), learning_rate, momentum=0.9, weight_decay=0.0005)
            if optimizer.state:
                raise RuntimeError("recovery optimizer did not reset with empty state")
            reset_epochs.append(epoch)
        if optimizer is None:
            raise RuntimeError("recovery optimizer was not initialized")
        learning_rate = 0.01 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / 30.0))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        epoch_finite, samples, batches = _train_epoch(
            model, optimizer, train_inputs, train_labels, epoch, capped=capped, seed=config.seed
        )
        recovery_finite = epoch_finite and recovery_finite
        sample_counts.append(samples)
        batch_counts.append(batches)
        recovery_updates.append(epoch)
        if epoch >= 23:
            score = _validation_score(model, validation_inputs, validation_labels)
            selection_scores.append((epoch, score))
            if score > selected_score:
                selected_score = score
                selected_epoch = epoch
                selected_state = copy.deepcopy(model.state_dict())
    if scratch:
        scratch_optimizer = torch.optim.SGD(model.parameters(), 0.1, momentum=0.9, weight_decay=0.0005)
        scratch_samples: list[int] = []
        scratch_batches: list[int] = []
        scratch_finite = True
        for epoch in range(1, SCRATCH_EPOCHS + 1):
            learning_rate = 0.1 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / SCRATCH_EPOCHS))
            for group in scratch_optimizer.param_groups:
                group["lr"] = learning_rate
            epoch_finite, samples, batches = _train_epoch(
                model, scratch_optimizer, train_inputs, train_labels, epoch, capped=capped, seed=config.seed
            )
            scratch_finite = scratch_finite and epoch_finite
            scratch_samples.append(samples)
            scratch_batches.append(batches)
        scratch_control = _training_record(
            SCRATCH_EPOCHS, scratch_samples, scratch_batches, scratch_finite, capped, config.seed
        )
        scratch_control["expected_samples_per_epoch"] = min(TRAIN_BATCH_SIZE, len(train_inputs)) if capped else len(train_inputs)
        scratch_control["expected_batches_per_epoch"] = 1 if capped else math.ceil(len(train_inputs) / TRAIN_BATCH_SIZE)
        scratch_control["full_data_epoch_execution"] = not capped and all(value == len(train_inputs) for value in scratch_samples)
        scratch_control["pass"] = scratch_control["pass"] and all(
            value == scratch_control["expected_samples_per_epoch"] for value in scratch_samples
        ) and all(value == scratch_control["expected_batches_per_epoch"] for value in scratch_batches)
        selected_epoch = SCRATCH_EPOCHS
        recovery_check = {
            "applicable": False,
            "pass": None,
            "reason": "scratch control uses only the frozen 190-epoch scratch schedule",
            "epoch_indices": [],
            "update_epoch_indices": [],
            "update_count": 0,
            "reset_epochs": [],
            "optimizer_resets": 0,
            "prune_before_segments": prune_before_segments,
        }
    else:
        model.load_state_dict(selected_state, strict=True)
        recovery_training = _training_record(
            RECOVERY_EPOCHS, sample_counts, batch_counts, recovery_finite, capped, config.seed
        )
        recovery_training["expected_samples_per_epoch"] = min(TRAIN_BATCH_SIZE, len(train_inputs)) if capped else len(train_inputs)
        recovery_training["expected_batches_per_epoch"] = 1 if capped else math.ceil(len(train_inputs) / TRAIN_BATCH_SIZE)
        recovery_training["full_data_epoch_execution"] = not capped and all(value == len(train_inputs) for value in sample_counts)
        recovery_training["pass"] = recovery_training["pass"] and all(
            value == recovery_training["expected_samples_per_epoch"] for value in sample_counts
        ) and all(value == recovery_training["expected_batches_per_epoch"] for value in batch_counts)
        selection = _selection_record(selection_scores, selected_epoch, list(range(23, 31)))
        recovery_check = {
            **recovery_training,
            "applicable": True,
            "pass": recovery_training["pass"] and reset_epochs == list(RECOVERY_BOUNDARIES) and selection["pass"],
            "reset_epochs": reset_epochs,
            "optimizer_resets": len(reset_epochs),
            "global_cosine_continuity": True,
            "prune_before_segments": prune_before_segments,
            "validation_selection": selection,
        }
    macs, _ = _metrics(model, example)
    achieved = 1.0 - macs / original_macs
    budget_matched = target is not None and abs(achieved - target) <= 0.01
    with torch.inference_mode():
        output = model(calibration_inputs[:2].to(execution_device)).cpu()
    if execution_device == "cuda":
        model = model.cpu()
        torch.cuda.empty_cache()
    artifact_inputs, _ = _fixed_synthetic_data()
    artifact_dir = config.output_dir / "artifacts" / architecture / ("no_target" if target is None else f"target_{int(target * 100)}") / mode
    state_path, manifest_path, manifest = _save_artifact(
        model, architecture, config.output_dir, mode, histories, achieved, split_hashes,
        artifact_inputs, searches, random_audit, target=target, original_macs=original_macs,
        selected_epoch=selected_epoch, artifact_dir=artifact_dir,
        training_execution="capped_update_smoke" if capped else "full_split_epoch",
        seed=config.seed,
    )
    manifest_digest = _sha256(manifest_path)
    cpu_reload = _fresh_process_reload(manifest_path, "cpu", manifest_digest)
    cuda_reload = _fresh_process_reload(manifest_path, "cuda", manifest_digest) if torch.cuda.is_available() else {
        "applicable": False, "pass": None, "reason": "CUDA unavailable"
    }
    if not config.keep_artifacts:
        state_path.unlink()
        (manifest_path.parent / manifest["reload_input"]).unlink()
        (manifest_path.parent / manifest["reference_logits"]).unlink()
        (manifest_path.parent / "manifest.sha256").unlink()
        manifest_path.unlink()
    budget_eligibility = {
        "applicable": not config.synthetic and not dense_recovery,
        "pass": budget_matched if not config.synthetic and not dense_recovery else None,
        "reason": None if not config.synthetic and not dense_recovery else (
            "synthetic diagnostic is not budget eligible" if config.synthetic else "dense comparator has no pruning target"
        ),
    }
    cuda_pass = cuda_reload["pass"] if cuda_reload.get("applicable", True) else True
    technical_pass = (
        cpu_reload["pass"]
        and cuda_pass
        and (scratch_control["pass"] if scratch else recovery_check["pass"])
        and start_hash_equal
        and bool(torch.isfinite(output).all())
        and (not scratch or scratch_reinitialized)
        and (not random_protection or len(protected) == len(sensitivity_protected))
    )
    return {
        "condition": mode,
        "target_budget": target,
        "pass": technical_pass,
        "technical_pass": technical_pass,
        "analysis_eligible": budget_eligibility["pass"] if budget_eligibility["applicable"] else None,
        "exception": None,
        "nan_or_inf": not bool(torch.isfinite(output).all()),
        "input_shape": list(calibration_inputs[:2].shape),
        "output_shape": list(output.shape),
        "achieved_budget": achieved,
        "budget_eligibility": budget_eligibility,
        "channel_check": _channels(model) == manifest["channels"],
        "artifact_check": _sha256(state_path) == manifest["state_dict_sha256"] if state_path.exists() else cpu_reload["checks"]["sha256"],
        "manifest_sha256": manifest_digest,
        "reload_check": {"cpu": cpu_reload, "cuda": cuda_reload},
        "start_hash_equal": start_hash_equal,
        "recovery_check": recovery_check,
        "scratch_control_check": scratch_control,
        "scratch_reinitialization_check": scratch_reinitialized if scratch else None,
        "random_protection_check": {
            "pass": len(protected) == len(sensitivity_protected),
            "protected_root_count": len(protected),
        } if random_protection else None,
        "storage_bytes": manifest["state_dict_bytes"],
        "wall_time_seconds": time.perf_counter() - started,
    }


def evaluate_core_block(
    conditions: list[dict[str, Any]], architecture: str, target: float | None = None, *, synthetic: bool = False
) -> dict[str, Any]:
    core = [
        row for row in conditions
        if row["architecture"] == architecture
        and row["condition"] in CORE_MODES
        and (target is None or row.get("target_budget") == target)
    ]
    achieved = [row["achieved_budget"] for row in core if row["achieved_budget"] is not None]
    complete = len(core) == 4 and {row["condition"] for row in core} == set(CORE_MODES)
    spread = max(achieved) - min(achieved) if complete and len(achieved) == len(CORE_MODES) else None
    applicable = complete and not synthetic
    passed = (
        all(row.get("budget_eligibility", {}).get("pass") for row in core)
        and spread is not None and spread <= 0.01
    ) if applicable else None
    return {
        "architecture": architecture,
        "target_budget": target,
        "applicable": applicable,
        "pass": passed,
        "complete": complete,
        "achieved_budget_spread": spread,
        "reason": None if applicable else (
            "synthetic diagnostic is not budget eligible" if synthetic and complete else "core block not selected"
        ),
    }


def _write_failure_report(output_dir: Path, exc: Exception, started: float, seed: int = PILOT_SEED) -> dict[str, Any]:
    report = {
        "gate": 5,
        "seed": seed,
        "pass": False,
        "technical_pass": False,
        "execution_status": "technical_failed",
        "analysis_eligible": None,
        "eligibility_status": "not_established",
        "overall_status": "technical_failed",
        "exception": {"class": type(exc).__name__, "message": str(exc)},
        "exceptions": [f"{type(exc).__name__}: {exc}"],
        "structural_audits": [],
        "baseline_checks": [],
        "conditions": [],
        "core_block_checks": [],
        "wall_time_seconds": time.perf_counter() - started,
        "storage_bytes": 0,
        "outcomes_blinded": True,
    }
    (output_dir / "technical_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _write_progress_report(
    output_dir: Path,
    started: float,
    audits: list[dict[str, Any]],
    baseline_checks: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
    status: str,
    seed: int = PILOT_SEED,
) -> None:
    report = {
        "gate": 5,
        "seed": seed,
        "status": status,
        "pass": False,
        "technical_pass": False,
        "execution_status": "in_progress",
        "analysis_eligible": None,
        "eligibility_status": "not_established",
        "overall_status": "in_progress",
        "outcomes_blinded": True,
        "structural_audits": audits,
        "baseline_checks": baseline_checks,
        "conditions": conditions,
        "exceptions": [item["exception"] for item in conditions if item.get("exception")],
        "wall_time_seconds": time.perf_counter() - started,
    }
    path = output_dir / "technical_report.partial.json"
    staged = output_dir / "technical_report.partial.json.tmp"
    staged.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(staged, path)


def _validate_production_matrix(config: PilotConfig) -> None:
    if len(config.architectures) != len(ARCHITECTURES) or set(config.architectures) != set(ARCHITECTURES):
        raise ValueError("non-synthetic execution requires all frozen architectures exactly once")
    if len(config.modes) != len(MODES) or set(config.modes) != set(MODES):
        raise ValueError("non-synthetic execution requires every frozen condition exactly once")
    if config.target != 0.40:
        raise ValueError("non-synthetic execution runs the frozen 25/40 matrix; --target must remain 0.40")
    protocol_path = Path(__file__).resolve().parents[1] / "configs" / "phase2_protocol_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if tuple(protocol["pruning"]["controls_at_40_percent"]) != CONTROL_MODES:
        raise RuntimeError("Gate 5 condition IDs do not match the machine-readable frozen protocol")
    if protocol["pruning"]["achieved_mac_reduction_targets_percent"] != [25.0, 40.0]:
        raise RuntimeError("Gate 5 targets do not match the machine-readable frozen protocol")
    confirmatory = tuple(protocol["architectures"]["confirmatory"])
    exploratory = tuple(protocol["architectures"]["exploratory"])
    if confirmatory + exploratory != ARCHITECTURES:
        raise RuntimeError("Gate 5 architecture applicability does not match the machine-readable frozen protocol")


def _condition_jobs(config: PilotConfig, architecture: str) -> list[tuple[str, float | None]]:
    if config.synthetic:
        return [(mode, None if mode == "dense_recovery_control" else config.target) for mode in config.modes]
    jobs = []
    if architecture in ARCHITECTURES[:2]:
        jobs += [(mode, 0.25) for mode in CORE_MODES]
    jobs += [(mode, 0.40) for mode in CORE_MODES]
    jobs += [(mode, 0.40) for mode in CONTROL_MODES]
    jobs += [("dense_recovery_control", None)]
    return jobs


def _protocol_lock_hashes() -> dict[str, str]:
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    names = (
        "protocol_v1.lock.json",
        "protocol_amendment_001.lock.json",
        "protocol_amendment_002.lock.json",
        "protocol_amendment_003.lock.json",
    )
    paths = [config_dir / name for name in names]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("effective v1.3 protocol lock set is incomplete")
    return {f"protocol_lock:{path.name}": _sha256(path) for path in paths}


def run_pilot(config: PilotConfig) -> dict[str, Any]:
    started = time.perf_counter()
    if config.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {config.output_dir}")
    config.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        return _run_pilot(config, started)
    except Exception as exc:
        return _write_failure_report(config.output_dir, exc, started, config.seed)


def _run_pilot(config: PilotConfig, started: float) -> dict[str, Any]:
    set_determinism(config.seed)
    if config.scientific and (config.synthetic or config.fast or config.integration_smoke):
        raise ValueError("scientific execution cannot use synthetic, fast, or integration-smoke modes")
    if not config.scientific and config.seed != PILOT_SEED:
        raise ValueError("Gate 5 diagnostics require excluded seed 2025")
    if config.synthetic and config.bundle is not None:
        raise ValueError("synthetic mode cannot receive a custody bundle")
    if config.synthetic and config.integration_smoke:
        raise ValueError("--integration-smoke requires the real train-only bundle")
    if not config.synthetic and config.bundle is None:
        raise ValueError("real-data pilot requires --bundle")
    if not config.synthetic and config.transfer_receipt is None:
        raise ValueError("real-data pilot requires --transfer-receipt")
    if not config.synthetic and config.expected_receipt_sha256 is None:
        raise ValueError("real-data pilot requires --expected-receipt-sha256")
    if config.fast and not config.synthetic:
        raise ValueError("--fast is restricted to synthetic dry runs")
    if not config.synthetic and config.search_iterations != SEARCH_ITERATIONS:
        raise ValueError("real-data pilot requires 12 search iterations")
    if not config.synthetic and config.calibration_batch_size != 128:
        raise ValueError("real-data pilot requires calibration batch size 128")
    if not config.synthetic and config.target not in (0.25, 0.40):
        raise ValueError("real-data target must be 0.25 or 0.40")
    if not 0 < config.target < 1:
        raise ValueError("target must be between zero and one")
    if config.synthetic and config.target != 0.40:
        raise ValueError("synthetic diagnostic requires the frozen 40-percent target")
    if not config.synthetic:
        if config.scientific:
            if len(config.architectures) != 1 or config.architectures[0] not in ARCHITECTURES:
                raise ValueError("scientific execution requires exactly one registered architecture")
            expected_seeds = EXPLORATORY_SEEDS if config.architectures[0] == ARCHITECTURES[2] else CONFIRMATORY_SEEDS
            if config.seed not in expected_seeds:
                raise ValueError("scientific seed is not registered for the selected architecture")
            if len(config.modes) != len(MODES) or set(config.modes) != set(MODES):
                raise ValueError("scientific execution requires every frozen condition exactly once")
            if not config.keep_artifacts:
                raise ValueError("scientific execution must retain artifacts")
        else:
            _validate_production_matrix(config)
        if not torch.cuda.is_available():
            raise RuntimeError("real-data Gate 5 requires CUDA for the mandatory fresh-process reload audit")
    if config.synthetic:
        all_inputs, all_labels = _fixed_synthetic_data()
        train_inputs, train_labels = all_inputs[:6], all_labels[:6]
        validation_inputs, validation_labels = all_inputs[6:], all_labels[6:]
        calibration_inputs, calibration_labels = all_inputs, all_labels
        split_hashes = {
            "synthetic_train": hashlib.sha256(train_inputs.numpy().tobytes()).hexdigest(),
            "synthetic_validation": hashlib.sha256(validation_inputs.numpy().tobytes()).hexdigest(),
            "synthetic_calibration": hashlib.sha256(calibration_inputs.numpy().tobytes()).hexdigest(),
        }
    else:
        verify_runtime_versions()
        verify_transfer_receipt(config.bundle, config.transfer_receipt, config.expected_receipt_sha256)
        bundle = load_development_bundle(config.bundle)
        train_inputs, train_labels = _split_tensors(bundle, bundle.train_indices)
        validation_inputs, validation_labels = _split_tensors(bundle, bundle.val_indices)
        calibration_inputs, calibration_labels = _calibration_tensors(bundle, None)
        split_hashes = {
            **bundle.split_hashes,
            "transfer_receipt": config.expected_receipt_sha256.lower(),
            "bundle_manifest": _sha256(bundle.manifest_path),
            **_protocol_lock_hashes(),
        }
    architectures = ("synthetic_pilot_net",) if config.fast else config.architectures
    audits = [structural_audit(name, seed=config.seed) for name in architectures]
    conditions: list[dict[str, Any]] = []
    baseline_checks: list[dict[str, Any]] = []
    _write_progress_report(config.output_dir, started, audits, baseline_checks, conditions, "initialized", config.seed)
    for architecture in architectures:
        execution_device = "cuda" if not config.synthetic else "cpu"
        baseline = build_model(architecture, config.seed).to(execution_device).eval()
        baseline_control, _ = _baseline_control_flow(
            baseline, train_inputs, train_labels, validation_inputs, validation_labels,
            BASELINE_EPOCHS,
            capped=(config.synthetic and config.fast) or config.integration_smoke,
            seed=config.seed,
        )
        if execution_device == "cuda":
            baseline = baseline.cpu()
            torch.cuda.empty_cache()
        baseline_dir = config.output_dir / "baselines" / architecture
        original_macs, _ = _metrics(baseline, calibration_inputs[:1])
        artifact_inputs, _ = _fixed_synthetic_data()
        baseline_path, baseline_manifest_path, baseline_manifest = _save_artifact(
            baseline, architecture, config.output_dir, "dense_baseline", [], 0.0,
            split_hashes, artifact_inputs, [], None, target=None,
            original_macs=original_macs,
            selected_epoch=baseline_control["validation_selection"]["selected_epoch"],
            training_execution=(
                "capped_update_smoke"
                if (config.synthetic and config.fast) or config.integration_smoke
                else "full_split_epoch"
            ),
            seed=config.seed,
            artifact_dir=baseline_dir,
        )
        baseline_state_hash = _state_hash(baseline)
        baseline_manifest_digest = _sha256(baseline_manifest_path)
        baseline_cpu_reload = _fresh_process_reload(baseline_manifest_path, "cpu", baseline_manifest_digest)
        baseline_cuda_reload = _fresh_process_reload(baseline_manifest_path, "cuda", baseline_manifest_digest) if torch.cuda.is_available() else {
            "applicable": False, "pass": None, "reason": "CUDA unavailable"
        }
        baseline_checks.append({
            "architecture": architecture,
            **baseline_control,
            "pass": baseline_control["pass"] and baseline_cpu_reload["pass"]
            and (baseline_cuda_reload["pass"] if baseline_cuda_reload.get("applicable", True) else True),
            "checkpoint_saved": baseline_path.is_file(),
            "checkpoint_hash_verified": _sha256(baseline_path) == baseline_manifest["state_dict_sha256"],
            "manifest_hash_verified": _sha256(baseline_manifest_path) == (baseline_dir / "manifest.sha256").read_text(encoding="ascii").strip(),
            "manifest_sha256": baseline_manifest_digest,
            "reload_check": {"cpu": baseline_cpu_reload, "cuda": baseline_cuda_reload},
        })
        _write_progress_report(
            config.output_dir, started, audits, baseline_checks, conditions,
            f"baseline_complete:{architecture}",
            config.seed,
        )
        for mode, target in _condition_jobs(config, architecture):
            try:
                result = _run_mode(
                    architecture, mode, train_inputs, train_labels, validation_inputs,
                    validation_labels, calibration_inputs, calibration_labels, config,
                    split_hashes, baseline_path, baseline_state_hash, target,
                )
            except Exception as exc:
                result = {
                    "condition": mode,
                    "pass": False,
                    "technical_pass": False,
                    "analysis_eligible": False if not config.synthetic and target is not None else None,
                    "exception": f"{type(exc).__name__}: {exc}",
                    "exception_class": type(exc).__name__,
                    "exception_message": str(exc),
                    "nan_or_inf": None,
                    "input_shape": list(calibration_inputs.shape),
                    "output_shape": None,
                    "target_budget": target,
                    "achieved_budget": None,
                    "budget_eligibility": {
                        "applicable": not config.synthetic and target is not None,
                        "pass": False if not config.synthetic and target is not None else None,
                        "reason": "condition failed before eligibility could be established",
                    },
                    "channel_check": False,
                    "artifact_check": False,
                    "reload_check": False,
                    "storage_bytes": None,
                    "wall_time_seconds": None,
                }
            conditions.append({"architecture": architecture, **result})
            _write_progress_report(
                config.output_dir, started, audits, baseline_checks, conditions,
                f"condition_complete:{architecture}:{mode}:{target}",
                config.seed,
            )
    targets = (config.target,) if config.synthetic else (0.25, 0.40)
    block_checks = [
        evaluate_core_block(conditions, architecture, target, synthetic=config.synthetic)
        for architecture in architectures for target in targets
    ]
    blocks_pass = all(item["pass"] for item in block_checks if item["applicable"])
    technical_pass = (
        all(item["pass"] for item in audits)
        and all(item["pass"] for item in baseline_checks)
        and all(item.get("technical_pass", item["pass"]) for item in conditions)
    )
    eligible_conditions = [
        item["budget_eligibility"]["pass"]
        for item in conditions
        if item.get("budget_eligibility", {}).get("applicable")
    ]
    analysis_eligible = blocks_pass and all(eligible_conditions)
    if not eligible_conditions:
        eligibility_status = "not_applicable"
    elif analysis_eligible:
        eligibility_status = "eligible"
    else:
        eligibility_status = "mixed_unmatched"
    report = {
        "gate": 5,
        "seed": config.seed,
        "run_type": "scientific_training" if config.scientific else "gate5_diagnostic",
        "synthetic": config.synthetic,
        "pass": technical_pass,
        "technical_pass": technical_pass,
        "execution_status": "completed" if technical_pass else "technical_failed",
        "analysis_eligible": analysis_eligible if eligible_conditions else None,
        "eligibility_status": eligibility_status,
        "overall_status": (
            "completed_eligible"
            if technical_pass and eligibility_status == "eligible"
            else "completed_with_unmatched_blocks"
            if technical_pass and eligibility_status == "mixed_unmatched"
            else "completed_diagnostic"
            if technical_pass
            else "technical_failed"
        ),
        "exceptions": [item["exception"] for item in conditions if item["exception"]],
        "structural_audits": audits,
        "baseline_checks": baseline_checks,
        "conditions": conditions,
        "core_block_checks": block_checks,
        "wall_time_seconds": time.perf_counter() - started,
        "storage_bytes": sum(item["storage_bytes"] or 0 for item in conditions),
        "diagnostic_only": not config.scientific,
        "scientific": config.scientific,
        "integration_smoke": config.integration_smoke,
        "outcomes_blinded": True,
    }
    report_path = config.output_dir / "technical_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_progress_report(config.output_dir, started, audits, baseline_checks, conditions, "completed", config.seed)
    return report
