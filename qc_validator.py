"""Non-production deterministic checks for image/mask QC.

This module intentionally does not make leakage or release decisions. Reference-
dependent exact membership is BLOCKED when no approved reference manifest is
provided, and near-duplicate checking is not implemented here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError


_IMAGE_PATTERN = re.compile(r"^add_(?P<batch>B[^_]+)_(?P<index>\d{4})\.jpg$")
_MASK_PATTERN = re.compile(r"^add_(?P<batch>B[^_]+)_(?P<index>\d{4})_train_id\.png$")
_ALLOWED_MASK_VALUES = set(range(19)) | {255}


@dataclass(frozen=True)
class CheckResult:
    check_id: str
    status: str
    message: str
    paths: tuple[str, ...] = ()
    severity: str | None = None


@dataclass(frozen=True)
class ValidationReport:
    batch_id: str
    overall_status: str
    results: tuple[CheckResult, ...]

    def as_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "overall_status": self.overall_status,
            "results": [asdict(result) for result in self.results],
        }


def _result(check_id: str, status: str, message: str, paths: Iterable[Path] = (), severity: str | None = None) -> CheckResult:
    return CheckResult(check_id, status, message, tuple(str(path) for path in paths), severity)


def _status(results: list[CheckResult]) -> str:
    if any(item.status == "FAIL" for item in results):
        return "BLOCKED"
    if any(item.status in {"BLOCKED", "REVIEW_REQUIRED"} for item in results):
        return "BLOCKED"
    return "PASS"


def _files(directory: Path, suffix: str) -> list[Path]:
    return sorted(path for path in directory.glob(f"*{suffix}") if path.is_file())


def _pair_key(name: str, pattern: re.Pattern[str]) -> tuple[str, str] | None:
    match = pattern.match(name)
    return (match.group("batch"), match.group("index")) if match else None


def _check_pairing(images: list[Path], masks: list[Path]) -> CheckResult:
    image_keys = {_pair_key(path.name, _IMAGE_PATTERN) for path in images}
    mask_keys = {_pair_key(path.name, _MASK_PATTERN) for path in masks}
    image_keys.discard(None)
    mask_keys.discard(None)
    if image_keys == mask_keys and len(image_keys) == len(images) == len(masks):
        return _result("DET-PAIR-01", "PASS", "Every image has exactly one matching mask.")
    return _result("DET-PAIR-01", "FAIL", "Image/mask pairing is incomplete or contains duplicate keys.", images + masks, "nang")


def _check_names(images: list[Path], masks: list[Path], batch_id: str) -> CheckResult:
    invalid = [path for path in images if _pair_key(path.name, _IMAGE_PATTERN) is None]
    invalid += [path for path in masks if _pair_key(path.name, _MASK_PATTERN) is None]
    wrong_batch = [path for path in images + masks if (key := _pair_key(path.name, _IMAGE_PATTERN if path in images else _MASK_PATTERN)) and key[0] != batch_id]
    invalid += wrong_batch
    if not invalid:
        return _result("DET-NAME-01", "PASS", "All filenames match the batch naming contract.")
    return _result("DET-NAME-01", "FAIL", "One or more filenames violate the naming contract.", invalid, "nang")


def _check_readability(paths: list[Path]) -> CheckResult:
    unreadable: list[Path] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, UnidentifiedImageError):
            unreadable.append(path)
    if not unreadable:
        return _result("DET-READ-01", "PASS", "All image and mask files are readable.")
    return _result("DET-READ-01", "FAIL", "One or more files are unreadable.", unreadable, "nang")


def _check_masks(masks: list[Path]) -> list[CheckResult]:
    invalid_shape: list[Path] = []
    invalid_mode: list[Path] = []
    invalid_domain: list[Path] = []
    for path in masks:
        try:
            with Image.open(path) as image:
                if image.size != (1280, 720):
                    invalid_shape.append(path)
                if image.mode != "L" or image.format != "PNG":
                    invalid_mode.append(path)
                if image.mode == "L":
                    values = set(image.get_flattened_data())
                    if not values <= _ALLOWED_MASK_VALUES:
                        invalid_domain.append(path)
        except (OSError, UnidentifiedImageError):
            invalid_shape.append(path)
            invalid_mode.append(path)
            invalid_domain.append(path)
    return [
        _result("DET-SHAPE-01", "FAIL" if invalid_shape else "PASS", "Mask dimensions must be 1280x720." if invalid_shape else "All masks are 1280x720.", invalid_shape, "nang" if invalid_shape else None),
        _result("DET-MODE-01", "FAIL" if invalid_mode else "PASS", "Masks must be one-channel PNG mode L." if invalid_mode else "All masks are one-channel PNG mode L.", invalid_mode, "nang" if invalid_mode else None),
        _result("DET-DOMAIN-01", "FAIL" if invalid_domain else "PASS", "Mask values must be 0-18 or 255." if invalid_domain else "All mask values are in the allowed domain.", invalid_domain, "nang" if invalid_domain else None),
    ]


def _read_manifest(path: Path) -> tuple[list[dict[str, str]], CheckResult | None]:
    try:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"file", "batch_id", "sha256"}
            if not required <= set(reader.fieldnames or []):
                return [], _result("DET-MANIFEST-01", "FAIL", "Manifest is missing required fields.", [path], "nang")
            return list(reader), None
    except (OSError, csv.Error):
        return [], _result("DET-MANIFEST-01", "FAIL", "Manifest cannot be read.", [path], "nang")


def _check_manifest(images: list[Path], manifest_path: Path, batch_id: str) -> tuple[CheckResult, list[dict[str, str]]]:
    rows, error = _read_manifest(manifest_path)
    if error:
        return error, rows
    names = [row.get("file", "") for row in rows]
    if len(rows) != len(set(names)) or set(names) != {path.name for path in images} or any(row.get("batch_id") != batch_id for row in rows):
        return _result("DET-MANIFEST-01", "FAIL", "Manifest rows do not exactly match the image set and batch.", [manifest_path], "nang"), rows
    return _result("DET-MANIFEST-01", "PASS", "Manifest has one matching row per image."), rows


def _check_hashes(images: list[Path], rows: list[dict[str, str]]) -> CheckResult:
    by_name = {row.get("file"): row for row in rows}
    bad: list[Path] = []
    for path in images:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if by_name.get(path.name, {}).get("sha256", "").strip().lower() != digest:
            bad.append(path)
    if not bad:
        return _result("DET-HASH-01", "PASS", "Image SHA-256 values match the manifest.")
    return _result("DET-HASH-01", "FAIL", "One or more image SHA-256 values do not match the manifest.", bad, "nang")


def validate_batch(images_dir: Path, masks_dir: Path, manifest_path: Path, batch_id: str, reference_manifest: Path | None = None) -> ValidationReport:
    images = _files(images_dir, ".jpg")
    masks = _files(masks_dir, ".png")
    results = [_check_pairing(images, masks), _check_names(images, masks, batch_id), _check_readability(images + masks)]
    results.extend(_check_masks(masks))
    manifest_result, rows = _check_manifest(images, manifest_path, batch_id)
    results.append(manifest_result)
    results.append(_check_hashes(images, rows) if manifest_result.status == "PASS" else _result("DET-HASH-01", "BLOCKED", "Manifest validation failed; hash comparison is unavailable."))
    if reference_manifest is None:
        results.append(_result("DET-EXACT-01", "BLOCKED", "Approved reference manifest was not supplied; exact membership is not evaluated."))
    else:
        results.append(_result("DET-EXACT-01", "REVIEW_REQUIRED", "Reference manifest integration is not implemented in this non-production slice.", [reference_manifest]))
    return ValidationReport(batch_id, _status(results), tuple(results))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run non-production deterministic QC checks.")
    parser.add_argument("images_dir", type=Path)
    parser.add_argument("masks_dir", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--batch-id", required=True)
    args = parser.parse_args()
    report = validate_batch(args.images_dir, args.masks_dir, args.manifest, args.batch_id)
    print(json.dumps(report.as_dict(), indent=2))
    return 0 if report.overall_status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
