import csv
import hashlib
from pathlib import Path

from PIL import Image

from qc_validator import validate_batch


IMAGE_NAME = "add_B01_0001.jpg"
MASK_NAME = "add_B01_0001_train_id.png"


def write_valid_fixture(root: Path) -> Path:
    images = root / "images"
    masks = root / "masks"
    images.mkdir()
    masks.mkdir()
    Image.new("RGB", (4, 3), (10, 20, 30)).save(images / IMAGE_NAME, format="JPEG")
    Image.new("L", (1280, 720), 1).save(masks / MASK_NAME, format="PNG")
    digest = hashlib.sha256((images / IMAGE_NAME).read_bytes()).hexdigest()
    manifest = root / "data_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "batch_id", "sha256"])
        writer.writeheader()
        writer.writerow({"file": IMAGE_NAME, "batch_id": "B01", "sha256": digest})
    return manifest


def statuses(report):
    return {(item.check_id, item.status) for item in report.results}


def test_valid_fixture_passes_deterministic_checks(tmp_path):
    manifest = write_valid_fixture(tmp_path)

    report = validate_batch(tmp_path / "images", tmp_path / "masks", manifest, batch_id="B01")

    assert report.overall_status == "BLOCKED"
    deterministic = {
        (check_id, status)
        for check_id, status in statuses(report)
        if check_id != "DET-EXACT-01"
    }
    assert all(status == "PASS" for _, status in deterministic)
    assert {check_id for check_id, _ in statuses(report)} >= {
        "DET-PAIR-01",
        "DET-NAME-01",
        "DET-READ-01",
        "DET-SHAPE-01",
        "DET-MODE-01",
        "DET-DOMAIN-01",
        "DET-MANIFEST-01",
        "DET-HASH-01",
        "DET-EXACT-01",
    }


def test_invalid_mask_is_reported_without_repairing_input(tmp_path):
    manifest = write_valid_fixture(tmp_path)
    mask_path = tmp_path / "masks" / MASK_NAME
    Image.new("RGB", (1280, 720), (1, 2, 3)).save(mask_path, format="PNG")

    report = validate_batch(tmp_path / "images", tmp_path / "masks", manifest, batch_id="B01")

    result_by_check = {item.check_id: item for item in report.results}
    assert result_by_check["DET-MODE-01"].status == "FAIL"
    assert result_by_check["DET-SHAPE-01"].status == "PASS"
    assert mask_path.exists()


def test_missing_reference_keeps_exact_check_blocked(tmp_path):
    manifest = write_valid_fixture(tmp_path)

    report = validate_batch(tmp_path / "images", tmp_path / "masks", manifest, batch_id="B01")

    exact = next(item for item in report.results if item.check_id == "DET-EXACT-01")
    assert exact.status == "BLOCKED"
    assert report.overall_status == "BLOCKED"


def test_manifest_hash_mismatch_fails_hash_check(tmp_path):
    manifest = write_valid_fixture(tmp_path)
    rows = list(csv.DictReader(manifest.open()))
    rows[0]["sha256"] = "0" * 64
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    report = validate_batch(tmp_path / "images", tmp_path / "masks", manifest, batch_id="B01")

    hash_result = next(item for item in report.results if item.check_id == "DET-HASH-01")
    assert hash_result.status == "FAIL"
    assert report.overall_status == "BLOCKED"


def test_cli_returns_json_and_exit_code(tmp_path):
    """Test CLI produces valid JSON output and correct exit codes."""
    import json
    import subprocess
    import sys

    manifest = write_valid_fixture(tmp_path)
    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "qc_validator",
            str(images_dir),
            str(masks_dir),
            str(manifest),
            "--batch-id",
            "B01",
        ],
        capture_output=True,
        text=True,
    )

    output = json.loads(result.stdout)
    assert "batch_id" in output
    assert "overall_status" in output
    assert "results" in output
    assert output["batch_id"] == "B01"
    assert isinstance(output["results"], list)
    # BLOCKED because DET-EXACT-01 is not implemented in non-production slice
    assert output["overall_status"] == "BLOCKED"
    assert result.returncode == 2


def test_cli_manifest_not_found_returns_error(tmp_path):
    """Test CLI handles missing manifest gracefully."""
    import json
    import subprocess
    import sys

    images_dir = tmp_path / "images"
    masks_dir = tmp_path / "masks"
    images_dir.mkdir(parents=True)
    masks_dir.mkdir(parents=True)
    manifest = tmp_path / "nonexistent.csv"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "qc_validator",
            str(images_dir),
            str(masks_dir),
            str(manifest),
            "--batch-id",
            "B01",
        ],
        capture_output=True,
        text=True,
    )

    output = json.loads(result.stdout)
    assert output["overall_status"] == "BLOCKED"
    check_ids = {r["check_id"] for r in output["results"]}
    assert "DET-MANIFEST-01" in check_ids
    assert result.returncode == 2


def test_pairing_failure_detected(tmp_path):
    """Test that mismatched image/mask counts are detected."""
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()

    # Create 2 images but only 1 mask
    from PIL import Image

    Image.new("RGB", (4, 3), (10, 20, 30)).save(images / "add_B01_0001.jpg", format="JPEG")
    Image.new("RGB", (4, 3), (10, 20, 30)).save(images / "add_B01_0002.jpg", format="JPEG")
    Image.new("L", (1280, 720), 1).save(masks / "add_B01_0001_train_id.png", format="PNG")

    manifest = tmp_path / "data_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "batch_id", "sha256"])
        writer.writeheader()
        for img in images.glob("*.jpg"):
            writer.writerow({
                "file": img.name,
                "batch_id": "B01",
                "sha256": hashlib.sha256(img.read_bytes()).hexdigest(),
            })

    report = validate_batch(images, masks, manifest, batch_id="B01")

    assert report.overall_status == "BLOCKED"
    pairing_result = next(item for item in report.results if item.check_id == "DET-PAIR-01")
    assert pairing_result.status == "FAIL"
