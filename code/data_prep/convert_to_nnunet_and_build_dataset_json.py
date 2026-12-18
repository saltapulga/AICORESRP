
import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MODALITY_INDEX = "0000"          # single-modality → always _0000
NIFTI_SUFFIX   = ".nii.gz"
CASE_RE        = re.compile(r"^(AICORESRP\d+)\.nii\.gz$", re.IGNORECASE)


def find_raw_dir(explicit_path: str | None) -> Path:
    """Resolve the dataset root from CLI arg or environment variable."""
    if explicit_path:
        return Path(explicit_path)

    env = os.environ.get("nnUNet_raw")
    if not env:
        sys.exit(
            "[ERROR] --raw_dir not provided and nnUNet_raw env-var is not set.\n"
            "Either pass --raw_dir or source config/env_vars.sh first."
        )
    return Path(env) / "Dataset001_OARsProstateMRI"


def rename_files(src_dir: Path, dry_run: bool) -> list[str]:
    """
    Rename every AICORESRPXXX.nii.gz → AICORESRPXXX_0000.nii.gz in-place.
    Returns sorted list of case identifiers (without modality suffix).
    """
    if not src_dir.exists():
        print(f"  [SKIP] Directory not found: {src_dir}")
        return []

    case_ids: list[str] = []
    files = sorted(src_dir.glob("*.nii.gz"))

    if not files:
        print(f"  [WARN] No .nii.gz files found in {src_dir}")
        return []

    for f in files:
        m = CASE_RE.match(f.name)
        if not m:
            print(f"  [SKIP] Unexpected filename, not renamed: {f.name}")
            continue

        case_id  = m.group(1)                          # e.g. AICORESRP001
        new_name = f"{case_id}_{MODALITY_INDEX}{NIFTI_SUFFIX}"
        dst      = f.parent / new_name

        if dst.exists():
            print(f"  [EXISTS] {new_name}  — already renamed, skipping.")
        else:
            action = "DRY-RUN rename" if dry_run else "Rename"
            print(f"  [{action}] {f.name}  →  {new_name}")
            if not dry_run:
                f.rename(dst)

        case_ids.append(case_id)

    return sorted(case_ids)


def rename_labels(label_dir: Path, dry_run: bool) -> None:
    """
    Labels keep their original name (no modality suffix needed by nnU-Net),
    but this validates they exist and match the expected pattern.
    """
    if not label_dir.exists():
        print(f"  [SKIP] Label directory not found: {label_dir}")
        return

    for f in sorted(label_dir.glob("*.nii.gz")):
        if CASE_RE.match(f.name):
            print(f"  [OK]   Label found: {f.name}  (no rename needed)")
        else:
            print(f"  [WARN] Unexpected label filename: {f.name}")


def build_dataset_json(
    dataset_root: Path,
    tr_case_ids:  list[str],
    ts_case_ids:  list[str],
    modality_name: str,
    dry_run: bool,
) -> None:
    """Write nnU-Net v2 dataset.json."""

    # nnU-Net v2 format -------------------------------------------------------
    dataset = {
        "channel_names": {
            "0": modality_name,
        },

        "labels": {
            "background":                  0,
            "prostate":                    1,
            "intraprostaticurethra":       2,
            "bulbousurethra":              3,
            "membranousurethra":           4,
            "internecktrigone":            5 # This region is where bulbous urethra and membranous urethra overlap
        },

        "numTraining": len(tr_case_ids),
        "file_ending": NIFTI_SUFFIX,
        "name": "Dataset001_OARsProstateMRI",
        "description": (
            "Prostate MRI OAR segmentation dataset. "
            "Fine-tuning from pretrained urinary OARs segmentation model."
        ),
 
        "training": [
            {
                "image":  f"./imagesTr/{cid}_{MODALITY_INDEX}{NIFTI_SUFFIX}",
                "label":  f"./labelsTr/{cid}{NIFTI_SUFFIX}",
            }
            for cid in tr_case_ids
        ],
    }

    out_path = dataset_root / "dataset.json"
    if dry_run:
        print(f"\n  [DRY-RUN] Would write dataset.json → {out_path}")
        print(json.dumps(dataset, indent=2))
    else:
        out_path.write_text(json.dumps(dataset, indent=2))
        print(f"\n  [WRITTEN] dataset.json → {out_path}")
        print(f"            {len(tr_case_ids)} training / {len(ts_case_ids)} test cases registered.")


def verify_label_coverage(
    case_ids:  list[str],
    label_dir: Path,
    split:     str,
) -> None:
    """Warn if any case is missing a corresponding label mask."""
    missing = [
        cid for cid in case_ids
        if not (label_dir / f"{cid}{NIFTI_SUFFIX}").exists()
    ]
    if missing:
        print(f"\n  [WARN] {split}: {len(missing)} case(s) have no label mask:")
        for cid in missing:
            print(f"         {cid}")
    else:
        print(f"  [OK]   All {len(case_ids)} {split} cases have a matching label mask.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rename raw prostate MRI files to nnU-Net v2 layout and write dataset.json.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--raw_dir",
        default=None,
        help="Path to nnUNet_raw/Dataset001_OARsProstateMRI. "
             "Defaults to $nnUNet_raw/Dataset001_OARsProstateMRI.",
    )
    parser.add_argument(
        "--modality",
        default="MRI",
        help="Modality name written into dataset.json channel_names.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print planned actions without modifying any files.",
    )
    args = parser.parse_args()

    dataset_root = find_raw_dir(args.raw_dir)
    print(f"\nDataset root : {dataset_root}")
    print(f"Dry-run      : {args.dry_run}\n")

    # -- Training images --
    print("=== imagesTr ===")
    tr_ids = rename_files(dataset_root / "imagesTr", args.dry_run)

    # -- Training labels --
    print("\n=== labelsTr ===")
    rename_labels(dataset_root / "labelsTr", args.dry_run)
    verify_label_coverage(tr_ids, dataset_root / "labelsTr", "training")

    # -- Test images --
    print("\n=== imagesTs ===")
    ts_ids = rename_files(dataset_root / "imagesTs", args.dry_run)

    # -- Test labels (optional; nnU-Net doesn't require them) --
    print("\n=== labelsTs ===")
    rename_labels(dataset_root / "labelsTs", args.dry_run)
    verify_label_coverage(ts_ids, dataset_root / "labelsTs", "test")

    # -- dataset.json --
    print("\n=== dataset.json ===")
    build_dataset_json(dataset_root, tr_ids, ts_ids, args.modality, args.dry_run)

    print("\nDone.\n")


if __name__ == "__main__":
    main()