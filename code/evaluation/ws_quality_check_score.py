"""
Segmentation Quality Pre-Filter for Weak Supervision 
==========================================================
Adapted for a FLAT folder where each patient has three files sharing
a stem, e.g.:

    data_dir/
        AICORESRP001.nii.gz   <- multi-label prediction (int labels 1-10)
        AICORESRP001.npz      <- softmax probabilities, saved via
                                  nnUNet_predict --save_probabilities
        AICORESRP001.pkl      <- properties dict (not used by this script;
                                  nnU-Net already resamples the npz back
                                  to the original image geometry before
                                  saving it)
        AICORESRP002.nii.gz
        AICORESRP002.npz
        AICORESRP002.pkl
        ...

Computes 2 quality metrics (previously 4: mean confidence, mean entropy,
connected-components score, slice continuity - now without the first two),
but SEPARATELY for each label (default: 3, 8, 9), since lumping multiple organs
into one binary mask makes the connected-components / continuity metrics
meaningless (different organs are naturally separate blobs).

In addition, the per-patient aggregation step is **optionally weighted
by label importance**, allowing certain organs (e.g. label 9) to
contribute more strongly to the final patient-level score. This makes
the final ranking sensitive to clinically important structures instead
of treating all labels equally.

Usage:
    python /home/fmul-prr-advaned012/AICORESRP/code/evaluation/ws_quality_check_score.py --data_dir /home/fmul-prr-advaned012/AICORESRP/results_method_comparison/weak_supervision_all_labels/iteration_02/predictions --output_dir /home/fmul-prr-advaned012/AICORESRP/results_method_comparison/weak_supervision_all_labels/iteration_02/quality_scores_results --labels 3 8 9

Requirements:
    pip install nibabel numpy scipy pandas tqdm
"""

import argparse
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm


# ══════════════════════════════════════════════
# Per-voxel metric functions
# ══════════════════════════════════════════════

def compute_connected_components_score(pred_mask: np.ndarray):
    """1.0 for a single connected blob, decreasing as fragments increase."""
    structure = ndimage.generate_binary_structure(3, 2)  # 26-connectivity
    labelled, n_components = ndimage.label(pred_mask > 0, structure=structure)
    component_sizes = ndimage.sum(pred_mask > 0, labelled, range(1, n_components + 1)).astype(int).tolist()
    if n_components == 0:
        return 0.0, 0, component_sizes
    if n_components == 1:
        return 1.0, 1, component_sizes
    score = max(0.0, 1.0 - (n_components - 1) / 4.0)
    return float(score), int(n_components), component_sizes


def compute_slice_continuity(pred_mask: np.ndarray, axis: int = 2):
    """1.0 for smooth area changes slice-to-slice, dropping toward 0 for sudden jumps."""
    areas = np.sum(pred_mask > 0, axis=tuple(i for i in range(3) if i != axis))
    active_slices = areas[areas > 0]
    if len(active_slices) < 2:
        return 0.0, float("nan")
    diffs = np.abs(np.diff(areas.astype(float)))
    denominators = np.maximum(areas[:-1], areas[1:]).astype(float)
    denominators = np.where(denominators == 0, 1, denominators)
    relative_jumps = diffs / denominators
    mean_jump = float(np.mean(relative_jumps))
    max_jump = float(np.max(relative_jumps))
    score = float(np.clip(1.0 - mean_jump, 0.0, 1.0))
    return score, max_jump


WEIGHTS = {
    "connected_components": 0.50,
    "slice_continuity": 0.50,
}


def composite_score(row: dict):

    weights = WEIGHTS
    values = {
        "connected_components": row["connected_components_score"],
        "slice_continuity": row["slice_continuity_score"],
    }
    total_weight = sum(weights.values())
    score = sum(weights[k] * values[k] for k in weights) / total_weight
    return round(float(score), 4)


# ══════════════════════════════════════════════
# File discovery (flat folder, shared stem)
# ══════════════════════════════════════════════
def find_patients(data_dir: Path) -> dict:
    """Groups AICORESRPXYZ.nii.gz files into one record per patient."""
    patients = {}
    for f in sorted(data_dir.iterdir()):
        if f.is_file() and f.name.endswith(".nii.gz"):
            patient_id = f.name[: -len(".nii.gz")]
            patients[patient_id] = {
                "mask": f,
            }
    return patients

# ══════════════════════════════════════════════
# Per-patient, per-label processing
# ══════════════════════════════════════════════
def process_patient(patient_id, files, labels, voxel_spacing_override):
    rows = []

    mask_nii = nib.load(str(files["mask"]))
    mask = np.rint(mask_nii.get_fdata()).astype(np.int16)

    if voxel_spacing_override is not None:
        voxel_spacing = voxel_spacing_override
    else:
        zooms = mask_nii.header.get_zooms()
        voxel_spacing = tuple(float(z) for z in zooms[:3])

    for label in labels:
        row = {
            "patient": patient_id,
            "label": label,
            "voxel_spacing_mm": str(voxel_spacing),
        }

        binary_mask = (mask == label).astype(np.uint8)
        n_voxels = int(binary_mask.sum())
        row["n_voxels"] = n_voxels
        row["label_present"] = n_voxels > 0

        cc_score, n_components, component_sizes = compute_connected_components_score(binary_mask)
        row["connected_components_score"] = cc_score
        row["n_components"] = n_components
        row["components_size"] = component_sizes

        cont_score, max_jump = compute_slice_continuity(binary_mask, axis=2)
        row["slice_continuity_score"] = cont_score
        row["max_slice_jump"] = round(max_jump, 4) if not np.isnan(max_jump) else float("nan")

        row["composite_score"] = composite_score(row)
        rows.append(row)

    return rows


def run_pipeline(args):
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    voxel_spacing = tuple(args.voxel_spacing) if args.voxel_spacing else None

    patients = find_patients(data_dir)
    print(f"Found {len(patients)} patients in {data_dir}")

    all_rows = []
    for patient_id, files in tqdm(patients.items(), desc="Processing patients"):
        try:
            rows = process_patient(patient_id, files, args.labels, voxel_spacing)
            all_rows.extend(rows)
        except Exception as e:
            warnings.warn(f"[SKIP] {patient_id}: {e}")

    if not all_rows:
        print("No patients were successfully processed. Check the warnings above.")
        return

    df = pd.DataFrame(all_rows)

    detail_cols = [
        "patient", "label", "label_present", "composite_score",
        "connected_components_score", "n_components", "components_size",
        "slice_continuity_score", "max_slice_jump",
        "n_voxels", "voxel_spacing_mm",
    ]
    df = df[[c for c in detail_cols if c in df.columns]]
    df = df.sort_values(["patient", "label"])

    detail_path = output_dir / "quality_scores_per_label.csv"
    df.to_csv(detail_path, index=False)
    print(f"\nPer-label results saved to: {detail_path}")

    # ── Per-patient summary across the requested labels ──
    summary = df.pivot_table(index="patient", columns="label", values="composite_score")
    summary.columns = [f"label_{c}_composite" for c in summary.columns]

    label_weights = {3: 1.0, 8: 2.0, 9: 3.0}

    cols = [c for c in summary.columns if c.startswith("label_")]

    weights = np.array([
        label_weights[int(c.split("_")[1])]
        for c in cols
    ])

    summary["mean_composite"] = (
        summary[cols].fillna(0).values @ weights
    ) / weights.sum()

    summary["min_composite"] = summary[cols].min(axis=1)
    
    summary["n_labels_present"] = (
        df.groupby("patient")["label_present"].sum().reindex(summary.index)
    )
    summary = summary.sort_values("min_composite")  # worst first
    summary_path = output_dir / "quality_scores_summary.csv"
    summary.to_csv(summary_path)
    print(f"Per-patient summary saved to: {summary_path}")

    threshold = args.threshold
    flagged = df[df["composite_score"] < threshold]
    print(f"\n{len(flagged)} / {len(df)} (patient, label) rows scored below {threshold}:")
    if len(flagged):
        print(flagged[["patient", "label", "composite_score", "label_present"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Automated segmentation quality pre-filter for weak supervision (flat folder, multi-label)."
    )
    parser.add_argument("--data_dir", required=True, help="Folder containing AICORESRPXYZ.nii.gz/.npz/.pkl files.")
    parser.add_argument("--output_dir", default="/home/fmul-prr-advaned012/AICORESRP/results_method_comparison/weak_supervision/iteration_01/quality_scores_results", help="Where to save the CSVs.")
    parser.add_argument("--labels", nargs="+", type=int, default=[3, 8, 9], help="Label values to score separately.")
    parser.add_argument("--voxel_spacing", nargs=3, type=float, default=None, metavar=("X_MM", "Y_MM", "Z_MM"))
    parser.add_argument("--threshold", type=float, default=0.65)

    args = parser.parse_args()
    run_pipeline(args)