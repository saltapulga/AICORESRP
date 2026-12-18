"""
compute_metrics.py
------------------
Computes segmentation metrics between predicted masks and ground-truth masks:
    - Dice (volumetric)
    - IoU  (Jaccard)
    - Hausdorff Distance (HD)
    - Hausdorff Distance 95th percentile (HD95)
    - Average Surface Distance (ASD)
    - Centerline Distance (CLD)
    - Centerline Dice (clDice) — topology-aware metric for tubular structures from Shit et. al (2021)

Predictions are read from  results/predictions/
Ground truth is read from  nnUNet_raw/Dataset001_OARsProstateMRI/labelsTs/

Results are written to     results/metrics/metrics.csv
                           results/metrics/metrics_summary.json

Usage
-----
python /home/medtech/AICORESRP/code/evaluation/compute_metrics_aligned_images.py --pred_dir test_set_predictions/EXPERIMENT/ITERATION/predictions --out_dir results_method_comparison/EXPERIMENT/ITERATION/metrics/test_aligned_images --dry_run

    
FOR WS ITERATION 1:
    python /home/medtech/AICORESRP/code/evaluation/compute_metrics_aligned_images.py --pred_dir /home/medtech/AICORESRP/code/test_set_predictions/weak_supervision/ws_iteration01/fold_all --out_dir /home/medtech/AICORESRP/results_method_comparison/weak_supervision/iteration_01/metrics/test_aligned_images
    
    """

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt, label as nd_label
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Label map — must match dataset.json
# ---------------------------------------------------------------------------

LABELS: dict[str, int] = {
    "prostate": 2,
    "intraprostaticurethra": 3,
    "bulbousurethra": 8,
    "membranousurethra": 9
}

TUBULAR_LABELS: set[str] = {"membranousurethra"}

EPSILON = 1e-6   # avoid division by zero on empty structures


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def align_prediction_to_gt(
    pred_img: sitk.Image,
    gt_img: sitk.Image,
) -> sitk.Image:
    """
    Resample prediction onto the exact GT grid using nearest-neighbour
    interpolation. No registration is performed; SimpleITK uses the
    physical-space metadata of the two images.
    """
    resampler = sitk.ResampleImageFilter()

    # GT defines the exact target grid
    resampler.SetReferenceImage(gt_img)

    # Segmentation labels are discrete -> nearest neighbour
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)

    # Outside prediction FOV -> background
    resampler.SetDefaultPixelValue(0)

    # No additional registration transform
    resampler.SetTransform(sitk.Transform())

    return resampler.Execute(pred_img)


def find_project_root() -> Path:
    """code/evaluation/ → project root."""
    return Path(__file__).resolve().parents[2]


def load_nifti_as_array(path: Path) -> tuple[np.ndarray, tuple, sitk.Image]:
    """Load a NIfTI file; return (int array, voxel spacing in mm, SimpleITK image)."""
    img     = sitk.ReadImage(str(path))
    arr     = sitk.GetArrayFromImage(img).astype(np.int32)  # (Z, Y, X)
    spacing = img.GetSpacing()                               # (X, Y, X) in mm
    spacing_zyx = (spacing[2], spacing[1], spacing[0])      # reorder to match array axes
    return arr, spacing_zyx, img


def get_binary(arr: np.ndarray, label: int) -> np.ndarray:
    """Return a boolean mask for a single label."""
    return arr == label


# ---------------------------------------------------------------------------
# Surface extraction
# ---------------------------------------------------------------------------

def get_surface_points(binary: np.ndarray, spacing: tuple) -> np.ndarray:
    """
    Extract surface voxel coordinates (in mm) from a binary mask.
    Surface = voxels that are True and have at least one False 26-neighbour.
    Returns array of shape (N, 3) in mm, or empty array if mask is empty.
    """
    if not binary.any():
        return np.empty((0, 3))
 
    from scipy.ndimage import binary_erosion
    eroded  = binary_erosion(binary, iterations=1)
    surface = binary ^ eroded                            # XOR → boundary voxels
 
    coords  = np.argwhere(surface).astype(float)        # (N, 3) in voxel indices
    # scale each axis by its spacing to get mm coords
    coords *= np.array(spacing)
    return coords


def get_skeleton(binary: np.ndarray, spacing: tuple) -> np.ndarray:
    """
    Compute a binary skeleton (1-voxel-wide centerline) of a binary mask.
    Uses skimage.morphology.skeletonize_3d when available (true morphological
    skeleton); falls back to local maxima of the distance transform otherwise.
    """
    if not binary.any():
        return np.zeros_like(binary, dtype=bool)
 
    try:
        from skimage.morphology import skeletonize_3d
        skeleton = skeletonize_3d(binary).astype(bool)
    except ImportError:
        # Fallback: keep only voxels where distance-transform is a local maximum
        dt        = distance_transform_edt(binary, sampling=spacing)
        from scipy.ndimage import maximum_filter
        local_max = (dt == maximum_filter(dt, size=3)) & binary
        skeleton  = local_max
 
    return skeleton


def get_centerline_points(binary: np.ndarray, spacing: tuple) -> np.ndarray:
    """
    Approximate centerline via distance-transform skeleton.
    Returns local maxima of the distance transform (medial axis approximation).
    For a proper morphological skeleton use skimage.morphology.skeletonize_3d
    if available; this fallback works without skimage.
    """
    skeleton = get_skeleton(binary, spacing)
    if not skeleton.any():
        return np.empty((0, 3))
 
    coords = np.argwhere(skeleton).astype(float)
    coords *= np.array(spacing)
    return coords


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Volumetric Dice coefficient."""
    intersection = (pred & gt).sum()
    denom        = pred.sum() + gt.sum()
    if denom == 0:
        return float("nan")   # structure absent in both → undefined
    return float(2 * intersection / denom)


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over Union (Jaccard index)."""
    intersection = (pred & gt).sum()
    union        = (pred | gt).sum()
    if union == 0:
        return float("nan")
    return float(intersection / union)


def hausdorff_distances(
    pred: np.ndarray,
    gt:   np.ndarray,
    spacing: tuple,
    ) -> tuple[float, float]:
    """
    Returns (HD, HD95) in mm.
    HD   = max of directed Hausdorff distances (symmetric).
    HD95 = 95th percentile of all surface-to-surface distances.
    """
    pred_pts = get_surface_points(pred, spacing)
    gt_pts   = get_surface_points(gt,   spacing)
 
    if pred_pts.shape[0] == 0 or gt_pts.shape[0] == 0:
        return float("nan"), float("nan")
 
    from scipy.spatial import KDTree
    tree_gt   = KDTree(gt_pts)
    tree_pred = KDTree(pred_pts)
 
    d_pred_to_gt, _ = tree_gt.query(pred_pts)    # for each pred point → nearest GT
    d_gt_to_pred, _ = tree_pred.query(gt_pts)    # for each GT point  → nearest pred
 
    all_distances = np.concatenate([d_pred_to_gt, d_gt_to_pred])
 
    hd   = float(all_distances.max())
    hd95 = float(np.percentile(all_distances, 95))
    return hd, hd95


def average_surface_distance(
    pred: np.ndarray,
    gt:   np.ndarray,
    spacing: tuple,
    ) -> float:
    """
    Average Surface Distance (ASD) in mm.
    Mean of all directed surface-to-surface distances (symmetric).
    """
    pred_pts = get_surface_points(pred, spacing)
    gt_pts   = get_surface_points(gt,   spacing)

    if pred_pts.shape[0] == 0 or gt_pts.shape[0] == 0:
        return float("nan")

    from scipy.spatial import KDTree
    tree_gt   = KDTree(gt_pts)
    tree_pred = KDTree(pred_pts)

    d_pred_to_gt, _ = tree_gt.query(pred_pts)
    d_gt_to_pred, _ = tree_pred.query(gt_pts)

    return float(np.mean(np.concatenate([d_pred_to_gt, d_gt_to_pred])))


def centerline_distance(
    pred: np.ndarray,
    gt:   np.ndarray,
    spacing: tuple,
    ) -> float:
    """
    Centerline Distance (CLD) in mm.
    Mean distance from each GT centerline point to the nearest pred surface point,
    and vice versa — captures how well the predicted shape tracks the GT medial axis.
    """
    pred_cl = get_centerline_points(pred, spacing)
    gt_cl   = get_centerline_points(gt,   spacing)

    if pred_cl.shape[0] == 0 or gt_cl.shape[0] == 0:
        return float("nan")

    from scipy.spatial import KDTree
    tree_pred = KDTree(pred_cl)
    tree_gt   = KDTree(gt_cl)

    d_gt_to_pred, _   = tree_pred.query(gt_cl)
    d_pred_to_gt, _   = tree_gt.query(pred_cl)

    return float(np.mean(np.concatenate([d_gt_to_pred, d_pred_to_gt])))


def cl_dice(
    pred: np.ndarray,
    gt:   np.ndarray,
    spacing: tuple,
    ) -> float:
    """
    Centerline Dice (clDice) — topology-preserving overlap score for tubular
    structures (Shit et al., 2021, "clDice — A Novel Topology-Preserving Loss
    Function for Tubular Structure Segmentation").
 
    Tprec = |skeleton(pred) ∩ gt|   / |skeleton(pred)|   (precision of pred's centerline)
    Tsens = |skeleton(gt)   ∩ pred| / |skeleton(gt)|     (sensitivity of gt's centerline)
    clDice = 2 * Tprec * Tsens / (Tprec + Tsens)
 
    Unlike volumetric Dice, clDice rewards connectivity/continuity of thin,
    elongated structures rather than raw voxel overlap — well suited to the
    urethra labels in this dataset.
    """
    pred_skel = get_skeleton(pred, spacing)
    gt_skel   = get_skeleton(gt,   spacing)
 
    pred_skel_size = pred_skel.sum()
    gt_skel_size   = gt_skel.sum()
 
    if pred_skel_size == 0 or gt_skel_size == 0:
        return float("nan")
 
    t_prec = (pred_skel & gt).sum() / pred_skel_size
    t_sens = (gt_skel & pred).sum() / gt_skel_size
 
    denom = t_prec + t_sens
    if denom == 0:
        return float("nan")
 
    return float(2 * t_prec * t_sens / denom)


# ---------------------------------------------------------------------------
# Per-case evaluation
# ---------------------------------------------------------------------------

def evaluate_case(
    pred_path: Path,
    gt_path:   Path,
) -> dict[str, dict[str, float]]:
    """
    Compute all metrics for one case, across all labels.

    The prediction is first resampled onto the exact GT grid using
    nearest-neighbour interpolation. No registration transform is used.

    Returns {label_name: {metric: value}}
    """
    #pred_arr, spacing, _ = load_nifti_as_array(pred_path)
    pred_arr, _, pred_img = load_nifti_as_array(pred_path)
    #gt_arr,   _, _       = load_nifti_as_array(gt_path)
    gt_arr, gt_spacing, gt_img = load_nifti_as_array(gt_path)

    pred_aligned_img = align_prediction_to_gt(pred_img, gt_img)

    # Convert aligned prediction back to numpy array
    pred_arr = sitk.GetArrayFromImage(pred_aligned_img).astype(np.int32)

    # GT spacing is now the correct spacing for all metrics
    spacing = gt_spacing

    # Safety check
    if pred_arr.shape != gt_arr.shape:
        warnings.warn(
            f"Shape mismatch after alignment for {pred_path.name}: "
            f"pred {pred_arr.shape} vs gt {gt_arr.shape}. Skipping."
        )
        return {}

    results: dict[str, dict[str, float]] = {}

    for label_name, label_idx in LABELS.items():
        pred_bin = get_binary(pred_arr, label_idx)
        gt_bin   = get_binary(gt_arr,   label_idx)

        hd, hd95 = hausdorff_distances(pred_bin, gt_bin, spacing)

        results[label_name] = {
            "Dice":   dice(pred_bin, gt_bin),
            "clDice": cl_dice(pred_bin, gt_bin, spacing),
            "IoU":    iou(pred_bin, gt_bin),
            "HD_mm":  hd,
            "HD95_mm": hd95,
            "ASD_mm": average_surface_distance(pred_bin, gt_bin, spacing),
            "CLD_mm": centerline_distance(pred_bin, gt_bin, spacing),
        }

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute segmentation metrics for nnU-Net predictions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
    "--pred_dir",
    type=Path,
    required=True,
    help="Directory containing prediction .nii.gz files",
    )

    parser.add_argument(
    "--out_dir",
    type=Path,
    default=None,
    help="Directory where metrics will be saved (default: pred_dir.parent/metrics)",
    )

    parser.add_argument(
    "--dry_run",
    action="store_true",
    help="List matched case pairs without computing metrics",
    )   

    args = parser.parse_args()

    project_root = find_project_root()
    pred_dir     = args.pred_dir.resolve()
    gt_dir       = (
        project_root 
        / "nnUNet_raw" 
        / "Dataset001_OARsProstateMRI" 
        / "labelsTs"
    )

    if args.out_dir is None:
        out_dir = pred_dir.parent / "metrics"
    else:
        out_dir = args.out_dir.resolve()

    out_dir.mkdir(parents=True, exist_ok=True)

    # -- Validate directories ---------------------------------------------
    for d, name in [(pred_dir, "predictions"), (gt_dir, "labelsTs")]:
        if not d.exists():
            sys.exit(f"[ERROR] {name} directory not found:\n        {d}")

    # -- Match prediction ↔ ground-truth files ----------------------------
    # Predictions: AICORESRP001.nii.gz  (nnUNet strips the _0000 modality suffix)
    # GT labels  : AICORESRP001.nii.gz
    pred_files = sorted(pred_dir.glob("*.nii.gz"))
    if not pred_files:
        sys.exit(f"[ERROR] No .nii.gz files found in {pred_dir}\n"
                  "        Has run_inference.py been executed?")

    pairs: list[tuple[Path, Path]] = []
    missing_gt: list[str] = []

    for pf in pred_files:
        gt_path = gt_dir / pf.name
        if gt_path.exists():
            pairs.append((pf, gt_path))
        else:
            missing_gt.append(pf.name)

    if missing_gt:
        print(f"[WARN] {len(missing_gt)} prediction(s) have no matching GT label — skipped:")
        for m in missing_gt:
            print(f"       {m}")

    if not pairs:
        sys.exit("[ERROR] No matched prediction/GT pairs found.")

    print(f"\nFound {len(pairs)} matched case(s).")

    if args.dry_run:
        print("\n[DRY RUN] Would evaluate:")
        for pf, gt in pairs:
            print(f"  pred: {pf.name}   gt: {gt.name}")
        return

    # -- Compute metrics --------------------------------------------------
    rows: list[dict] = []

    for pred_path, gt_path in tqdm(pairs, desc="Evaluating cases"):
        case_id = pred_path.stem.replace(".nii", "")   # handle .nii.gz double ext
        per_label = evaluate_case(pred_path, gt_path)

        for label_name, metrics in per_label.items():
            rows.append({
                "case":  case_id,
                "label": label_name,
                **metrics,
            })

    if not rows:
        sys.exit("[ERROR] No metrics were computed. Check your label map and file contents.")

    # -- Save per-case CSV ------------------------------------------------
    df = pd.DataFrame(rows)
    csv_path = out_dir / "metrics.csv"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    print(f"\n[SAVED] Per-case metrics → {csv_path}")

    # -- Save summary JSON ------------------------------------------------
    metric_cols = ["Dice", "clDice", "IoU", "HD_mm", "HD95_mm", "ASD_mm", "CLD_mm"]
    summary: dict = {}

    for label_name in LABELS:
        subset = df[df["label"] == label_name][metric_cols]
        summary[label_name] = {
            col: {
                "mean":   float(subset[col].mean()),
                "std":    float(subset[col].std()),
                "median": float(subset[col].median()),
                "min":    float(subset[col].min()),
                "max":    float(subset[col].max()),
            }
            for col in metric_cols
        }

    json_path = out_dir / "metrics_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"[SAVED] Summary statistics  → {json_path}")

    # -- Print summary table to console -----------------------------------
    print("\n========== Summary (mean ± std) ==========")
    for label_name, stats in summary.items():
        print(f"\n  {label_name.upper()}")
        for metric, s in stats.items():
            print(f"    {metric:<10}  {s['mean']:7.4f} ± {s['std']:.4f}")

    print("\nDone.\n")


if __name__ == "__main__":
    main()