
import os
import argparse
import numpy as np
import SimpleITK as sitk

# --------------------------------------------------------------------------- #
# Config (defaults - can be overridden via command-line arguments, see main()) 
# --------------------------------------------------------------------------- #
BASE_DIR = "/home/fmul-prr-advaned012/AICORESRP/results_method_comparison/active_learning/iteration_01"
SKIP_PATIENT_IDS = ("AICORESRP009",)
PROTECTED_LABELS = (3, 8, 9)

def get_paths(base_dir):
    """Derive all working directories from a single base directory."""
    monai_predictions_dir = os.path.join(base_dir, "monai_prostate_segmentations")
    corrected_predictions_dir = os.path.join(base_dir, "corrected")
    labels_removed_dir = os.path.join(corrected_predictions_dir, "labels_removed")
    updated_predictions_dir = os.path.join(base_dir, "updated_corrected_predictions")
    return {
        "monai_predictions_dir": monai_predictions_dir,
        "corrected_predictions_dir": corrected_predictions_dir,
        "labels_removed_dir": labels_removed_dir,
        "updated_predictions_dir": updated_predictions_dir,
    }

# --------------------------------------------------------------------------- #
# Step 1: merge MONAI label 1 into label 2
# --------------------------------------------------------------------------- #

def merge_segment1_into_segment2(input_path, output_path):
    """
    Reads a segmentation volume, relabels all voxels with value 1 -> 2,
    keeps voxels with value 2 as 2, and writes the result out with the
    same origin/spacing/direction/metadata as the input.
    """
    image = sitk.ReadImage(input_path)

    array = sitk.GetArrayFromImage(image)  # sitk -> numpy axis order is (z, y, x)
    array = np.round(array).astype(np.uint8)  # prediction is float; round + cast
    array[array == 1] = 2

    new_image = sitk.GetImageFromArray(array)
    new_image.SetOrigin(image.GetOrigin())
    new_image.SetSpacing(image.GetSpacing())
    new_image.SetDirection(image.GetDirection())
    for key in image.GetMetaDataKeys():
        new_image.SetMetaData(key, image.GetMetaData(key))

    sitk.WriteImage(new_image, output_path)
    print(f"Saved merged segmentation to: {output_path}")
    return new_image


def run_merge_monai_labels(monai_dir, skip_ids=SKIP_PATIENT_IDS):
    for f in os.listdir(monai_dir):
        if f.endswith(".nii.gz") and not f.startswith(skip_ids):
            merge_segment1_into_segment2(
                input_path=os.path.join(monai_dir, f),
                output_path=os.path.join(monai_dir, f.replace(".nii.gz", "_merged.nii.gz")),
            )


# --------------------------------------------------------------------------- #
# Step 2: clean MONAI filenames so they match the prediction filenames
# --------------------------------------------------------------------------- #

def clean_monai_filenames(monai_dir):
    """Strip '_0000_trans' out of merged MONAI filenames so they line up
    with the corresponding prediction filenames."""
    for f in os.listdir(monai_dir):
        if f.endswith("_merged.nii.gz"):
            new_name = f.replace("_0000_trans", "")
            if new_name != f:
                os.rename(os.path.join(monai_dir, f), os.path.join(monai_dir, new_name))
        if f.endswith("_trans.nii.gz"):
            os.remove(os.path.join(monai_dir, f))



# --------------------------------------------------------------------------- #
# Step 3: convert corrected predictions from .nrrd to .nii.gz
# --------------------------------------------------------------------------- #

def convert_corrected_predictions_to_nifti(corrected_dir):
    """
    Corrected prediction files start out as .nrrd. Convert them to .nii.gz
    so their filenames/format match the MONAI predictions.
    """
    for f in os.listdir(corrected_dir):
        if f.endswith(".seg.nrrd"):
            nrrd_image = sitk.ReadImage(os.path.join(corrected_dir, f))

            new_filename = f.replace("_corrected.seg.nrrd", ".nii.gz")
            sitk.WriteImage(nrrd_image, os.path.join(corrected_dir, new_filename))
            print(f"Converted {f} to {new_filename}")
            os.remove(os.path.join(corrected_dir, f))  # delete the original .seg.nrrd file


# --------------------------------------------------------------------------- #
# Step 4: strip corrected predictions down to protected labels only
# --------------------------------------------------------------------------- #

def strip_to_protected_labels(corrected_dir, labels_removed_dir,
                                protected_labels=PROTECTED_LABELS):
    os.makedirs(labels_removed_dir, exist_ok=True)

    for f in os.listdir(corrected_dir):
        if not f.endswith(".nii.gz"):
            continue

        nii_image = sitk.ReadImage(os.path.join(corrected_dir, f))
        array = sitk.GetArrayFromImage(nii_image)

        array[~np.isin(array, protected_labels)] = 0

        new_nii_image = sitk.GetImageFromArray(array)
        new_nii_image.SetOrigin(nii_image.GetOrigin())
        new_nii_image.SetSpacing(nii_image.GetSpacing())
        new_nii_image.SetDirection(nii_image.GetDirection())

        new_filename = os.path.join(labels_removed_dir, f)
        sitk.WriteImage(new_nii_image, new_filename)
        print(f"Processed {f} and saved to {new_filename}")


# --------------------------------------------------------------------------- #
# Step 5: burn MONAI's label 2 into the stripped predictions
# --------------------------------------------------------------------------- #

def apply_monai_segment2_to_prediction(monai_path, prediction_path, output_path,
                                        protected_labels=PROTECTED_LABELS):
    """
    Takes label 2 from the MONAI prediction volume and burns it into the
    prediction volume as label 2, UNLESS the prediction voxel is already
    a protected label (3, 8, or 9), which is left untouched.
    Preserves origin/spacing/direction/metadata from the prediction file.
    """
    monai_image = sitk.ReadImage(monai_path)
    pred_image = sitk.ReadImage(prediction_path)

    monai_array = sitk.GetArrayFromImage(monai_image)
    pred_array = sitk.GetArrayFromImage(pred_image)

    if monai_array.shape != pred_array.shape:
        raise ValueError(
            f"Shape mismatch: MONAI {monai_array.shape} vs prediction {pred_array.shape} "
            f"for {os.path.basename(prediction_path)}"
        )

    protected_mask = np.isin(pred_array, protected_labels)
    write_mask = (monai_array == 2) & (~protected_mask)

    new_pred_array = pred_array.copy()
    new_pred_array[write_mask] = 2

    new_image = sitk.GetImageFromArray(new_pred_array.astype(pred_array.dtype))
    new_image.SetOrigin(pred_image.GetOrigin())
    new_image.SetSpacing(pred_image.GetSpacing())
    new_image.SetDirection(pred_image.GetDirection())
    for key in pred_image.GetMetaDataKeys():
        new_image.SetMetaData(key, pred_image.GetMetaData(key))

    sitk.WriteImage(new_image, output_path)
    print(f"Saved updated prediction to: {output_path}")
    return new_image


def run_apply_monai_segment2(corrected_predictions_dir, monai_dir, output_dir,
                              skip_ids=SKIP_PATIENT_IDS):
    os.makedirs(output_dir, exist_ok=True)

    for f in os.listdir(corrected_predictions_dir):
        if not f.endswith(".nii.gz") or f.startswith(skip_ids):
            continue

        corrected_prediction_path = os.path.join(corrected_predictions_dir, f)

        # Match the corresponding MONAI merged file by base name
        base_name = f.replace("_corrected.nii.gz", "")
        monai_filename = base_name + "_merged.nii.gz"
        monai_path = os.path.join(monai_dir, monai_filename)

        if not os.path.exists(monai_path):
            print(f"Skipping {f}: no matching MONAI file found ({monai_filename})")
            continue

        output_path = os.path.join(output_dir, base_name)

        apply_monai_segment2_to_prediction(
            monai_path=monai_path,
            prediction_path=corrected_prediction_path,
            output_path=output_path,
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge MONAI prostate segmentations into corrected predictions."
    )
    parser.add_argument(
        "--base-dir",
        default=BASE_DIR,
        help="Base directory containing 'monai_prostate_segmentations' and "
             "'corrected' subfolders. (default: %(default)s)",
    )
    parser.add_argument(
        "--skip-ids",
        default=",".join(SKIP_PATIENT_IDS),
        help="Comma-separated list of patient ID prefixes to skip, "
             "e.g. AICORESRP009,AICORESRP012 (default: %(default)s)",
    )
    return parser.parse_args()



def main():
    args = parse_args()

    base_dir = args.base_dir
    skip_ids = tuple(s.strip() for s in args.skip_ids.split(",") if s.strip())

    paths = get_paths(base_dir)
    monai_dir = paths["monai_predictions_dir"]
    corrected_dir = paths["corrected_predictions_dir"]
    labels_removed_dir = paths["labels_removed_dir"]
    updated_dir = paths["updated_predictions_dir"]

    print(f"Base directory: {base_dir}")
    print(f"Skipping patient IDs: {skip_ids}\n")

    print("Step 1/5: merging MONAI label 1 into label 2...")
    run_merge_monai_labels(monai_dir, skip_ids=skip_ids)
    print("\nStep 2/5: cleaning MONAI filenames...")
    clean_monai_filenames(monai_dir)
    print("\nStep 3/5: converting corrected predictions from .nrrd to .nii.gz...")
    convert_corrected_predictions_to_nifti(corrected_dir)
    print("\nStep 4/5: stripping corrected predictions to protected labels only...")
    strip_to_protected_labels(corrected_dir, labels_removed_dir)
    print("\nStep 5/5: applying MONAI segment 2 onto stripped predictions...")
    run_apply_monai_segment2(labels_removed_dir, monai_dir, updated_dir, skip_ids=skip_ids)
    print("\nDone.")


if __name__ == "__main__":
    main()