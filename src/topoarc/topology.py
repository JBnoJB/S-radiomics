from __future__ import annotations

import glob
import logging
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

import topology_radiomics as rad

FORMAT = "%(asctime)-15s %(levelname)s %(funcName)s %(message)s"
logging.basicConfig(format=FORMAT, level=logging.INFO)


def stats_with_prefix(arr: np.ndarray, prefix: str) -> dict[str, float]:
    values = np.asarray(arr).flatten()
    return {
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        **{f"{prefix}_p{p}": float(np.percentile(values, p)) for p in range(10, 100, 10)},
    }


def extract_topology_features(mask_data: np.ndarray, merge_labels: list[int] | None = None) -> dict[str, float]:
    if merge_labels is None:
        merge_labels = [1, 2]

    sanitized_voxels = rad.convert_volume_into_mask(mask_data, merge_labels=merge_labels)
    features_data = rad.compute_morphology_features(sanitized_voxels)

    features = {}
    features.update(stats_with_prefix(features_data.curvature.gaussian_curvature, "gaussian_curvature"))
    features.update(stats_with_prefix(features_data.curvature.mean_curvature, "mean_curvature"))
    features.update(stats_with_prefix(features_data.curvature.computed_principal_curvature_min, "principal_curv_min"))
    features.update(stats_with_prefix(features_data.curvature.computed_principal_curvature_max, "principal_curv_max"))
    features.update(stats_with_prefix(features_data.surface_measures.curvedness, "curvedness"))
    features.update(stats_with_prefix(features_data.surface_measures.sharpness, "sharpness"))
    features.update(stats_with_prefix(features_data.surface_measures.shape_index, "shape_index"))
    features.update(stats_with_prefix(features_data.surface_measures.total_curvature, "total_curvature"))
    return features


def process_folder(
    input_folder: str | Path,
    output_csv: str | Path,
    file_pattern: str = "*.nii.gz",
    merge_labels: list[int] | None = None,
) -> None:
    input_folder = Path(input_folder)
    nifti_files = glob.glob(str(input_folder / "**" / file_pattern), recursive=True)

    if not nifti_files:
        logging.warning("No %s files were found in %s", file_pattern, input_folder)
        return

    all_features = []
    for nifti_path in nifti_files:
        try:
            logging.info("Processing: %s", nifti_path)
            img = nib.load(nifti_path)
            mask_data = img.get_fdata()
            features = extract_topology_features(mask_data, merge_labels=merge_labels)
            file_name = os.path.basename(nifti_path)
            subject_id = re.sub(r"_[0-2]_seg\.nii\.gz$", "", file_name)
            features["file_path"] = nifti_path
            features["file_name"] = file_name
            features["ID"] = subject_id
            all_features.append(features)
            logging.info("Successfully processed: %s", nifti_path)
        except Exception as exc:
            logging.error("Error processing %s: %s", nifti_path, exc)

    if not all_features:
        logging.warning("No files were processed successfully")
        return

    df = pd.DataFrame(all_features)
    cols = ["ID", "file_path", "file_name"] + [col for col in df.columns if col not in {"ID", "file_path", "file_name"}]
    df = df[cols]
    df.to_csv(output_csv, index=False)
    logging.info("Saved features for %d files to: %s", len(all_features), output_csv)
