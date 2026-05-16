from __future__ import annotations

import csv
import glob
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from .feature_config import HESSIAN_CONFIG, STATS_CONFIG


def stats_with_prefix(arr: Iterable[float], prefix: str) -> dict[str, float]:
    values = np.asarray(list(arr), dtype=float).flatten()
    if values.size == 0:
        values = np.asarray([0.0], dtype=float)

    stats = {
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
    }
    for p in STATS_CONFIG["percentiles"]:
        stats[f"{prefix}_p{p}"] = float(np.percentile(values, p))
    return stats


def compute_hessian_features(image_array: np.ndarray, mask_array: np.ndarray, sigma: float = 1.0) -> dict[str, float]:
    smoothed = ndimage.gaussian_filter(image_array, sigma)

    Hxx = ndimage.gaussian_filter(smoothed, sigma=sigma, order=[2, 0, 0])
    Hyy = ndimage.gaussian_filter(smoothed, sigma=sigma, order=[0, 2, 0])
    Hzz = ndimage.gaussian_filter(smoothed, sigma=sigma, order=[0, 0, 2])
    Hxy = ndimage.gaussian_filter(smoothed, sigma=sigma, order=[1, 1, 0])
    Hxz = ndimage.gaussian_filter(smoothed, sigma=sigma, order=[1, 0, 1])
    Hyz = ndimage.gaussian_filter(smoothed, sigma=sigma, order=[0, 1, 1])

    eigenvalues = np.zeros((3,) + image_array.shape, dtype=float)
    mask = mask_array > 0

    for i in range(image_array.shape[0]):
        for j in range(image_array.shape[1]):
            for k in range(image_array.shape[2]):
                if not mask[i, j, k]:
                    continue
                hessian = np.array(
                    [
                        [Hxx[i, j, k], Hxy[i, j, k], Hxz[i, j, k]],
                        [Hxy[i, j, k], Hyy[i, j, k], Hyz[i, j, k]],
                        [Hxz[i, j, k], Hyz[i, j, k], Hzz[i, j, k]],
                    ]
                )
                try:
                    eigenvalues[:, i, j, k] = np.sort(np.real(np.linalg.eigvals(hessian)))
                except np.linalg.LinAlgError:
                    continue

    lambda1 = eigenvalues[2][mask]
    lambda2 = eigenvalues[1][mask]
    lambda3 = eigenvalues[0][mask]

    if len(lambda1) == 0:
        names = ["lambda1", "lambda2", "lambda3", "vesselness", "blobness", "structureness", "shape_index", "curvedness"]
        return {
            key: value
            for name in names
            for key, value in stats_with_prefix([0.0], f"{HESSIAN_CONFIG['feature_prefix']}{name}").items()
        }

    features: dict[str, float] = {}
    prefix = HESSIAN_CONFIG["feature_prefix"]

    features.update(stats_with_prefix(lambda1, f"{prefix}lambda1"))
    features.update(stats_with_prefix(lambda2, f"{prefix}lambda2"))
    features.update(stats_with_prefix(lambda3, f"{prefix}lambda3"))

    alpha = 0.5
    beta = 0.5
    c = 0.5 * float(np.mean(np.abs(lambda2)))
    if c == 0:
        c = 1e-6

    ra = np.divide(np.abs(lambda2), np.abs(lambda3), out=np.zeros_like(lambda2), where=np.abs(lambda3) > 1e-10)
    rb = np.divide(np.abs(lambda1), np.sqrt(np.abs(lambda2 * lambda3) + 1e-10))
    s = np.sqrt(lambda1**2 + lambda2**2 + lambda3**2)

    vesselness = np.zeros_like(lambda1)
    valid_mask = (lambda2 < 0) & (lambda3 < 0)
    vesselness[valid_mask] = (
        (1 - np.exp(-(ra[valid_mask] ** 2) / (2 * alpha**2)))
        * np.exp(-(rb[valid_mask] ** 2) / (2 * beta**2))
        * (1 - np.exp(-(s[valid_mask] ** 2) / (2 * c**2)))
    )
    features.update(stats_with_prefix(vesselness, f"{prefix}vesselness"))

    blobness = np.divide(np.abs(lambda3), np.abs(lambda1), out=np.zeros_like(lambda3), where=np.abs(lambda1) > 1e-10)
    features.update(stats_with_prefix(blobness, f"{prefix}blobness"))

    structureness = np.sqrt(lambda1**2 + lambda2**2 + lambda3**2)
    features.update(stats_with_prefix(structureness, f"{prefix}structureness"))

    shape_index = (2 / np.pi) * np.arctan2(lambda2 + lambda3, lambda1 - lambda3)
    features.update(stats_with_prefix(shape_index, f"{prefix}shape_index"))

    curvedness = np.sqrt((lambda1**2 + lambda2**2 + lambda3**2) / 3)
    features.update(stats_with_prefix(curvedness, f"{prefix}curvedness"))

    return features


def save_features_to_csv(features_list: list[dict[str, float]], output_csv: str | Path) -> None:
    if not features_list:
        print("No features to save")
        return

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    feature_names = ["ID", *sorted(k for k in features_list[0].keys() if k != "ID")]
    with output_csv.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(feature_names)
        for features in features_list:
            writer.writerow([features.get(name, "") for name in feature_names])

    print(f"[Done] Feature extraction completed. Results saved to: {output_csv}")


def extract_numeric_shape_features(
    image_path: str | Path,
    mask_path: str | Path,
    output_csv: str | Path | None = None,
    label: int = 1,
    sigmas: list[float] | None = None,
) -> dict[str, float]:
    if sigmas is None:
        sigmas = HESSIAN_CONFIG["sigmas"]

    image_path = Path(image_path)
    mask_path = Path(mask_path)
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask file not found: {mask_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = sitk.ReadImage(str(image_path))
    mask_image = sitk.ReadImage(str(mask_path), sitk.sitkUInt8)
    image_array = sitk.GetArrayFromImage(image)
    mask_array = sitk.GetArrayFromImage(mask_image)

    label_stats_filter = sitk.LabelShapeStatisticsImageFilter()
    label_stats_filter.Execute(mask_image)
    if label not in label_stats_filter.GetLabels():
        raise ValueError(f"Label {label} not found in mask. Available labels: {label_stats_filter.GetLabels()}")

    features: dict[str, float] = {
        "Shape_NumberOfPixels": float(label_stats_filter.GetNumberOfPixels(label)),
        "Shape_PhysicalSize": float(label_stats_filter.GetPhysicalSize(label)),
        "Shape_Elongation": float(label_stats_filter.GetElongation(label)),
        "Shape_Flatness": float(label_stats_filter.GetFlatness(label)),
        "Shape_EquivalentSphericalRadius": float(label_stats_filter.GetEquivalentSphericalRadius(label)),
        "Shape_FeretDiameter": float(label_stats_filter.GetFeretDiameter(label)),
    }

    eed = label_stats_filter.GetEquivalentEllipsoidDiameter(label)
    features["Shape_EquivalentEllipsoidDiameter_X"] = float(eed[0])
    features["Shape_EquivalentEllipsoidDiameter_Y"] = float(eed[1])
    features["Shape_EquivalentEllipsoidDiameter_Z"] = float(eed[2])

    try:
        for sigma in sigmas:
            hessian_features = compute_hessian_features(image_array, mask_array, sigma)
            features.update({f"{k}_sigma{sigma}": v for k, v in hessian_features.items()})
    except Exception as exc:
        print(f"Warning: Hessian feature extraction failed: {exc}")

    if output_csv:
        save_features_to_csv([features], output_csv)

    return features


def extract_features_batch(
    image_folder: str | Path,
    mask_folder: str | Path,
    output_csv: str | Path,
    sigmas: list[float] | None = None,
) -> None:
    image_folder = Path(image_folder)
    mask_folder = Path(mask_folder)
    image_files = glob.glob(str(image_folder / "*.nii.gz"))
    if not image_files:
        print(f"No .nii.gz files found in {image_folder}")
        return

    features_list: list[dict[str, float]] = []
    for image_file in image_files:
        try:
            image_path = Path(image_file)
            mask_path = mask_folder / image_path.name
            subject_id = image_path.name.split("_")[0]
            if not mask_path.exists():
                print(f"Warning: matching mask file not found: {mask_path}")
                continue

            print(f"Processing: {subject_id}")
            features = extract_numeric_shape_features(image_path, mask_path, output_csv=None, label=1, sigmas=sigmas)
            features["ID"] = subject_id
            features_list.append(features)
        except Exception as exc:
            print(f"Error processing {image_file}: {exc}")

    save_features_to_csv(features_list, output_csv)
