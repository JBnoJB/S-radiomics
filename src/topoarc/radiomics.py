from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

from radiomics import featureextractor as FEE


def extract_radiomics_features(image_path: str | Path, mask_path: str | Path, yaml_path: str | Path) -> Dict[str, float]:
    extractor = FEE.RadiomicsFeatureExtractor(str(yaml_path))
    result = extractor.execute(str(image_path), str(mask_path))
    return {
        key: float(value)
        for key, value in result.items()
        if "diagnostics" not in key
    }


def extract_radiomics_batch(
    source_path: str | Path,
    mask_path: str | Path,
    save_dir: str | Path,
    yaml_path: str | Path,
    output_name: str = "LARC.csv",
) -> Path:
    source_dir = Path(source_path)
    mask_dir = Path(mask_path)
    output_dir = Path(save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_files = sorted(source_dir.glob("*.nii.gz"))
    csv_path = output_dir / output_name

    with csv_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = None

        for image_file in source_files:
            try:
                print(f"Processing file: {image_file.name}")
                base_name = image_file.name.replace(".nii.gz", "").split("_")[0]
                mask_file = mask_dir / image_file.name.replace(".nii.gz", "_seg.nii.gz")

                if not mask_file.exists():
                    print(f"No corresponding mask for source file {image_file.name}")
                    continue

                features = extract_radiomics_features(image_file, mask_file, yaml_path)
                if writer is None:
                    writer = csv.writer(csvfile)
                    writer.writerow(["ID", *features.keys()])

                writer.writerow([base_name, *features.values()])
            except Exception as exc:
                print(f"An error occurred while processing {image_file.name}: {exc}")

    return csv_path

