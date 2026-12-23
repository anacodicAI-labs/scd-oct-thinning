"""Audit the visit-tag assignment logic for single-visit patients.

W3: Make the untagged-visit assumption explicit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def audit_visit_tags(labels_xlsx: str | Path, images_root: str | Path) -> dict:
    """Check how many scans are tagged 'initial'/'final' vs untagged.

    Returns a dict with audit results.
    """
    df = pd.read_csv(labels_xlsx) if str(labels_xlsx).endswith('.csv') else \
         pd.read_excel(labels_xlsx, sheet_name=0)

    images_root = Path(images_root)

    # Find all image files
    all_images = list(images_root.glob("**/*.jpg")) + list(images_root.glob("**/*.png"))

    # Parse filenames: pt{N}_{view}_{location}_{visit}.{ext}
    # visit is "initial" or "final", or missing
    untagged_images = []
    tagged_images = []

    for img_path in all_images:
        name = img_path.stem
        if any(x in name for x in ["ETDRS", "OCT_Images"]):
            continue  # skip non-B-scan images

        parts = name.split("_")
        if len(parts) >= 3:
            last_part = parts[-1]
            if last_part in ["initial", "final"]:
                tagged_images.append(name)
            else:
                untagged_images.append(name)

    print("=== Visit Tag Audit ===")
    print(f"Total image files: {len(all_images)}")
    print(f"Tagged (initial/final): {len(tagged_images)}")
    print(f"Untagged: {len(untagged_images)}")
    print(f"\nUntagged image samples (first 10):")
    for img in untagged_images[:10]:
        print(f"  {img}")

    # Check labels
    print(f"\n=== Label Rows ===")
    print(f"Total label rows: {len(df)}")
    if 'Initial or final?' in df.columns:
        print(df['Initial or final?'].value_counts())
    elif 'initial_final' in df.columns:
        print(df['initial_final'].value_counts())

    # Count unique patients in both
    if 'subject_id' in df.columns:
        labeled_patients = df['subject_id'].nunique()
        print(f"\nLabeled patients: {labeled_patients}")

    return {
        "total_images": len(all_images),
        "tagged_images": len(tagged_images),
        "untagged_images": len(untagged_images),
        "total_label_rows": len(df),
    }


def main():
    parser = argparse.ArgumentParser(description="Audit visit tag logic")
    parser.add_argument("--labels", required=True, help="Labels file (xlsx or csv)")
    parser.add_argument("--images", required=True, help="Images root directory")

    args = parser.parse_args()

    result = audit_visit_tags(args.labels, args.images)
    print(f"\nAudit result: {result}")


if __name__ == "__main__":
    main()
