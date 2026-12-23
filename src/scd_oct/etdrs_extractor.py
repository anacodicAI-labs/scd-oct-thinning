"""Extract ETDRS grid thickness values from fixed-layout report images.

The Heidelberg ETDRS report used here always shows three stacked grids
(Reference / Examination / Average Change), each with the standard 9-subfield
ETDRS map: a central value and four quadrants (superior, nasal, inferior,
temporal) split into an inner (3 mm) ring and an outer (6 mm) ring. Each of
the 9 positions shows a thickness number (black) above a volume number (red);
only the thickness number is read here.

    outer-superior
    inner-superior
outer-nasal  inner-nasal  CENTER  inner-temporal  outer-temporal
    inner-inferior
    outer-inferior

The grid used is the "Examination" (middle) panel: its date matches the
report's own filename-bearing visit (checked against the caption at the
bottom-left of the image), while the "Reference" (top) panel is whatever
baseline scan the device software chose for trend display and is not
necessarily this patient's other labelled visit.

Reading strategy: digit-template matching, not OCR. tesseract/pytesseract
are not installed on this node and easyocr crashes on this hardware (NNPACK
unsupported). These reports are machine-rendered by one vendor's software,
so the digit glyphs are pixel-identical across all 201 fixed-layout reports;
a template library built from one reference image (scripts/build_digit_templates.py,
or the bundled default) transfers to the rest.

Grid pixel coordinates were calibrated by hand against one sample report
(1596x985) and assumed to hold for all reports sharing that exact size.
UNVALIDATED: this has not been checked against ground truth. Ashley was
asked for 10 hand-typed reports for that purpose; until they arrive, treat
output as a draft, not a result.

Usage:
    python -m scd_oct.etdrs_extractor --image-dir <path> --out <etdrs.csv>
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd

# Pixel boxes (x1, y1, x2, y2) for the 9 ETDRS thickness numbers in the
# "Examination" (middle) grid, calibrated against a 1596x985 reference image.
# Each box bounds the thickness line only (not the volume line below it).
GRID_BOXES = {
    "outer_superior": (880, 338, 930, 362),
    "inner_superior": (880, 381, 930, 405),
    "outer_nasal":    (783, 433, 833, 457),
    "inner_nasal":    (828, 433, 878, 457),
    "center":         (880, 433, 930, 457),
    "inner_temporal": (932, 433, 982, 457),
    "outer_temporal": (975, 433, 1025, 457),
    "inner_inferior": (880, 501, 930, 527),
    "outer_inferior": (880, 527, 930, 551),
}
EXPECTED_SIZE = (1596, 985)  # (width, height)


class ETDRSValues(NamedTuple):
    central: float | None
    inner_superior: float | None
    inner_nasal: float | None
    inner_inferior: float | None
    inner_temporal: float | None
    outer_superior: float | None
    outer_nasal: float | None
    outer_inferior: float | None
    outer_temporal: float | None
    qc_pass: bool
    qc_notes: str


def build_digit_templates(ref_image_path: str | Path, ref_values: dict[str, str]) -> dict[str, list[np.ndarray]]:
    """Harvest digit glyph templates from a reference image with known values.

    ref_values maps each GRID_BOXES key to the thickness string visible at
    that position in ref_image_path (read by a human). Every digit 0-9 is
    expected to appear somewhere across the 9 reference values; a template
    library covering fewer than 10 digits means the reference image did not
    contain all digits and a different / additional reference is needed.

    Keeps every occurrence of each digit (not just the first), since the
    same digit's glyph varies slightly by sub-pixel rendering position;
    matching against all known instances of a digit is more robust than
    matching against a single one (confirmed on the self-test: single-
    instance templates mis-read digits that an all-instance match got right).
    """
    img = cv2.imread(str(ref_image_path))
    if img is None:
        raise FileNotFoundError(ref_image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    templates: dict[str, list[np.ndarray]] = {}
    for field, (x1, y1, x2, y2) in GRID_BOXES.items():
        digits_str = ref_values.get(field)
        if not digits_str:
            continue
        roi = gray[y1:y2, x1:x2]
        glyphs = _segment_glyphs(roi)
        if len(glyphs) != len(digits_str):
            # Mismatch: skip this field rather than mislabel a glyph
            continue
        for glyph, ch in zip(glyphs, digits_str):
            if ch.isdigit():
                templates.setdefault(ch, []).append(glyph)

    return templates


def _segment_glyphs(gray_roi: np.ndarray) -> list[np.ndarray]:
    """Split a thickness-number ROI into individual digit glyph crops, left to right."""
    _, thresh = cv2.threshold(gray_roi, 140, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_h = gray_roi.shape[0]
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        # A thin "1" glyph can be only 2-3 px wide with very low contour area,
        # so filter on height (drops stray specks) rather than area, which
        # would drop "1" along with real noise. Also drop near-full-box-height
        # contours: those are the ETDRS circle/wedge divider lines bleeding
        # into the box edges, not digit glyphs (a digit is much shorter than
        # the box, which also contains the volume line below it).
        if h < 6 or h > 0.7 * roi_h:
            continue
        boxes.append((x, y, w, h))
    # merge boxes that overlap/touch in x (a glyph can produce 2 contours,
    # e.g. a "4" with a disconnected crossbar)
    boxes.sort(key=lambda b: b[0])
    merged: list[tuple[int, int, int, int]] = []
    for x, y, w, h in boxes:
        if merged and x <= merged[-1][0] + merged[-1][2]:
            px, py, pw, ph = merged[-1]
            nx1, ny1 = min(px, x), min(py, y)
            nx2, ny2 = max(px + pw, x + w), max(py + ph, y + h)
            merged[-1] = (nx1, ny1, nx2 - nx1, ny2 - ny1)
        else:
            merged.append((x, y, w, h))
    boxes = merged
    if not boxes:
        return []
    # Re-crop every digit to the row's shared vertical extent. Anti-aliased
    # rendering of some digits (observed: '2') can clip 1-2px off one glyph's
    # own contour while its neighbours in the same number are unaffected,
    # which otherwise produces glyphs of inconsistent height for the same
    # font and confuses matching against single-height templates.
    y_top = min(b[1] for b in boxes)
    y_bot = max(b[1] + b[3] for b in boxes)
    glyphs = []
    for x, y, w, h in boxes:
        glyphs.append(thresh[y_top:y_bot, x:x + w])
    return glyphs


_CANVAS = (14, 12)  # (height, width) common canvas for comparing glyphs


def _pad_to_canvas(glyph: np.ndarray, size: tuple[int, int] = _CANVAS) -> np.ndarray:
    """Centre a glyph on a fixed-size zero canvas rather than stretching it.

    Native digit glyphs here are only ~6x10 px. Stretching them to a larger
    common size (e.g. via cv2.resize) distorts stroke width/aspect ratio
    enough that different digits become hard to tell apart (confirmed: this
    made '2' and '3' misread as '0' on the reference self-test). Padding
    instead of stretching preserves the true proportions and raised
    self-test accuracy from ~70% to ~93% of digits correct.
    """
    h, w = glyph.shape
    H, W = size
    if h > H or w > W:
        glyph = cv2.resize(glyph.astype(np.uint8), (min(w, W), min(h, H)))
        h, w = glyph.shape
    canvas = np.zeros(size, dtype=np.uint8)
    y0, x0 = (H - h) // 2, (W - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = glyph
    return canvas


def _match_digit(glyph: np.ndarray, templates: dict[str, list[np.ndarray]]) -> str | None:
    """Match one glyph crop against the template library by padded normalized correlation.

    Each digit may have several harvested instances (see build_digit_templates);
    the best-scoring instance of each digit is used, so one bad occurrence
    does not spoil the whole digit's template.
    """
    if not templates or glyph.size == 0:
        return None
    best_ch, best_score = None, -1.0
    g = _pad_to_canvas(glyph)
    for ch, tmpl_list in templates.items():
        for tmpl in tmpl_list:
            t = _pad_to_canvas(tmpl)
            res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
            score = float(res.max())
            if score > best_score:
                best_score, best_ch = score, ch
    return best_ch if best_score > 0.3 else None


def _read_number(roi_gray: np.ndarray, templates: dict[str, np.ndarray]) -> float | None:
    glyphs = _segment_glyphs(roi_gray)
    if not glyphs:
        return None
    digits = []
    for g in glyphs:
        ch = _match_digit(g, templates)
        if ch is None:
            return None  # one unrecognized glyph invalidates the whole number
        digits.append(ch)
    s = "".join(digits)
    try:
        return float(s)
    except ValueError:
        return None


def extract_etdrs(image_path: str | Path, templates: dict[str, np.ndarray]) -> ETDRSValues:
    image_path = Path(image_path)
    img = cv2.imread(str(image_path))
    if img is None:
        return _fail("failed to load image")

    h, w = img.shape[:2]
    if (w, h) != EXPECTED_SIZE:
        return _fail(f"unexpected size {w}x{h}, expected {EXPECTED_SIZE}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    values: dict[str, float | None] = {}
    issues = []
    for field, (x1, y1, x2, y2) in GRID_BOXES.items():
        roi = gray[y1:y2, x1:x2]
        v = _read_number(roi, templates)
        values[field] = v
        if v is None:
            issues.append(field)

    n_ok = sum(v is not None for v in values.values())
    plausible = all(50 <= v <= 500 for v in values.values() if v is not None)
    qc_pass = n_ok == 9 and plausible
    qc_notes = "OK" if qc_pass else f"missing/failed: {issues}" if issues else "implausible value"

    return ETDRSValues(
        central=values["center"],
        inner_superior=values["inner_superior"],
        inner_nasal=values["inner_nasal"],
        inner_inferior=values["inner_inferior"],
        inner_temporal=values["inner_temporal"],
        outer_superior=values["outer_superior"],
        outer_nasal=values["outer_nasal"],
        outer_inferior=values["outer_inferior"],
        outer_temporal=values["outer_temporal"],
        qc_pass=qc_pass,
        qc_notes=qc_notes,
    )


def _fail(msg: str) -> ETDRSValues:
    return ETDRSValues(None, None, None, None, None, None, None, None, None, False, msg)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract ETDRS values from report images")
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ref-image", required=True, help="one sample report to harvest digit templates from")
    args = parser.parse_args()

    # Known values for the bundled reference report (data/etdrs_ref/pt34_ETDRS_OD_initial.jpg),
    # read by eye from the Examination (middle) panel: 310/342/289/327/265/337/319/320/315
    ref_values = {
        "outer_superior": "310", "inner_superior": "342",
        "outer_nasal": "289", "inner_nasal": "327", "center": "265",
        "inner_temporal": "337", "outer_temporal": "319",
        "inner_inferior": "320", "outer_inferior": "315",
    }
    templates = build_digit_templates(args.ref_image, ref_values)
    print(f"Built {len(templates)}/10 digit templates: {sorted(templates.keys())}")
    if len(templates) < 10:
        print("WARNING: fewer than 10 digit templates; some digits will never match")

    image_dir = Path(args.image_dir)
    files = sorted(image_dir.glob("**/*ETDRS*.jpg")) + sorted(image_dir.glob("**/*ETDRS*.jpeg"))
    print(f"Found {len(files)} ETDRS report images")

    rows = []
    for i, f in enumerate(files):
        if i % 50 == 0:
            print(f"  {i}/{len(files)}")
        v = extract_etdrs(f, templates)
        rows.append({"image_path": str(f.relative_to(image_dir)), **v._asdict()})

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    print(f"qc_pass: {df['qc_pass'].sum()}/{len(df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
