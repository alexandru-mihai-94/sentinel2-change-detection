"""
Step 2b — Smooth and clean up binary change maps

Takes the binary change maps from step 2 and produces cleaner versions:
  1. Remove small regions below a minimum area threshold.
  2. Fill small holes inside change regions.
  3. Morphological close (dilate then erode) to merge nearby fragments.

Reads:
    data/processed/change_{method}_binary.tif   (raw binary, uint8)

Writes:
    data/processed/change_{method}_clean.tif    (cleaned binary, uint8)
    data/processed/step2b_diagnostic.png        (comparison plot)
"""

import glob
import os
import sys

import numpy as np
import rasterio
from scipy.ndimage import label, binary_closing, binary_opening
import matplotlib.pyplot as plt

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results"

METHODS = ["euclidean", "difference", "ratio", "MAD",
           "green_red_index", "PCA", "mahalanobis"]

# Minimum region area in pixels — regions smaller than this are removed
MIN_AREA_PX = 50

# Maximum hole area in pixels — holes smaller than this are filled
MAX_HOLE_PX = 100

# Morphological closing radius (disk) — merges fragments within this distance
CLOSE_RADIUS = 3


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_single(path):
    with rasterio.open(path) as src:
        return src.read(1), src.profile.copy()


def write_raster(path, data, profile, desc):
    p = profile.copy()
    p.update(count=1, dtype="uint8", compress="lzw")
    p.pop("photometric", None)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(data.astype(np.uint8), 1)
        dst.set_band_description(1, desc)
    print(f"  Written: {path}")


# ---------------------------------------------------------------------------
# Cleaning pipeline
# ---------------------------------------------------------------------------

def make_disk(radius):
    """Create a circular structuring element."""
    d = 2 * radius + 1
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y <= radius * radius).astype(np.uint8)


def remove_small_regions(mask, min_area):
    """Remove connected components smaller than min_area."""
    labels, n = label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    # sizes[0] is background
    keep = sizes >= min_area
    keep[0] = False  # background stays False
    return keep[labels]


def fill_small_holes(mask, max_hole):
    """Fill holes (connected components of background inside foreground)
    that are smaller than max_hole pixels."""
    inv = ~mask
    hole_labels, n = label(inv)
    if n == 0:
        return mask
    sizes = np.bincount(hole_labels.ravel())
    # Label 0 in inv = the main foreground — don't fill that
    # We want to fill small background components that are holes
    filled = mask.copy()
    for lbl in range(1, n + 1):
        if sizes[lbl] < max_hole:
            filled[hole_labels == lbl] = True
    return filled


def clean_binary(binary, valid, min_area=MIN_AREA_PX,
                 max_hole=MAX_HOLE_PX, close_radius=CLOSE_RADIUS):
    """
    1. Morphological close — merge nearby fragments.
    2. Remove connected components smaller than min_area.
    3. Fill holes smaller than max_hole.
    """
    mask = binary > 0

    # Close: dilate then erode — bridges small gaps
    if close_radius > 0:
        struct = make_disk(close_radius)
        mask = binary_closing(mask, structure=struct)

    # Remove small objects
    mask = remove_small_regions(mask, min_area)

    # Fill small holes
    mask = fill_small_holes(mask, max_hole)

    # Light opening to smooth jagged edges
    if close_radius > 0:
        struct_small = make_disk(max(1, close_radius - 1))
        mask = binary_opening(mask, structure=struct_small)

    mask = mask & valid
    return np.where(mask, np.uint8(255), np.uint8(0))


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def plot_diagnostics(results, valid):
    """One row per method: raw binary | cleaned."""
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle("Step 2b — Change Map Cleaning", fontsize=14, fontweight="bold")

    for i, (name, raw, cleaned) in enumerate(results):
        for j, (img, title) in enumerate([
            (raw, f"{name} — raw binary"),
            (cleaned, f"{name} — cleaned"),
        ]):
            ax = axes[i, j]
            display = np.zeros((*img.shape, 3), dtype=np.float32)
            display[img > 0] = [1, 0.3, 0]      # change = orange
            display[~valid] = [0.2, 0.2, 0.2]    # nodata = dark grey
            ax.imshow(display)
            n_px = int((img[valid] > 0).sum())
            ax.set_title(f"{title}\n({n_px} px)", fontsize=9)
            ax.axis("off")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "step2b_diagnostic.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Step 2b: Smooth & Clean Change Maps")
    print("=" * 60)
    print(f"  Min region area:  {MIN_AREA_PX} px")
    print(f"  Max hole fill:    {MAX_HOLE_PX} px")
    print(f"  Closing radius:   {CLOSE_RADIUS} px")

    # Build valid mask from the corrected stacks (same as step 2)
    before_path = os.path.join(PROCESSED_DIR,
                               "sentinel2_20230812_stack_corrected.tif")
    after_path = os.path.join(PROCESSED_DIR,
                              "sentinel2_20230902_stack_corrected.tif")

    for p in (before_path, after_path):
        if not os.path.exists(p):
            print(f"  ERROR: {p} not found.")
            sys.exit(1)

    with rasterio.open(before_path) as src:
        before = src.read().astype(np.float32)
        nodata = src.nodata
    with rasterio.open(after_path) as src:
        after = src.read().astype(np.float32)

    if nodata is not None:
        valid = np.all(before != nodata, axis=0) & np.all(after != nodata, axis=0)
    else:
        valid = np.ones(before.shape[1:], dtype=bool)

    print(f"  Valid pixels: {int(valid.sum())}")

    diag_results = []

    for name in METHODS:
        # Find binary file — supports both old (no tag) and new (with tag) names
        candidates = glob.glob(
            os.path.join(PROCESSED_DIR, f"change_{name}_binary*.tif"))
        if not candidates:
            print(f"\n  Skipping {name} — no binary file found")
            continue

        # Pick the most recently modified file if multiple exist
        binary_path = max(candidates, key=os.path.getmtime)
        # Extract threshold tag from filename for the clean output
        base = os.path.basename(binary_path)
        # e.g. "change_MAD_binary_otsu0.4521.tif" → "_otsu0.4521"
        tag = base.replace(f"change_{name}_binary", "").replace(".tif", "")

        print(f"\n--- {name} ---")
        print(f"  Input: {binary_path}")
        binary, prof = load_single(binary_path)

        cleaned = clean_binary(binary, valid)
        raw_n = int((binary[valid] > 0).sum())
        clean_n = int((cleaned[valid] > 0).sum())
        print(f"  Raw: {raw_n} px → Cleaned: {clean_n} px "
              f"(delta: {clean_n - raw_n:+d} px)")

        clean_fname = f"change_{name}_clean{tag}.tif"
        write_raster(os.path.join(PROCESSED_DIR, clean_fname),
                     cleaned, prof, f"{name}_cleaned{tag}")

        diag_results.append((name, binary, cleaned))

    if diag_results:
        print("\n  Generating diagnostic plot...")
        plot_diagnostics(diag_results, valid)

    print(f"\n{'='*60}")
    print("Done.  Outputs: change_{method}_clean.tif")
    print("=" * 60)


if __name__ == "__main__":
    main()
