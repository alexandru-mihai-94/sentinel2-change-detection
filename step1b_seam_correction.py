"""
Step 1b — Seam Correction for Sentinel-2 Stacked Images

1. Detect the diagonal seam line from user-specified 50x50 boxes
   (simple per-row max-gradient + iterative outlier rejection).
2. Scan along the seam line across the full image and find ALL
   high-gradient pixels within a search window.
3. Mask each seam pixel with a 5 px wide x 10 px tall nodata patch.
4. Compute global-average offset correction (4 regions, excluding
   masked pixels) and apply additive shift.

Outputs (new files, originals untouched):
    data/processed/sentinel2_YYYYMMDD_stack_corrected.tif
    data/processed/sentinel2_YYYYMMDD_rgb_corrected.tif
    data/processed/seam_correction_diagnostic.png
"""

import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

OUT_DIR = "data/processed"
RESULTS_DIR = "results"
BAND_NAMES = ["Red (B04)", "Green (B03)", "Blue (B02)"]
BANDS_ID = ["B04", "B03", "B02"]

DATES = ["20230812", "20230902"]

#Seam intersection with lake for clear detection, can be modified for different conditions
SEAM_BOXES = {
    "20230812": {"x": 739, "y": 634, "size": 50},
    "20230902": {"x": 651, "y": 667, "size": 50},
}

# Mask patch dimensions for each detected seam pixel
MASK_W = 5   # pixels wide  (column span)
MASK_H = 9  # pixels tall  (row span)



# ── Seam line detection (v1: simple per-row argmax) ─────────────

def detect_seam_line_in_box(box, nodata=0):
    """
    For each row find the column with the largest summed horizontal
    gradient across all bands.  Fit a robust line with iterative
    outlier rejection.

    Returns (slope, intercept) in box coordinates:
        col_box = slope * row_box + intercept
    """
    n_bands, h, w = box.shape

    seam_rows = []
    seam_cols = []

    for r in range(h):
        row_grad = np.zeros(w - 1)
        for b in range(n_bands):
            row_data = box[b, r, :].astype(np.float64)
            row_grad += np.abs(np.diff(row_data))

        max_col = int(np.argmax(row_grad))
        max_val = row_grad[max_col]
        median_grad = np.median(row_grad)

        if max_val > median_grad * 3:
            seam_rows.append(r)
            seam_cols.append(max_col + 0.5)

    seam_rows = np.array(seam_rows, dtype=np.float64)
    seam_cols = np.array(seam_cols, dtype=np.float64)

    if len(seam_rows) < 5:
        print(f"    WARNING: only {len(seam_rows)} seam points, fallback to median")
        return 0.0, float(np.median(seam_cols)) if len(seam_cols) > 0 else 25.0

    # Iterative outlier rejection (3 rounds)
    for _ in range(3):
        if len(seam_rows) < 3:
            break
        coeffs = np.polyfit(seam_rows, seam_cols, 1)
        predicted = np.polyval(coeffs, seam_rows)
        residuals = np.abs(seam_cols - predicted)
        threshold = max(2.0 * np.std(residuals), 1.5)
        keep = residuals < threshold
        seam_rows = seam_rows[keep]
        seam_cols = seam_cols[keep]

    slope, intercept = np.polyfit(seam_rows, seam_cols, 1)
    print(f"    Line from {len(seam_rows)} inlier rows")
    return float(slope), float(intercept)


def box_line_to_image_line(slope, intercept, box_x, box_y):
    img_intercept = intercept + box_x - slope * box_y
    return slope, img_intercept


# ── Seam pixel masking ──────────────────────────────────────────

def find_and_mask_seam_pixels(data, slope, intercept, nodata=0,
                               mask_w=3, mask_h=7, anchor="center"):
    """
    Walk every row and place a mask_w x mask_h nodata patch on the
    seam column given by col = slope * row + intercept.

    anchor controls where the detected seam point sits within the patch:
        "center"    – centred on the point  (default)
        "n"         – point at bottom-centre of patch  (mask extends north)
        "s"         – point at top-centre              (mask extends south)
        "e"         – point at centre-left             (mask extends east)
        "w"         – point at centre-right            (mask extends west)
        "ne"        – point at bottom-left corner      (mask extends NE)
        "nw"        – point at bottom-right corner     (mask extends NW)
        "se"        – point at top-left corner         (mask extends SE)
        "sw"        – point at top-right corner        (mask extends SW)

    Returns (masked_data, seam_points, mask_map).
    """
    # Compute row/col offsets from the anchor point to patch edges.
    # (r_before, r_after) = rows above / below the point (inclusive).
    # (c_before, c_after) = cols left / right of the point (inclusive).
    anchor = anchor.lower().strip()
    if anchor == "center":
        r_before = mask_h // 2
        r_after  = mask_h - r_before - 1
        c_before = mask_w // 2
        c_after  = mask_w - c_before - 1
    elif anchor == "n":
        r_before = mask_h - 2;  r_after  = 1
        c_before = mask_w // 2; c_after  = mask_w - c_before - 1
    elif anchor == "s":
        r_before = 1;           r_after  = mask_h - 2
        c_before = mask_w // 2; c_after  = mask_w - c_before - 1
    elif anchor == "e":
        r_before = mask_h // 2; r_after  = mask_h - r_before - 1
        c_before = 1;           c_after  = mask_w - 2
    elif anchor == "w":
        r_before = mask_h // 2; r_after  = mask_h - r_before - 1
        c_before = mask_w - 2;  c_after  = 1
    elif anchor == "ne":
        r_before = mask_h - 2;  r_after  = 1
        c_before = 1;           c_after  = mask_w - 2
    elif anchor == "nw":
        r_before = mask_h - 2;  r_after  = 1
        c_before = mask_w - 2;  c_after  = 1
    elif anchor == "se":
        r_before = 1;           r_after  = mask_h - 2
        c_before = 1;           c_after  = mask_w - 2
    elif anchor == "sw":
        r_before = 1;           r_after  = mask_h - 2
        c_before = mask_w - 2;  c_after  = 1
    else:
        raise ValueError(f"Unknown anchor '{anchor}'. Use one of: "
                         "center, n, s, e, w, ne, nw, se, sw")

    n_bands, H, W = data.shape
    masked = data.copy()
    mask_map = np.zeros((H, W), dtype=bool)
    seam_points = []

    for r in range(H):
        c = int(round(slope * r + intercept))
        if c < 0 or c >= W:
            continue
        seam_points.append((r, c))
        r0 = max(0, r - r_before)
        r1 = min(H, r + r_after + 1)
        c0 = max(0, c - c_before)
        c1 = min(W, c + c_after + 1)
        mask_map[r0:r1, c0:c1] = True

    for b in range(n_bands):
        masked[b][mask_map] = nodata

    n_px = int(mask_map.sum())
    print(f"    Masked {n_px} pixels along {len(seam_points)} rows "
          f"(anchor={anchor}, patch={mask_w}x{mask_h}, "
          f"{100 * n_px / (H * W):.3f}%)")

    return masked, seam_points, mask_map


# ── Side mask / region means / offset correction ───────────────

def create_side_mask(height, width, slope, intercept):
    rows = np.arange(height)[:, np.newaxis]
    cols = np.arange(width)[np.newaxis, :]
    seam_col = slope * rows + intercept
    return cols < seam_col


def compute_region_means(data, mask, nodata=0):
    n_bands = data.shape[0]
    left_means, right_means = [], []
    for b in range(n_bands):
        band = data[b].astype(np.float64)
        valid = band != nodata
        lv = band[valid & mask]
        rv = band[valid & ~mask]
        left_means.append(float(lv.mean()) if lv.size > 0 else np.nan)
        right_means.append(float(rv.mean()) if rv.size > 0 else np.nan)
    return left_means, right_means


def apply_correction(data, side_mask, left_offsets, right_offsets, nodata=0):
    corrected = data.astype(np.float64).copy()
    n_bands = corrected.shape[0]
    for b in range(n_bands):
        valid = data[b] != nodata
        corrected[b][valid & side_mask] += left_offsets[b]
        corrected[b][valid & ~side_mask] += right_offsets[b]
    # Clip, preserve nodata
    for b in range(n_bands):
        valid = data[b] != nodata
        corrected[b][valid] = np.clip(corrected[b][valid], 1, 65535)
        corrected[b][~valid] = 0
    return corrected.astype(np.uint16)


# ── I/O helpers ─────────────────────────────────────────────────

def save_stack(path, arr, profile):
    p = profile.copy()
    # Bands are stored R, G, B (B04, B03, B02) — tag so viewers
    # interpret the band order correctly.
    p.update(photometric="rgb")
    with rasterio.open(path, "w", **p) as dst:
        for i in range(arr.shape[0]):
            dst.write(arr[i], i + 1)
            dst.set_band_description(i + 1, f"{BANDS_ID[i]} ({BAND_NAMES[i]})")


def save_rgb_preview(stack_path, rgb_path, profile):
    with rasterio.open(stack_path) as src:
        data = src.read()
        nodata = int(src.nodata) if src.nodata is not None else 0
    rgb = np.zeros_like(data, dtype=np.uint8)
    for b in range(data.shape[0]):
        band = data[b].astype(np.float32)
        valid = band[band != nodata]
        if valid.size > 0:
            p2, p98 = np.percentile(valid, [2, 98])
        else:
            p2, p98 = 0, 1
        clipped = np.clip(band, p2, max(p98, p2 + 1))
        scaled = (clipped - p2) / (p98 - p2) * 255
        rgb[b] = scaled.astype(np.uint8)
    rp = profile.copy()
    rp.update(dtype="uint8", nodata=None, photometric="rgb")
    with rasterio.open(rgb_path, "w", **rp) as dst:
        for i in range(data.shape[0]):
            dst.write(rgb[i], i + 1)
            dst.set_band_description(i + 1, f"{BANDS_ID[i]} ({BAND_NAMES[i]})")


def make_rgb_array(data, nodata=0):
    h, w = data.shape[1], data.shape[2]
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for b in range(3):
        band = data[b].astype(np.float32)
        valid = band[band != nodata]
        if valid.size > 0:
            p2, p98 = np.percentile(valid, [2, 98])
            if p98 > p2:
                rgb[:, :, b] = np.clip((band - p2) / (p98 - p2), 0, 1)
    return rgb


# ── Diagnostics ─────────────────────────────────────────────────

def plot_diagnostics(before, after, seam_lines, boxes,
                     seam_point_info, nodata=0):
    """
    3 rows x 5 cols:
      Row 0-1 (per date):
        col 0  – box BEFORE with seam line
        col 1  – box mask overlay (masked pixels highlighted)
        col 2  – box AFTER
        col 3  – full image BEFORE
        col 4  – full image AFTER
      Row 2:
        col 0-1 – col-mean profiles before/after for date 0
        col 2-3 – col-mean profiles before/after for date 1
        col 4   – summary text
    """
    fig = plt.figure(figsize=(24, 20))
    fig.suptitle("Seam Correction Diagnostics (v1 line + gradient masking)",
                 fontsize=15, fontweight="bold")
    gs = GridSpec(3, 5, figure=fig, hspace=0.3, wspace=0.3)

    for i, date in enumerate(DATES):
        H, W = before[date].shape[1], before[date].shape[2]
        slope, intercept = seam_lines[date]
        bx = boxes[date]
        x, y, s = bx["x"], bx["y"], bx["size"]
        seam_pts, mask_map = seam_point_info[date]

        # Seam line in box coords
        bi = slope * y + intercept - x
        line_r = np.array([0, s - 1])
        line_c = slope * line_r + bi

        # Seam line on full image
        r0, r1 = 0, H - 1
        c0 = slope * r0 + intercept
        c1 = slope * r1 + intercept

        # Col 0: box BEFORE + seam line
        box_before = before[date][:, y:y+s, x:x+s]
        ax = fig.add_subplot(gs[i, 0])
        ax.imshow(make_rgb_array(box_before, nodata))
        ax.plot(line_c - 0.5, line_r, color="yellow", lw=2, ls="--")
        ax.set_title(f"{date} Box — BEFORE")

        # Col 1: box mask overlay
        box_mask = mask_map[y:y+s, x:x+s]
        ax = fig.add_subplot(gs[i, 1])
        rgb_box = make_rgb_array(box_before, nodata)
        # Overlay mask in red
        overlay = rgb_box.copy()
        overlay[box_mask, 0] = 1.0
        overlay[box_mask, 1] = 0.0
        overlay[box_mask, 2] = 0.0
        ax.imshow(overlay)
        ax.plot(line_c - 0.5, line_r, color="yellow", lw=2, ls="--")
        ax.set_title(f"{date} Box — Masked pixels (red)")

        # Col 2: box AFTER
        box_after = after[date][:, y:y+s, x:x+s]
        ax = fig.add_subplot(gs[i, 2])
        ax.imshow(make_rgb_array(box_after, nodata))
        ax.plot(line_c - 0.5, line_r, color="yellow", lw=2, ls="--", alpha=0.4)
        ax.set_title(f"{date} Box — AFTER")

        # Col 3: full BEFORE
        ax = fig.add_subplot(gs[i, 3])
        ax.imshow(make_rgb_array(before[date], nodata))
        ax.plot([c0, c1], [r0, r1], color="yellow", lw=1.5, ls="--")
        rect = plt.Rectangle((x, y), s, s, lw=2,
                              edgecolor="cyan", facecolor="none")
        ax.add_patch(rect)
        ax.set_title(f"{date} Full — BEFORE")

        # Col 4: full AFTER
        ax = fig.add_subplot(gs[i, 4])
        ax.imshow(make_rgb_array(after[date], nodata))
        ax.plot([c0, c1], [r0, r1], color="yellow", lw=1.5, ls="--", alpha=0.4)
        rect = plt.Rectangle((x, y), s, s, lw=2,
                              edgecolor="cyan", facecolor="none")
        ax.add_patch(rect)
        ax.set_title(f"{date} Full — AFTER")

    # Row 2: column-mean profiles
    colors = ["red", "green", "blue"]
    for i, date in enumerate(DATES):
        bx = boxes[date]
        x, y, s = bx["x"], bx["y"], bx["size"]
        box_before = before[date][:, y:y+s, x:x+s]
        box_after = after[date][:, y:y+s, x:x+s]

        ax = fig.add_subplot(gs[2, i * 2])
        for b in range(3):
            cm = [box_before[b, :, c].astype(np.float64).mean()
                  for c in range(s)]
            ax.plot(cm, color=colors[b], lw=1, alpha=0.7, label=BAND_NAMES[b])
        ax.set_title(f"{date} Box col-means BEFORE")
        ax.set_xlabel("Column"); ax.set_ylabel("Mean value")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

        ax = fig.add_subplot(gs[2, i * 2 + 1])
        for b in range(3):
            cm = [box_after[b, :, c].astype(np.float64).mean()
                  for c in range(s)]
            ax.plot(cm, color=colors[b], lw=1, alpha=0.7, label=BAND_NAMES[b])
        ax.set_title(f"{date} Box col-means AFTER")
        ax.set_xlabel("Column"); ax.set_ylabel("Mean value")
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Summary text
    ax = fig.add_subplot(gs[2, 4])
    ax.axis("off")
    txt = "Seam Correction Summary\n\n"
    for date in DATES:
        sl, ic = seam_lines[date]
        pts, mm = seam_point_info[date]
        txt += (f"{date}:\n"
                f"  line: col = {sl:.4f}*row + {ic:.1f}\n"
                f"  gradient pts: {len(pts)}\n"
                f"  masked px: {int(mm.sum())}\n\n")
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    out = f"{RESULTS_DIR}/seam_correction_diagnostic.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Main ────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Step 1b: Seam Correction")
    print("=" * 60)

    # 1. Load
    images = {}
    profiles = {}
    for date in DATES:
        path = f"{OUT_DIR}/sentinel2_{date}_stack.tif"
        with rasterio.open(path) as src:
            images[date] = src.read()
            profiles[date] = src.profile.copy()
            nodata = int(src.nodata) if src.nodata is not None else 0
        print(f"  Loaded {date}: shape={images[date].shape}")

    before = {d: img.copy() for d, img in images.items()}

    # 2. Detect seam line in each box (v1 simple method)
    seam_lines = {}
    for date in DATES:
        bx = SEAM_BOXES[date]
        x, y, s = bx["x"], bx["y"], bx["size"]
        box = images[date][:, y:y+s, x:x+s]

        print(f"\n  {date}: detecting seam in {s}x{s} box at ({x}, {y})...")
        slope_box, intercept_box = detect_seam_line_in_box(box, nodata)
        print(f"    Box line: col = {slope_box:.4f} * row + {intercept_box:.2f}")

        slope_img, intercept_img = box_line_to_image_line(
            slope_box, intercept_box, x, y)
        print(f"    Image line: col = {slope_img:.4f} * row + {intercept_img:.2f}")

        H, W = images[date].shape[1], images[date].shape[2]
        c_top = slope_img * 0 + intercept_img
        c_bot = slope_img * (H - 1) + intercept_img
        print(f"    Seam at row 0: col={c_top:.1f}, "
              f"row {H-1}: col={c_bot:.1f}")

        seam_lines[date] = (slope_img, intercept_img)

    # 3. Find and mask seam gradient pixels along the line
    #    Adjust these to change the size of each nodata patch:
    mask_w = MASK_W   # pixels wide  (columns)
    mask_h = MASK_H   # pixels tall  (rows)
    print(f"\n  Masking seam pixels (patch {mask_w}x{mask_h})...")
    seam_point_info = {}
    for date in DATES:
        slope, intercept = seam_lines[date]
        print(f"  {date}:")
        images[date], seam_pts, mask_map = find_and_mask_seam_pixels(
            images[date], slope, intercept, nodata,
            mask_w=mask_w, mask_h=mask_h,anchor="se")
        seam_point_info[date] = (seam_pts, mask_map)

    # 4. Compute region means (on masked data — seam pixels excluded)
    print(f"\n  Computing region means (seam pixels excluded)...")
    masks = {}
    region_means = {}
    for date in DATES:
        slope, intercept = seam_lines[date]
        H, W = images[date].shape[1], images[date].shape[2]
        mask = create_side_mask(H, W, slope, intercept)
        masks[date] = mask

        left_m, right_m = compute_region_means(images[date], mask, nodata)
        region_means[date] = {"left": left_m, "right": right_m}

        print(f"  {date}:")
        for b in range(3):
            print(f"    {BAND_NAMES[b]}: left={left_m[b]:.1f}, "
                  f"right={right_m[b]:.1f}, "
                  f"diff={right_m[b] - left_m[b]:+.1f}")

    # 5. Global target per band (mean of 4 region means)
    print(f"\n  Global target (mean of 4 regions per band):")
    global_target = []
    for b in range(3):
        vals = []
        for date in DATES:
            vals.append(region_means[date]["left"][b])
            vals.append(region_means[date]["right"][b])
        target = float(np.nanmean(vals))
        global_target.append(target)
        print(f"    {BAND_NAMES[b]}: {target:.1f}  "
              f"(from {[f'{v:.1f}' for v in vals]})")

    # 6. Apply additive offsets
    print(f"\n  Applying corrections...")
    corrected = {}
    for date in DATES:
        left_offsets = [global_target[b] - region_means[date]["left"][b]
                        for b in range(3)]
        right_offsets = [global_target[b] - region_means[date]["right"][b]
                         for b in range(3)]

        print(f"  {date}:")
        for b in range(3):
            print(f"    {BAND_NAMES[b]}: left={left_offsets[b]:+.1f}, "
                  f"right={right_offsets[b]:+.1f}")

        corrected[date] = apply_correction(
            images[date], masks[date], left_offsets, right_offsets, nodata)

    # 7. Save
    print(f"\n  Saving corrected files (originals untouched)...")
    for date in DATES:
        sp = f"{OUT_DIR}/sentinel2_{date}_stack_corrected.tif"
        rp = f"{OUT_DIR}/sentinel2_{date}_rgb_corrected.tif"
        save_stack(sp, corrected[date], profiles[date])
        print(f"    Written: {sp}")
        save_rgb_preview(sp, rp, profiles[date])
        print(f"    Written: {rp}")

    # 8. Diagnostics
    print(f"\n  Generating diagnostic plots...")
    after_data = {d: corrected[d] for d in DATES}
    plot_diagnostics(before, after_data, seam_lines, SEAM_BOXES,
                     seam_point_info, nodata)

    print(f"\n{'='*60}")
    print("Seam correction complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
