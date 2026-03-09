"""
Step 2 — Change Detection on seam-corrected images

Uses the corrected + seam-masked stacks from step 1b.  Pixels that were
masked as part of the seam (nodata = 0) are excluded from all methods.

Methods:
    1. Euclidean distance  — provided baseline, simple L2 norm
    2. Band difference     — mean |after − before| per band
    3. Band ratio          — mean |log(after / before)| per band
    4. MAD                 — Multivariate Alteration Detection (CCA chi²)
    5. Green-Red index     — proxy vegetation index differencing
    6. PCA change          — last PCs of the stacked 6-band cube

Outputs (all in data/processed/):
    change_{method}.tif          float32 [0-1]
    change_{method}_binary.tif   uint8 0/255
"""

import os
import sys

import numpy as np
import rasterio
from scipy.ndimage import median_filter

PROCESSED_DIR = "data/processed"
STACK_BEFORE = os.path.join(PROCESSED_DIR, "sentinel2_20230812_stack_corrected.tif")
STACK_AFTER = os.path.join(PROCESSED_DIR, "sentinel2_20230902_stack_corrected.tif")

# Per-method thresholds: set to a float to override Otsu, or None for auto.
# Example: {"MAD": 0.65, "difference": 0.60}
METHOD_THRESHOLDS = {
    "euclidean":       None,
    "difference":      None,
    "ratio":           None,
    "MAD":             None,
    "green_red_index": None,
    "PCA":             None,
}


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_stack(path):
    with rasterio.open(path) as src:
        return src.read().astype(np.float32), src.profile.copy()


def build_valid_mask(before, after, nodata):
    """True where ALL bands are valid in BOTH dates."""
    if nodata is None:
        return np.ones(before.shape[1:], dtype=bool)
    return np.all(before != nodata, axis=0) & np.all(after != nodata, axis=0)


def write_raster(path, data, profile, dtype, desc):
    p = profile.copy()
    p.update(count=1, dtype=dtype, compress="lzw")
    p.pop("photometric", None)
    with rasterio.open(path, "w", **p) as dst:
        dst.write(data.astype(dtype), 1)
        dst.set_band_description(1, desc)
    print(f"  Written: {path}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_to_01(arr, valid):
    """Robust normalization to [0,1] using 1st–99th percentile."""
    vals = arr[valid]
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    p1, p99 = np.percentile(vals, [1, 99])
    out = arr.copy()
    if p99 > p1:
        out = (out - p1) / (p99 - p1)
    out = np.clip(out, 0, 1).astype(np.float32)
    out[~valid] = 0
    return out


def otsu_threshold(values):
    """Otsu's method on arbitrary-range values."""
    hist, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    total = hist.sum()
    if total == 0:
        return float(np.median(values))
    cum_w = np.cumsum(hist)
    cum_wm = np.cumsum(hist * centers)
    gm = cum_wm[-1]
    best_t, best_v = float(centers[len(centers) // 2]), 0.0
    for i in range(len(hist)):
        w0, w1 = cum_w[i], total - cum_w[i]
        if w0 == 0 or w1 == 0:
            continue
        m0, m1 = cum_wm[i] / w0, (gm - cum_wm[i]) / w1
        v = w0 * w1 * (m0 - m1) ** 2
        if v > best_v:
            best_v = v
            best_t = float(centers[i])
    return best_t


def binarize(change_map, valid, label, threshold=None):
    """
    Binarize a change map.
    - threshold=None  → use Otsu (with mean+2std fallback if result is empty)
    - threshold=float → use that fixed value directly, no fallback

    Returns (binary_array, thr_tag) where thr_tag encodes the method and
    value used, e.g. "otsu0.4521", "thr0.6000", "fb0.3200".
    """
    n_valid = int(valid.sum())

    if threshold is not None:
        thr = threshold
        binary = np.where(change_map > thr, np.uint8(255), np.uint8(0))
        binary[~valid] = 0
        n_change = int((binary[valid] > 0).sum())
        print(f"  {label} Fixed threshold: {thr:.4f}")
        print(f"  {label} Changed pixels: {n_change}/{n_valid} "
              f"({100 * n_change / n_valid:.1f}%)")
        thr_tag = f"thr{thr:.4f}"
        return binary, thr_tag

    # Otsu path
    thr = otsu_threshold(change_map[valid])
    binary = np.where(change_map > thr, np.uint8(255), np.uint8(0))
    binary[~valid] = 0
    n_change = int((binary[valid] > 0).sum())
    print(f"  {label} Otsu threshold: {thr:.4f}")
    print(f"  {label} Changed pixels: {n_change}/{n_valid} "
          f"({100 * n_change / n_valid:.1f}%)")
    thr_tag = f"otsu{thr:.4f}"

    if n_change == 0:
        mu = change_map[valid].mean()
        sig = change_map[valid].std()
        thr = mu + 2 * sig
        binary = np.where(change_map > thr, np.uint8(255), np.uint8(0))
        binary[~valid] = 0
        n_change = int((binary[valid] > 0).sum())
        print(f"  {label} Fallback threshold (mean+2std): {thr:.4f}")
        print(f"  {label} Changed pixels: {n_change}/{n_valid} "
              f"({100 * n_change / n_valid:.1f}%)")
        thr_tag = f"fb{thr:.4f}"

    return binary, thr_tag


def smooth(arr, valid, size=3):
    """Light median filter, re-mask invalid."""
    out = median_filter(arr, size=size).astype(np.float32)
    out[~valid] = 0
    return out


# ---------------------------------------------------------------------------
# 1. Euclidean Distance (provided baseline)
# ---------------------------------------------------------------------------

def euclidean_distance(before, after, valid):
    """Simple per-pixel Euclidean distance across bands."""
    diff = after - before
    dist = np.linalg.norm(diff, axis=0)
    dist[~valid] = 0
    return dist


# ---------------------------------------------------------------------------
# 2. Band-wise Difference (image subtraction)
# ---------------------------------------------------------------------------

def band_difference(before, after, valid):
    """
    Per-band absolute difference, averaged across bands.
    Simple and interpretable — high values = large spectral shift.
    """
    diff = np.abs(after - before)  # (B, H, W)
    mean_diff = np.mean(diff, axis=0)  # (H, W)
    mean_diff[~valid] = 0
    return mean_diff


# ---------------------------------------------------------------------------
# 3. Band-wise Ratio (image division)
# ---------------------------------------------------------------------------

def band_ratio(before, after, valid):
    """
    Per-band log-ratio, magnitude averaged across bands.

    log(after / before) is symmetric around 0 for no-change.
    Taking abs and averaging gives a single change intensity.
    Handles near-zero values by clamping the denominator.
    """
    n_bands = before.shape[0]
    log_ratios = np.zeros(before.shape[1:], dtype=np.float32)

    for b in range(n_bands):
        bef = before[b].copy()
        aft = after[b].copy()
        # Clamp to avoid log(0) and division by zero
        bef[bef < 1] = 1
        aft[aft < 1] = 1
        log_ratios += np.abs(np.log(aft / bef))

    log_ratios /= n_bands
    log_ratios[~valid] = 0
    return log_ratios


# ---------------------------------------------------------------------------
# 4. MAD — Multivariate Alteration Detection
# ---------------------------------------------------------------------------

def mad_change(before, after, valid):
    """MAD change detection via canonical correlation analysis.

    1. Extract valid pixels as (N, B) matrices for each date.
    2. Compute the joint covariance and cross-covariance.
    3. Solve the generalised eigenvalue problem to find canonical
       variates that maximise correlation for no-change pixels.
    4. MAD variates = difference of canonical projections.
    5. Chi-squared statistic over MAD variates gives a single
       change intensity per pixel.

    Returns chi-squared change intensity array (H, W), float32.
    """
    n_bands = before.shape[0]
    h, w = before.shape[1], before.shape[2]

    X = before[:, valid].T  # (N, B)
    Y = after[:, valid].T
    n = X.shape[0]

    X_mean, Y_mean = X.mean(0), Y.mean(0)
    Xc, Yc = X - X_mean, Y - Y_mean

    Sxx = (Xc.T @ Xc) / (n - 1)
    Syy = (Yc.T @ Yc) / (n - 1)
    Sxy = (Xc.T @ Yc) / (n - 1)
    Syx = Sxy.T

    reg = 1e-6 * np.eye(n_bands)
    Sxx += reg
    Syy += reg

    Sxx_inv = np.linalg.inv(Sxx)
    Syy_inv = np.linalg.inv(Syy)

    M = Sxx_inv @ Sxy @ Syy_inv @ Syx
    eigvals, eigvecs_a = np.linalg.eigh(M)

    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs_a = eigvecs_a[:, idx]

    rho = np.sqrt(np.clip(eigvals, 0, 1))
    print(f"    Canonical correlations: {np.array2string(rho, precision=4)}")

    eigvecs_b = Syy_inv @ Syx @ eigvecs_a
    for j in range(n_bands):
        norm = np.sqrt(eigvecs_b[:, j] @ Syy @ eigvecs_b[:, j])
        if norm > 1e-10:
            eigvecs_b[:, j] /= norm

    U = Xc @ eigvecs_a
    V = Yc @ eigvecs_b
    mad_vars = U - V

    mad_var = np.var(mad_vars, axis=0)
    mad_var = np.where(mad_var > 1e-10, mad_var, 1.0)

    chi2 = np.sum(mad_vars ** 2 / mad_var, axis=1)

    chi2_img = np.zeros((h, w), dtype=np.float32)
    chi2_img[valid] = chi2
    return chi2_img


# ---------------------------------------------------------------------------
# 5. Green-Red Index Differencing
# ---------------------------------------------------------------------------

def green_red_index_change(before, after, valid):
    """
    Proxy vegetation index using Green/Red ratio (B03/B04).

    Bands are stored as [B04(Red), B03(Green), B02(Blue)], so:
        index = Green / Red = band[1] / band[0]

    Compute the index for both dates and return |delta|.
    Areas where vegetation grew or was removed show large differences.
    """
    h, w = before.shape[1], before.shape[2]

    def _gr_index(img):
        red = img[0].copy()
        green = img[1].copy()
        red[red < 1] = 1  # avoid division by zero
        return green / red

    gri_before = _gr_index(before)
    gri_after = _gr_index(after)

    delta = np.abs(gri_after - gri_before)
    delta[~valid] = 0
    return delta


# ---------------------------------------------------------------------------
# 6. PCA on Stacked 6-band Cube
# ---------------------------------------------------------------------------

def pca_change(before, after, valid):
    """
    Stack both dates into a 6-band cube and run PCA.

    The first PCs capture stable scene structure (high variance, shared
    between dates).  The last PCs capture change (variance unique to one
    date).  We sum the squared scores of the last N_CHANGE PCs as the
    change intensity.

    With 3 input bands per date (6 total), we use the last 2 PCs.
    """
    n_bands = before.shape[0]
    h, w = before.shape[1], before.shape[2]
    n_change_pcs = 2  # last 2 PCs = change signal

    # Stack: (6, H, W)
    cube = np.concatenate([before, after], axis=0)

    # Extract valid pixels: (N, 6)
    X = cube[:, valid].T.astype(np.float64)
    n = X.shape[0]

    # Center
    X_mean = X.mean(axis=0)
    Xc = X - X_mean

    # Covariance
    cov = (Xc.T @ Xc) / (n - 1)

    # Eigen decomposition (ascending order)
    eigvals, eigvecs = np.linalg.eigh(cov)

    # Explained variance
    total_var = eigvals.sum()
    print(f"    PCA eigenvalues: {np.array2string(eigvals, precision=1)}")
    for i in range(len(eigvals)):
        pct = 100 * eigvals[i] / total_var
        print(f"      PC{i+1}: {pct:.1f}%")

    # Project onto LAST n_change_pcs components (lowest eigenvalues =
    # ascending order, so these are the first n_change_pcs columns)
    change_vecs = eigvecs[:, :n_change_pcs]  # (6, n_change_pcs)
    scores = Xc @ change_vecs  # (N, n_change_pcs)

    # Change intensity = sum of squared scores (like chi²)
    intensity = np.sum(scores ** 2, axis=1)

    out = np.zeros((h, w), dtype=np.float32)
    out[valid] = intensity.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Step 2: Change Detection (seam-corrected images)")
    print("=" * 60)

    for p in (STACK_BEFORE, STACK_AFTER):
        if not os.path.exists(p):
            print(f"  ERROR: {p} not found. Run step1b first.")
            sys.exit(1)

    print("\nLoading corrected stacks...")
    before, prof_b = load_stack(STACK_BEFORE)
    after, prof_a = load_stack(STACK_AFTER)
    nodata = prof_b.get("nodata")
    print(f"  Before: {before.shape}  After: {after.shape}  nodata={nodata}")

    valid = build_valid_mask(before, after, nodata)
    n_valid = int(valid.sum())
    n_total = valid.size
    print(f"  Valid pixels: {n_valid}/{n_total} ({100 * n_valid / n_total:.1f}%)")
    print(f"  Masked (seam + nodata): {n_total - n_valid}")

    ref = prof_b
    methods = {}

    # ==================================================================
    # 1. Euclidean Distance (provided baseline)
    # ==================================================================
    print("\n--- Euclidean Distance ---")
    raw_euc = euclidean_distance(before, after, valid)
    euc = smooth(normalize_to_01(raw_euc, valid), valid)
    print(f"  Range: [{euc[valid].min():.4f}, {euc[valid].max():.4f}]  "
          f"mean={euc[valid].mean():.4f}")
    euc_bin, euc_tag = binarize(euc, valid, "Euclidean",
                                METHOD_THRESHOLDS.get("euclidean"))
    methods["euclidean"] = (euc, euc_bin, euc_tag)

    # ==================================================================
    # 2. Band-wise Difference (image subtraction)
    # ==================================================================
    print("\n--- Band Difference ---")
    raw_diff = band_difference(before, after, valid)
    diff_norm = smooth(normalize_to_01(raw_diff, valid), valid)
    print(f"  Range: [{diff_norm[valid].min():.4f}, {diff_norm[valid].max():.4f}]  "
          f"mean={diff_norm[valid].mean():.4f}")
    diff_bin, diff_tag = binarize(diff_norm, valid, "Difference",
                                  METHOD_THRESHOLDS.get("difference"))
    methods["difference"] = (diff_norm, diff_bin, diff_tag)

    # ==================================================================
    # 3. Band-wise Ratio (image division)
    # ==================================================================
    print("\n--- Band Ratio (log) ---")
    raw_ratio = band_ratio(before, after, valid)
    ratio_norm = smooth(normalize_to_01(raw_ratio, valid), valid)
    print(f"  Range: [{ratio_norm[valid].min():.4f}, {ratio_norm[valid].max():.4f}]  "
          f"mean={ratio_norm[valid].mean():.4f}")
    ratio_bin, ratio_tag = binarize(ratio_norm, valid, "Ratio",
                                    METHOD_THRESHOLDS.get("ratio"))
    methods["ratio"] = (ratio_norm, ratio_bin, ratio_tag)

    # ==================================================================
    # 4. MAD (Multivariate Alteration Detection)
    # ==================================================================
    print("\n--- MAD (Multivariate Alteration Detection) ---")
    raw_mad = mad_change(before, after, valid)
    mad_norm = smooth(normalize_to_01(raw_mad, valid), valid)
    print(f"  Range: [{mad_norm[valid].min():.4f}, {mad_norm[valid].max():.4f}]  "
          f"mean={mad_norm[valid].mean():.4f}")
    mad_bin, mad_tag = binarize(mad_norm, valid, "MAD",
                                METHOD_THRESHOLDS.get("MAD"))
    methods["MAD"] = (mad_norm, mad_bin, mad_tag)

    # ==================================================================
    # 5. Green-Red Index Differencing
    # ==================================================================
    print("\n--- Green-Red Index Differencing ---")
    raw_gri = green_red_index_change(before, after, valid)
    gri_norm = smooth(normalize_to_01(raw_gri, valid), valid)
    print(f"  Range: [{gri_norm[valid].min():.4f}, {gri_norm[valid].max():.4f}]  "
          f"mean={gri_norm[valid].mean():.4f}")
    gri_bin, gri_tag = binarize(gri_norm, valid, "GreenRed",
                                METHOD_THRESHOLDS.get("green_red_index"))
    methods["green_red_index"] = (gri_norm, gri_bin, gri_tag)

    # ==================================================================
    # 6. PCA on Stacked 6-band Cube
    # ==================================================================
    print("\n--- PCA Change (last 2 PCs of 6-band stack) ---")
    raw_pca = pca_change(before, after, valid)
    pca_norm = smooth(normalize_to_01(raw_pca, valid), valid)
    print(f"  Range: [{pca_norm[valid].min():.4f}, {pca_norm[valid].max():.4f}]  "
          f"mean={pca_norm[valid].mean():.4f}")
    pca_bin, pca_tag = binarize(pca_norm, valid, "PCA",
                                METHOD_THRESHOLDS.get("PCA"))
    methods["PCA"] = (pca_norm, pca_bin, pca_tag)

    # ==================================================================
    # Write outputs
    # ==================================================================
    print("\nWriting outputs...")
    for name, (intensity, binary, thr_tag) in methods.items():
        write_raster(os.path.join(PROCESSED_DIR, f"change_{name}.tif"),
                     intensity, ref, "float32", f"{name}_change_0_to_1")
        bin_fname = f"change_{name}_binary_{thr_tag}.tif"
        write_raster(os.path.join(PROCESSED_DIR, bin_fname),
                     binary, ref, "uint8", f"{name}_binary_{thr_tag}")

    print("\nDone.  Outputs:")
    for name, (_, _, thr_tag) in methods.items():
        print(f"  change_{name}.tif / change_{name}_binary_{thr_tag}.tif")


if __name__ == "__main__":
    main()
