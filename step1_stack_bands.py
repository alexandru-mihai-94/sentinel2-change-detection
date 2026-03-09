"""
Step 1 — Data Preparation
Load Sentinel-2 Bands 2 (Blue), 3 (Green), 4 (Red) for both dates,
verify consistency, run quality checks, and stack into multi-band GeoTIFFs.

Outputs:
    data/processed/sentinel2_20230812_stack.tif   (raw uint16, for analysis)
    data/processed/sentinel2_20230902_stack.tif
    data/processed/sentinel2_20230812_rgb.tif     (uint8 true-color preview)
    data/processed/sentinel2_20230902_rgb.tif
"""

import json
import os
import sys

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom

DATA_DIR = "data"
AOI_PATH = "aoi.geojson"
OUT_DIR = "data/processed"
DATES = ["20230812", "20230902"]
# RGB order for true-color display (Red, Green, Blue)
BANDS = ["B04", "B03", "B02"]
BAND_NAMES = {"B02": "Blue", "B03": "Green", "B04": "Red"}


def collect_metadata(band_paths):
    """Read metadata from each band file."""
    meta = []
    for path in band_paths:
        with rasterio.open(path) as src:
            meta.append({
                "path": path,
                "crs": src.crs,
                "transform": src.transform,
                "width": src.width,
                "height": src.height,
                "dtype": src.dtypes[0],
                "nodata": src.nodata,
            })
    return meta


def check_consistency(meta_list, label):
    """Assert CRS, transform, and dimensions match across a list of band metadata."""
    ref = meta_list[0]
    for m in meta_list[1:]:
        for key in ("crs", "transform", "width", "height"):
            if ref[key] != m[key]:
                print(f"  ERROR: {key} mismatch in {label}: "
                      f"{ref['path']}={ref[key]} vs {m['path']}={m[key]}")
                sys.exit(1)
    print(f"  [{label}] CRS={ref['crs']}, size={ref['width']}x{ref['height']}, "
          f"dtype={ref['dtype']}, nodata={ref['nodata']}")
    return ref


def check_band_quality(data, band_id, nodata):
    """Run quality checks on a single band array. Returns a dict of stats."""
    total = data.size
    nan_count = int(np.count_nonzero(np.isnan(data.astype(np.float32))))
    nodata_count = int(np.count_nonzero(data == nodata)) if nodata is not None else 0
    valid_count = total - nodata_count
    vmin, vmax = int(data.min()), int(data.max())
    # Compute mean only over valid pixels
    if valid_count > 0 and nodata is not None:
        valid_mask = data != int(nodata)
        mean_val = float(data[valid_mask].mean())
        std_val = float(data[valid_mask].std())
    else:
        mean_val = float(data.mean())
        std_val = float(data.std())

    name = BAND_NAMES.get(band_id, band_id)
    print(f"    {band_id} ({name}): min={vmin}  max={vmax}  mean={mean_val:.1f}  "
          f"std={std_val:.1f}  nodata={nodata_count}/{total} ({100*nodata_count/total:.2f}%)")

    warnings = []
    if nan_count > 0:
        warnings.append(f"NaN values found: {nan_count}")
    if nodata_count == total:
        warnings.append("entire band is nodata")
    if vmin == vmax:
        warnings.append(f"constant band (all pixels = {vmin})")
    if vmax > 10000:
        warnings.append("max > 10000 — verify reflectance scaling")

    for w in warnings:
        print(f"      WARNING: {w}")

    return {"nan": nan_count, "nodata": nodata_count, "min": vmin, "max": vmax,
            "mean": mean_val, "std": std_val, "warnings": warnings}


def load_aoi_mask(raster_path):
    """Rasterize the AOI polygon to a boolean mask aligned with the raster grid.

    Reads aoi.geojson (EPSG:4326), reprojects the geometry to the raster CRS,
    and returns a mask where True = inside AOI.
    """
    with open(AOI_PATH) as f:
        aoi = json.load(f)
    geom_4326 = aoi["features"][0]["geometry"]

    with rasterio.open(raster_path) as src:
        dst_crs = src.crs
        transform = src.transform
        shape = (src.height, src.width)

    geom_native = transform_geom("EPSG:4326", dst_crs, geom_4326)

    # geometry_mask returns True where pixels are OUTSIDE the geometry
    outside = geometry_mask([geom_native], out_shape=shape, transform=transform)
    inside = ~outside

    n_in = int(inside.sum())
    print(f"  AOI mask: {n_in}/{inside.size} pixels inside "
          f"({100 * n_in / inside.size:.1f}%)")
    return inside


def stack_and_save(date):
    """Stack bands for one date, run quality checks, and write stacked GeoTIFF."""
    band_paths = [os.path.join(DATA_DIR, f"sentinel2_{date}", f"{b}.tif") for b in BANDS]

    # Verify files exist
    for p in band_paths:
        if not os.path.exists(p):
            print(f"  ERROR: file not found: {p}")
            sys.exit(1)

    # Consistency check within this date
    meta = collect_metadata(band_paths)
    ref = check_consistency(meta, f"date {date}")

    # Read bands and run quality checks
    arrays = []
    print(f"  Quality checks:")
    for band_id, path in zip(BANDS, band_paths):
        with rasterio.open(path) as src:
            data = src.read(1)
        check_band_quality(data, band_id, ref["nodata"])
        arrays.append(data)

    stack = np.stack(arrays, axis=0)  # (3, H, W)

    # Apply AOI mask — set pixels outside AOI to nodata
    aoi_mask = load_aoi_mask(band_paths[0])
    nodata_val = int(ref["nodata"]) if ref["nodata"] is not None else 0
    for i in range(stack.shape[0]):
        stack[i][~aoi_mask] = nodata_val
    print(f"  Applied AOI mask (pixels outside AOI set to {nodata_val})")

    # Cross-band nodata check: pixels where ANY band is nodata
    if ref["nodata"] is not None:
        any_nodata = np.any(stack == int(ref["nodata"]), axis=0)
        n = int(any_nodata.sum())
        print(f"  Pixels with nodata in >=1 band: {n} ({100*n/any_nodata.size:.2f}%)")

    # Write stacked GeoTIFF
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"sentinel2_{date}_stack.tif")

    with rasterio.open(band_paths[0]) as src:
        profile = src.profile.copy()

    profile.update(count=len(BANDS), compress="lzw", photometric="rgb")
    with rasterio.open(out_path, "w", **profile) as dst:
        for i, band_id in enumerate(BANDS, start=1):
            dst.write(stack[i - 1], i)
            dst.set_band_description(i, f"{band_id} ({BAND_NAMES[band_id]})")

    print(f"  Written: {out_path}  shape={stack.shape}")

    # Write a uint8 true-color RGB preview with percentile stretch
    rgb_path = os.path.join(OUT_DIR, f"sentinel2_{date}_rgb.tif")
    rgb_uint8 = np.zeros((len(BANDS), ref["height"], ref["width"]), dtype=np.uint8)
    for i in range(len(BANDS)):
        band_data = stack[i].astype(np.float32)
        # Mask nodata for percentile computation
        if ref["nodata"] is not None:
            valid = band_data[band_data != ref["nodata"]]
        else:
            valid = band_data.ravel()
        if valid.size > 0:
            p2, p98 = np.percentile(valid, [2, 98])
        else:
            p2, p98 = 0, 1
        # Clip to [p2, p98] and scale to 0-255
        clipped = np.clip(band_data, p2, p98)
        if p98 > p2:
            scaled = (clipped - p2) / (p98 - p2) * 255
        else:
            scaled = np.zeros_like(clipped)
        rgb_uint8[i] = scaled.astype(np.uint8)

    rgb_profile = profile.copy()
    rgb_profile.update(dtype="uint8", nodata=None)
    with rasterio.open(rgb_path, "w", **rgb_profile) as dst:
        for i, band_id in enumerate(BANDS, start=1):
            dst.write(rgb_uint8[i - 1], i)
            dst.set_band_description(i, f"{band_id} ({BAND_NAMES[band_id]})")

    print(f"  Written: {rgb_path}  (uint8 true-color preview, 2-98% stretch)")
    return out_path, ref


def verify_output(path):
    """Re-read the written file and confirm band count and shapes."""
    with rasterio.open(path) as src:
        assert src.count == len(BANDS), f"Expected {len(BANDS)} bands, got {src.count}"
        for i in range(1, src.count + 1):
            data = src.read(i)
            assert data.shape == (src.height, src.width)
        print(f"  Verified: {os.path.basename(path)} — "
              f"{src.count} bands, {src.width}x{src.height}, CRS={src.crs}")


def main():
    print("=" * 60)
    print("Step 1: Sentinel-2 Band Stacking & Quality Checks")
    print("=" * 60)

    outputs = []
    all_meta = []

    for date in DATES:
        print(f"\n--- Date: {date} ---")
        out_path, ref = stack_and_save(date)
        verify_output(out_path)
        outputs.append(out_path)
        all_meta.append(ref)

    # Cross-date consistency check
    print(f"\n--- Cross-date consistency ---")
    ref = all_meta[0]
    for i, m in enumerate(all_meta[1:], start=1):
        for key in ("crs", "transform", "width", "height"):
            if ref[key] != m[key]:
                print(f"  WARNING: {key} differs between {DATES[0]} and {DATES[i]}")
            else:
                print(f"  {key}: OK")

    print(f"\nOutputs:")
    for p in outputs:
        print(f"  {p}")
    print("\nDone.")


if __name__ == "__main__":
    main()
