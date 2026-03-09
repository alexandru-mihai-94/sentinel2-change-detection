"""
Step 3 — Change Feature Extraction and Storage

Reads ALL binary change maps and intensity maps produced by step 2,
converts detected change areas into vector polygons, computes per-polygon
attributes, and stores everything in a SpatiaLite database + GeoPackage.


Pipeline:
  1. For each method: load binary + intensity, vectorize, compute attributes
     and per-polygon boundary gradients.
  2. Reproject to EPSG:4326.
  3. Insert into SpatiaLite database + GeoPackage.

Outputs:
    data/processed/change_features.gpkg   GeoPackage (polygons + boundary pts)
    data/processed/change_features.db     SQLite/SpatiaLite database
"""

import json
import os
import sqlite3
import sys

import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_geom
from scipy.ndimage import binary_erosion
from shapely.geometry import shape, mapping, Point

PROCESSED_DIR = "data/processed"
AOI_PATH = "aoi.geojson"

# All methods from step 2 — each must have change_{name}.tif and
# change_{name}_binary.tif (or change_{name}_clean.tif from step 2b)
METHODS = [
    "euclidean",
    "difference",
    "ratio",
    "MAD",
    "green_red_index",
    "PCA",
]

# Prefer cleaned binary maps from step 2b if they exist
PREFER_CLEAN = True

DATE_BEFORE = "2023-08-12"
DATE_AFTER = "2023-09-02"

# Minimum polygon area in m² (filters out tiny noise patches)
MIN_AREA_M2 = 1000  # 5 pixels at 10 m resolution

DB_PATH = os.path.join(PROCESSED_DIR, "change_features.db")
GPKG_PATH = os.path.join(PROCESSED_DIR, "change_features.gpkg")


def _binary_path(method):
    """Return the binary map path, preferring the cleaned version.
    Supports both old (no tag) and new (threshold-tagged) filenames."""
    import glob as _glob

    if PREFER_CLEAN:
        candidates = _glob.glob(
            os.path.join(PROCESSED_DIR, f"change_{method}_clean*.tif"))
        if candidates:
            return max(candidates, key=os.path.getmtime)

    candidates = _glob.glob(
        os.path.join(PROCESSED_DIR, f"change_{method}_binary*.tif"))
    if candidates:
        return max(candidates, key=os.path.getmtime)

    # Fallback to exact old name (will fail gracefully downstream)
    return os.path.join(PROCESSED_DIR, f"change_{method}_binary.tif")


def _intensity_path(method):
    return os.path.join(PROCESSED_DIR, f"change_{method}.tif")


# ---------------------------------------------------------------------------
# Vectorization
# ---------------------------------------------------------------------------

BOUNDARY_SAMPLE_STEP = 5   # sample every Nth boundary pixel per polygon


def _circular_mean_deg(angles_deg, weights=None):
    """Weighted circular mean of angles in degrees → [0, 360)."""
    rads = np.radians(angles_deg)
    if weights is None:
        weights = np.ones_like(rads)
    sx = np.sum(weights * np.sin(rads))
    cx = np.sum(weights * np.cos(rads))
    return float(np.degrees(np.arctan2(sx, cx)) % 360)


def vectorize_changes(binary_path, intensity_path, method_name):
    """Convert a binary change raster to polygons with attributes and
    per-polygon boundary gradient vectors.

    Per boundary sample:
      magnitude   — gradient strength (how rapidly intensity changes)
      azimuth_deg — compass direction the gradient points (0=N, 90=E, …)

    Per polygon aggregates:
      boundary_sharpness   — mean gradient magnitude along the boundary;
                             high = crisp, well-defined edge
      change_front_bearing — circular-mean azimuth of boundary gradients
                             weighted by magnitude; indicates the dominant
                             compass direction the change front faces
    """
    with rasterio.open(binary_path) as src:
        binary = src.read(1)
        raster_transform = src.transform
        raster_crs = src.crs
        h, w = binary.shape

    with rasterio.open(intensity_path) as src:
        intensity = src.read(1).astype(np.float32)

    # Intensity gradient (pixel space)
    dy, dx = np.gradient(intensity)

    # Inner boundary: foreground pixels that touch background
    binary_bool = binary > 0
    inner_boundary = binary_bool & ~binary_erosion(binary_bool)

    features = []
    boundary_vectors = []

    for geom_geojson, value in shapes(binary, transform=raster_transform):
        if value == 0:
            continue

        poly = shape(geom_geojson)
        area = poly.area

        if area < MIN_AREA_M2:
            continue

        minr, minc, maxr, maxc = _bbox_pixel_coords(
            poly.bounds, raster_transform)
        maxr = min(maxr, h)
        maxc = min(maxc, w)

        mask_window = _rasterize_poly_window(
            poly, raster_transform, minr, minc, maxr, maxc)
        intensity_window = intensity[minr:maxr, minc:maxc]
        valid_px = mask_window & (intensity_window > 0)
        if valid_px.any():
            confidence = float(intensity_window[valid_px].mean())
        else:
            confidence = 0.0

        # --- Boundary gradient analysis for this polygon ---
        bnd_window = inner_boundary[minr:maxr, minc:maxc] & mask_window
        bnd_rows_l, bnd_cols_l = np.where(bnd_window)

        feat_idx = len(features)
        sample_mags = []
        sample_azimuths = []
        step = max(1, BOUNDARY_SAMPLE_STEP)
        sample_idx = np.arange(0, len(bnd_rows_l), step)

        for si in sample_idx:
            lr, lc = int(bnd_rows_l[si]), int(bnd_cols_l[si])
            gr, gc = lr + minr, lc + minc

            gx = float(dx[gr, gc])
            gy = float(dy[gr, gc])
            mag = np.sqrt(gx ** 2 + gy ** 2)
            if mag < 1e-6:
                continue

            az = float(np.degrees(np.arctan2(gx, -gy)) % 360)
            x, y = raster_transform * (gc + 0.5, gr + 0.5)
            pt_4326 = transform_geom(raster_crs, "EPSG:4326", {
                "type": "Point", "coordinates": [x, y]
            })

            sample_mags.append(mag)
            sample_azimuths.append(az)
            boundary_vectors.append({
                "feat_idx": feat_idx,
                "method": method_name,
                "lon": pt_4326["coordinates"][0],
                "lat": pt_4326["coordinates"][1],
                "magnitude": round(mag, 6),
                "azimuth_deg": round(az, 1),
            })

        if sample_mags:
            mags_arr = np.array(sample_mags)
            az_arr = np.array(sample_azimuths)
            boundary_sharpness = round(float(mags_arr.mean()), 6)
            change_front_bearing = round(
                _circular_mean_deg(az_arr, weights=mags_arr), 1)
        else:
            boundary_sharpness = 0.0
            change_front_bearing = 0.0

        geom_4326_json = transform_geom(raster_crs, "EPSG:4326", mapping(poly))
        poly_4326 = shape(geom_4326_json)

        features.append({
            "geometry_native": poly,
            "geometry_4326": poly_4326,
            "area_m2": round(area, 1),
            "confidence": round(confidence, 4),
            "method": method_name,
            "boundary_sharpness": boundary_sharpness,
            "change_front_bearing": change_front_bearing,
        })

    src_label = "(clean)" if "clean" in binary_path else "(raw)"
    print(f"  {method_name} {src_label}: {len(features)} polygons "
          f"(min area {MIN_AREA_M2} m²), "
          f"{len(boundary_vectors)} boundary samples")
    return features, boundary_vectors


def _bbox_pixel_coords(bounds, transform):
    minx, miny, maxx, maxy = bounds
    inv = ~transform
    c1, r1 = inv * (minx, maxy)
    c2, r2 = inv * (maxx, miny)
    minr = max(int(np.floor(r1)), 0)
    maxr = int(np.ceil(r2))
    minc = max(int(np.floor(c1)), 0)
    maxc = int(np.ceil(c2))
    return minr, minc, maxr, maxc


def _rasterize_poly_window(poly, transform, minr, minc, maxr, maxc):
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    wx = transform.c + minc * transform.a
    wy = transform.f + minr * transform.e
    win_transform = Affine(transform.a, transform.b, wx,
                           transform.d, transform.e, wy)
    h = maxr - minr
    w = maxc - minc
    if h <= 0 or w <= 0:
        return np.zeros((max(h, 1), max(w, 1)), dtype=bool)

    mask = rasterize(
        [(mapping(poly), 1)],
        out_shape=(h, w),
        transform=win_transform,
        fill=0,
        dtype=np.uint8,
    )
    return mask.astype(bool)




# ---------------------------------------------------------------------------
# GeoPackage output
# ---------------------------------------------------------------------------

def save_geopackage(features, boundary_vectors, path):
    import fiona
    from fiona.crs import CRS

    crs_4326 = CRS.from_epsg(4326)

    poly_schema = {
        "geometry": "Polygon",
        "properties": {
            "id": "int",
            "date_before": "str",
            "date_after": "str",
            "area_m2": "float",
            "confidence": "float",
            "method": "str",
            "boundary_sharpness": "float",
            "change_front_bearing": "float",
        },
    }
    with fiona.open(path, "w", driver="GPKG",
                    crs=crs_4326, schema=poly_schema,
                    layer="change_features") as dst:
        for i, f in enumerate(features, start=1):
            dst.write({
                "geometry": mapping(f["geometry_4326"]),
                "properties": {
                    "id": i,
                    "date_before": DATE_BEFORE,
                    "date_after": DATE_AFTER,
                    "area_m2": f["area_m2"],
                    "confidence": f["confidence"],
                    "method": f["method"],
                    "boundary_sharpness": f["boundary_sharpness"],
                    "change_front_bearing": f["change_front_bearing"],
                },
            })
    print(f"  Polygons layer: {len(features)} features")

    bv_schema = {
        "geometry": "Point",
        "properties": {
            "id": "int",
            "polygon_id": "int",
            "method": "str",
            "magnitude": "float",
            "azimuth_deg": "float",
        },
    }
    with fiona.open(path, "w", driver="GPKG",
                    crs=crs_4326, schema=bv_schema,
                    layer="boundary_vectors") as dst:
        for i, bv in enumerate(boundary_vectors, start=1):
            dst.write({
                "geometry": {"type": "Point",
                             "coordinates": [bv["lon"], bv["lat"]]},
                "properties": {
                    "id": i,
                    "polygon_id": bv["polygon_id"],
                    "method": bv["method"],
                    "magnitude": bv["magnitude"],
                    "azimuth_deg": bv["azimuth_deg"],
                },
            })
    print(f"  Boundary vectors layer: {len(boundary_vectors)} points")
    print(f"  Written: {path}")


# ---------------------------------------------------------------------------
# SpatiaLite database
# ---------------------------------------------------------------------------

def save_spatialite(features, boundary_vectors, path):
    if os.path.exists(path):
        os.remove(path)

    conn = sqlite3.connect(path)
    conn.enable_load_extension(True)

    spatialite = False
    for ext_name in ["mod_spatialite", "libspatialite"]:
        try:
            conn.load_extension(ext_name)
            spatialite = True
            break
        except Exception:
            continue

    cur = conn.cursor()

    if spatialite:
        print("  SpatiaLite extension loaded.")
        cur.execute("SELECT InitSpatialMetadata(1);")

        cur.execute("""
            CREATE TABLE change_features (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                date_before          TEXT NOT NULL,
                date_after           TEXT NOT NULL,
                area_m2              REAL NOT NULL,
                confidence           REAL NOT NULL,
                method               TEXT NOT NULL,
                boundary_sharpness   REAL NOT NULL,
                change_front_bearing REAL NOT NULL
            );
        """)
        cur.execute("""
            SELECT AddGeometryColumn('change_features', 'geometry',
                                     4326, 'POLYGON', 'XY');
        """)
        for f in features:
            wkt = f["geometry_4326"].wkt
            cur.execute("""
                INSERT INTO change_features
                    (date_before, date_after, area_m2, confidence, method,
                     boundary_sharpness, change_front_bearing, geometry)
                VALUES (?, ?, ?, ?, ?, ?, ?, GeomFromText(?, 4326));
            """, (DATE_BEFORE, DATE_AFTER, f["area_m2"], f["confidence"],
                  f["method"], f["boundary_sharpness"],
                  f["change_front_bearing"], wkt))
        cur.execute("""
            SELECT CreateSpatialIndex('change_features', 'geometry');
        """)

        cur.execute("""
            CREATE TABLE boundary_vectors (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                polygon_id  INTEGER NOT NULL REFERENCES change_features(id),
                method      TEXT NOT NULL,
                magnitude   REAL NOT NULL,
                azimuth_deg REAL NOT NULL
            );
        """)
        cur.execute("""
            SELECT AddGeometryColumn('boundary_vectors', 'geometry',
                                     4326, 'POINT', 'XY');
        """)
        for bv in boundary_vectors:
            wkt = f"POINT({bv['lon']} {bv['lat']})"
            cur.execute("""
                INSERT INTO boundary_vectors
                    (polygon_id, method, magnitude, azimuth_deg, geometry)
                VALUES (?, ?, ?, ?, GeomFromText(?, 4326));
            """, (bv["polygon_id"], bv["method"], bv["magnitude"],
                  bv["azimuth_deg"], wkt))
        cur.execute("""
            SELECT CreateSpatialIndex('boundary_vectors', 'geometry');
        """)
    else:
        print("  SpatiaLite not available — using plain SQLite with WKT.")

        cur.execute("""
            CREATE TABLE change_features (
                id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                date_before          TEXT NOT NULL,
                date_after           TEXT NOT NULL,
                area_m2              REAL NOT NULL,
                confidence           REAL NOT NULL,
                method               TEXT NOT NULL,
                boundary_sharpness   REAL NOT NULL,
                change_front_bearing REAL NOT NULL,
                geometry             TEXT NOT NULL
            );
        """)
        for f in features:
            wkt = f["geometry_4326"].wkt
            cur.execute("""
                INSERT INTO change_features
                    (date_before, date_after, area_m2, confidence, method,
                     boundary_sharpness, change_front_bearing, geometry)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (DATE_BEFORE, DATE_AFTER, f["area_m2"], f["confidence"],
                  f["method"], f["boundary_sharpness"],
                  f["change_front_bearing"], wkt))

        cur.execute("""
            CREATE TABLE boundary_vectors (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                polygon_id  INTEGER NOT NULL REFERENCES change_features(id),
                method      TEXT NOT NULL,
                magnitude   REAL NOT NULL,
                azimuth_deg REAL NOT NULL,
                geometry    TEXT NOT NULL
            );
        """)
        for bv in boundary_vectors:
            wkt = f"POINT({bv['lon']} {bv['lat']})"
            cur.execute("""
                INSERT INTO boundary_vectors
                    (polygon_id, method, magnitude, azimuth_deg, geometry)
                VALUES (?, ?, ?, ?, ?);
            """, (bv["polygon_id"], bv["method"], bv["magnitude"],
                  bv["azimuth_deg"], wkt))

    conn.commit()

    cur.execute("SELECT COUNT(*) FROM change_features")
    total_poly = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM boundary_vectors")
    total_bv = cur.fetchone()[0]
    cur.execute("SELECT method, COUNT(*), ROUND(SUM(area_m2), 0), "
                "ROUND(AVG(boundary_sharpness), 4) "
                "FROM change_features GROUP BY method")
    print(f"  Database: {path}")
    print(f"    Polygons: {total_poly}")
    for row in cur.fetchall():
        print(f"      {row[0]}: {row[1]} polygons, {row[2]:,.0f} m² total, "
              f"avg sharpness={row[3]}")
    print(f"    Boundary vectors: {total_bv}")

    conn.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Step 3: Vectorize Changes & Store in Database")
    print("=" * 60)

    # Vectorize each available method
    all_features = []
    all_boundary_vectors = []

    for method in METHODS:
        bp = _binary_path(method)
        ip = _intensity_path(method)

        if not os.path.exists(bp):
            print(f"\n  Skipping {method} — {os.path.basename(bp)} not found")
            continue
        if not os.path.exists(ip):
            print(f"\n  Skipping {method} — {os.path.basename(ip)} not found")
            continue

        print(f"\n--- Vectorizing: {method} ---")
        feats, bvecs = vectorize_changes(bp, ip, method)

        # Assign polygon_id (1-indexed, offset by existing features)
        offset = len(all_features)
        for bv in bvecs:
            bv["polygon_id"] = bv["feat_idx"] + offset + 1

        all_features.extend(feats)
        all_boundary_vectors.extend(bvecs)

    if not all_features:
        print("\n  WARNING: No change polygons found. Check binary maps.")
        sys.exit(0)

    total_area = sum(f["area_m2"] for f in all_features)
    print(f"\n  Total: {len(all_features)} polygons across all methods, "
          f"{total_area:,.0f} m²")
    print(f"  Total boundary samples: {len(all_boundary_vectors)}")

    # Save GeoPackage
    print("\n--- Saving GeoPackage ---")
    try:
        save_geopackage(all_features, all_boundary_vectors, GPKG_PATH)
    except ImportError:
        print("  fiona not installed — skipping GeoPackage.")

    # Save database
    print("\n--- Saving database ---")
    save_spatialite(all_features, all_boundary_vectors, DB_PATH)

    print("\nDone.")


if __name__ == "__main__":
    main()
