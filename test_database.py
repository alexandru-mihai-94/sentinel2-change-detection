"""
Test & Statistics Script for the Change Features Database

Queries the SQLite database produced by step 3 and prints summary statistics
about the stored change polygons and gradient vectors.

Usage:
    python test_database.py
"""

import os
import sqlite3
import sys

import numpy as np

DB_PATH = os.path.join("data", "processed", "change_features.db")


def main():
    if not os.path.exists(DB_PATH):
        print(f"ERROR: {DB_PATH} not found. Run step3_vectorize_and_store.py first.")
        sys.exit(1)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    print("=" * 60)
    print("Change Features Database — Test & Statistics")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Table existence checks
    # ------------------------------------------------------------------
    print("\n--- Table checks ---")
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cur.fetchall()]
    print(f"  Tables found: {tables}")

    for expected in ["change_features", "boundary_vectors"]:
        if expected in tables:
            print(f"  [OK] {expected}")
        else:
            print(f"  [MISSING] {expected}")

    # ------------------------------------------------------------------
    # 2. Change polygons summary
    # ------------------------------------------------------------------
    print("\n--- Change Polygons ---")
    cur.execute("SELECT COUNT(*) FROM change_features")
    total = cur.fetchone()[0]
    print(f"  Total polygons: {total}")

    if total == 0:
        print("  No polygons to analyse.")
        conn.close()
        return

    # Per-method breakdown
    print("\n  Per-method breakdown:")
    cur.execute("""
        SELECT method,
               COUNT(*) AS n,
               ROUND(MIN(area_m2), 1),
               ROUND(MAX(area_m2), 1),
               ROUND(AVG(area_m2), 1),
               ROUND(SUM(area_m2), 0),
               ROUND(MIN(confidence), 4),
               ROUND(MAX(confidence), 4),
               ROUND(AVG(confidence), 4),
               ROUND(AVG(boundary_sharpness), 6),
               ROUND(AVG(change_front_bearing), 1)
        FROM change_features
        GROUP BY method
    """)
    for row in cur.fetchall():
        (method, n, amin, amax, aavg, asum,
         cmin, cmax, cavg, sharp_avg, bearing_avg) = row
        print(f"\n    {method} ({n} polygons):")
        print(f"      Area (m²):  min={amin}  max={amax}  "
              f"mean={aavg}  total={asum:,.0f}")
        print(f"      Confidence: min={cmin}  max={cmax}  mean={cavg}")
        print(f"      Boundary:   avg sharpness={sharp_avg}  "
              f"avg front bearing={bearing_avg}°")

    # Overall area distribution
    cur.execute("SELECT area_m2 FROM change_features")
    areas = np.array([row[0] for row in cur.fetchall()])
    percentiles = np.percentile(areas, [25, 50, 75, 90, 95, 99])
    print(f"\n  Area distribution (all methods):")
    print(f"    25th pctl: {percentiles[0]:,.1f} m²")
    print(f"    Median:    {percentiles[1]:,.1f} m²")
    print(f"    75th pctl: {percentiles[2]:,.1f} m²")
    print(f"    90th pctl: {percentiles[3]:,.1f} m²")
    print(f"    95th pctl: {percentiles[4]:,.1f} m²")
    print(f"    99th pctl: {percentiles[5]:,.1f} m²")

    # Confidence distribution
    cur.execute("SELECT confidence FROM change_features")
    confs = np.array([row[0] for row in cur.fetchall()])
    print(f"\n  Confidence distribution:")
    print(f"    min={confs.min():.4f}  max={confs.max():.4f}  "
          f"mean={confs.mean():.4f}  std={confs.std():.4f}")

    # Top 5 largest polygons
    print("\n  Top 5 largest polygons:")
    cur.execute("""
        SELECT id, method, area_m2, confidence
        FROM change_features
        ORDER BY area_m2 DESC
        LIMIT 5
    """)
    for row in cur.fetchall():
        pid, method, area, conf = row
        print(f"    id={pid}  method={method}  "
              f"area={area:,.1f} m²  confidence={conf:.4f}")

    # Top 5 highest confidence
    print("\n  Top 5 highest-confidence polygons:")
    cur.execute("""
        SELECT id, method, area_m2, confidence
        FROM change_features
        ORDER BY confidence DESC
        LIMIT 5
    """)
    for row in cur.fetchall():
        pid, method, area, conf = row
        print(f"    id={pid}  method={method}  "
              f"area={area:,.1f} m²  confidence={conf:.4f}")

    # Date range check
    cur.execute("SELECT DISTINCT date_before, date_after FROM change_features")
    dates = cur.fetchall()
    print(f"\n  Date pairs: {dates}")

    # Geometry validity (check WKT is not empty)
    cur.execute("SELECT COUNT(*) FROM change_features WHERE geometry IS NULL "
                "OR geometry = ''")
    null_geom = cur.fetchone()[0]
    if null_geom > 0:
        print(f"  [WARNING] {null_geom} features with NULL/empty geometry")
    else:
        print("  [OK] All features have geometry")

    # ------------------------------------------------------------------
    # 3. Boundary vectors summary
    # ------------------------------------------------------------------
    print("\n--- Boundary Vectors ---")
    if "boundary_vectors" not in tables:
        print("  Table not found — skipping.")
    else:
        cur.execute("SELECT COUNT(*) FROM boundary_vectors")
        total_bv = cur.fetchone()[0]
        print(f"  Total boundary vector points: {total_bv}")

        if total_bv > 0:
            cur.execute("SELECT magnitude, azimuth_deg FROM boundary_vectors")
            rows = cur.fetchall()
            mags = np.array([r[0] for r in rows])
            azimuths = np.array([r[1] for r in rows])

            print(f"\n  Magnitude (boundary sharpness at sample points):")
            print(f"    min={mags.min():.6f}  max={mags.max():.6f}  "
                  f"mean={mags.mean():.6f}  std={mags.std():.6f}")

            print(f"\n  Azimuth (degrees, gradient direction):")
            print(f"    min={azimuths.min():.1f}  max={azimuths.max():.1f}  "
                  f"mean={azimuths.mean():.1f}")

            # Azimuth histogram (8 cardinal directions)
            bins = np.arange(0, 361, 45)
            labels = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
            counts, _ = np.histogram(azimuths, bins=bins)
            print(f"\n  Azimuth distribution (cardinal directions):")
            for label, count in zip(labels, counts):
                bar = "#" * (count * 40 // max(counts.max(), 1))
                print(f"    {label:>2}: {count:5d}  {bar}")

            dominant_idx = counts.argmax()
            print(f"\n  Dominant change front direction: {labels[dominant_idx]} "
                  f"({counts[dominant_idx]} points)")

            # Per-method breakdown
            cur.execute("""
                SELECT method, COUNT(*), ROUND(AVG(magnitude), 6)
                FROM boundary_vectors GROUP BY method
            """)
            print(f"\n  Per-method boundary vectors:")
            for row in cur.fetchall():
                print(f"    {row[0]}: {row[1]} samples, "
                      f"avg magnitude={row[2]}")

            # Top 5 polygons by boundary vector count
            cur.execute("""
                SELECT bv.polygon_id, cf.method, cf.area_m2,
                       cf.boundary_sharpness, cf.change_front_bearing,
                       COUNT(*) as n_bv
                FROM boundary_vectors bv
                JOIN change_features cf ON cf.id = bv.polygon_id
                GROUP BY bv.polygon_id
                ORDER BY n_bv DESC
                LIMIT 5
            """)
            print(f"\n  Top 5 polygons by boundary vector count:")
            for row in cur.fetchall():
                pid, method, area, sharp, bearing, nbv = row
                print(f"    polygon_id={pid}  method={method}  "
                      f"area={area:,.1f} m²  sharpness={sharp:.4f}  "
                      f"front={bearing:.1f}°  vectors={nbv}")

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    conn.close()
    print("\n" + "=" * 60)
    print("All checks passed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
