"""
Step 5 — Statistical Analysis of Change Detection Results

Focused on three methods:
  - difference & MAD   → structural / man-made change
  - green_red_index    → vegetation change

Outputs (results/):
    analysis_method_comparison.png       Box plots: area, confidence, sharpness
    analysis_bearing_rose.png            Polar histogram of change-front bearings
    analysis_inter_method_agreement.png  Jaccard heatmap of spatial overlap
    analysis_summary_table.png           Per-method summary statistics
"""

import os
import sqlite3
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely import wkt as shapely_wkt
from shapely.ops import unary_union

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results"
DB_PATH = os.path.join(PROCESSED_DIR, "change_features.db")

SELECTED_METHODS = ["difference", "MAD", "green_red_index"]

METHOD_LABELS = {
    "difference":      "Difference",
    "MAD":             "MAD",
    "green_red_index": "Green-Red Index",
}

METHOD_COLORS = {
    "difference":      "#e6194b",
    "MAD":             "#9933ff",
    "green_red_index": "#42d4f4",
}

METHOD_CATEGORY = {
    "difference":      "structural",
    "MAD":             "structural",
    "green_red_index": "vegetation",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(methods=None):
    conn = sqlite3.connect(DB_PATH)
    conn.enable_load_extension(True)
    spatialite = False
    for ext in ["mod_spatialite", "libspatialite"]:
        try:
            conn.load_extension(ext)
            spatialite = True
            break
        except Exception:
            continue

    cur = conn.cursor()
    geom_expr = "AsText(geometry)" if spatialite else "geometry"

    if methods:
        placeholders = ",".join("?" for _ in methods)
        where = f"WHERE method IN ({placeholders})"
        params = list(methods)
    else:
        where = ""
        params = []

    cur.execute(f"""
        SELECT id, method, area_m2, confidence,
               boundary_sharpness, change_front_bearing, {geom_expr}
        FROM change_features {where}
    """, params)
    rows = cur.fetchall()

    cur.execute(f"SELECT polygon_id, method, magnitude, azimuth_deg "
                f"FROM boundary_vectors {where}", params)
    bv_rows = cur.fetchall()

    conn.close()

    polys = []
    for r in rows:
        geom = None
        if r[6] and not isinstance(r[6], bytes):
            try:
                geom = shapely_wkt.loads(r[6])
            except Exception:
                pass
        polys.append({
            "id": r[0], "method": r[1], "area_m2": r[2],
            "confidence": r[3], "sharpness": r[4],
            "bearing": r[5], "geometry": geom,
        })

    bvecs = []
    for r in bv_rows:
        bvecs.append({
            "polygon_id": r[0], "method": r[1],
            "magnitude": r[2], "azimuth_deg": r[3],
        })

    return polys, bvecs


def _color(method):
    return METHOD_COLORS.get(method, "#888888")


def _label(method):
    return METHOD_LABELS.get(method, method)


# ---------------------------------------------------------------------------
# Figure 1: Method comparison box plots
# ---------------------------------------------------------------------------

def plot_method_comparison(polys, out):
    methods = sorted(set(p["method"] for p in polys))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    metrics = [
        ("area_m2", "Area (m²)", True),
        ("confidence", "Confidence", False),
        ("sharpness", "Boundary sharpness", True),
    ]

    for ax, (key, ylabel, use_log) in zip(axes, metrics):
        data, labels, colors = [], [], []
        for m in methods:
            vals = [p[key] for p in polys if p["method"] == m]
            data.append(vals)
            labels.append(_label(m))
            colors.append(_color(m))

        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True,
                        showfliers=False)
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.6)
        if use_log:
            ax.set_yscale("log")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)

        if key == "confidence":
            ax.axhline(0.75, color="grey", linestyle="--", linewidth=0.8,
                        alpha=0.6)
            for i, (m, vals_list) in enumerate(zip(methods, data)):
                n_above = sum(1 for v in vals_list if v >= 0.75)
                pct = 100 * n_above / len(vals_list) if vals_list else 0
                ax.text(i + 1, 0.76, f"{pct:.0f}%", ha="center",
                        fontsize=7, color="grey")

    fig.suptitle("Method Comparison — Difference & MAD (structural) vs "
                 "Green-Red Index (vegetation)",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Written: {out}")


# ---------------------------------------------------------------------------
# Figure 2: Bearing rose diagram (per-method only)
# ---------------------------------------------------------------------------

def plot_bearing_rose(polys, out):
    methods = sorted(set(p["method"] for p in polys))
    fig = plt.figure(figsize=(5 * len(methods), 5))

    n_bins = 16
    bin_edges = np.linspace(0, 360, n_bins + 1)
    theta = np.radians((bin_edges[:-1] + bin_edges[1:]) / 2)
    width = np.radians(360 / n_bins) * 0.9

    for i, m in enumerate(methods):
        ax = fig.add_subplot(1, len(methods), i + 1, projection="polar")
        bearings = [p["bearing"] for p in polys
                    if p["method"] == m and p["bearing"] is not None]
        weights = [p["area_m2"] for p in polys
                   if p["method"] == m and p["bearing"] is not None]
        if bearings:
            counts, _ = np.histogram(bearings, bins=bin_edges, weights=weights)
            ax.bar(theta, counts, width=width, color=_color(m), alpha=0.7,
                   edgecolor="white")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_title(f"{_label(m)}\n(area-weighted)", fontsize=10, pad=15)

    fig.suptitle("Change Front Bearing Distribution", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Written: {out}")


# ---------------------------------------------------------------------------
# Figure 3: Inter-method spatial agreement (Jaccard)
# ---------------------------------------------------------------------------

def plot_inter_method_agreement(polys, out):
    methods = sorted(set(p["method"] for p in polys))
    n = len(methods)

    unions = {}
    for m in methods:
        geoms = [p["geometry"] for p in polys
                 if p["method"] == m and p["geometry"] is not None]
        unions[m] = unary_union(geoms) if geoms else None

    jaccard = np.zeros((n, n))
    for i, m1 in enumerate(methods):
        for j, m2 in enumerate(methods):
            if unions[m1] is None or unions[m2] is None:
                continue
            try:
                inter = unions[m1].intersection(unions[m2]).area
                union_area = unions[m1].union(unions[m2]).area
                jaccard[i, j] = inter / union_area if union_area > 0 else 0
            except Exception:
                jaccard[i, j] = 0

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(jaccard, cmap="YlOrRd", vmin=0, vmax=1)
    labels = [_label(m) for m in methods]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{jaccard[i, j]:.2f}", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if jaccard[i, j] > 0.5 else "black")

    fig.colorbar(im, ax=ax, label="Jaccard index (area overlap)", shrink=0.8)
    ax.set_title("Spatial Agreement Between Methods\n"
                 "(Jaccard index — higher = more overlap)",
                 fontsize=12)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Written: {out}")


# ---------------------------------------------------------------------------
# Figure 4: Summary statistics table
# ---------------------------------------------------------------------------

def plot_summary_table(polys, bvecs, out):
    methods = sorted(set(p["method"] for p in polys))

    col_labels = ["Method", "Category", "N polys",
                  "Total area\n(km²)", "Median area\n(m²)",
                  "Mean\nconfidence", "% conf\n\u2265 0.75",
                  "Mean\nsharpness", "Dominant\nbearing"]

    rows = []
    for m in methods:
        mp = [p for p in polys if p["method"] == m]
        areas = np.array([p["area_m2"] for p in mp])
        confs = np.array([p["confidence"] for p in mp])
        sharps = np.array([p["sharpness"] for p in mp])
        bearings = np.array([p["bearing"] for p in mp
                             if p["bearing"] is not None])

        pct_hi = 100 * np.sum(confs >= 0.75) / len(confs) if len(confs) else 0

        if len(bearings) > 0:
            weights = np.array([p["area_m2"] for p in mp
                                if p["bearing"] is not None])
            rads = np.radians(bearings)
            sx = np.sum(weights * np.sin(rads))
            cx = np.sum(weights * np.cos(rads))
            dom_bearing = float(np.degrees(np.arctan2(sx, cx)) % 360)
            dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
            dir_label = dirs[int(round(dom_bearing / 45)) % 8]
            bearing_str = f"{dom_bearing:.0f}\u00b0 ({dir_label})"
        else:
            bearing_str = "\u2014"

        rows.append([
            _label(m),
            METHOD_CATEGORY.get(m, "\u2014"),
            f"{len(mp)}",
            f"{areas.sum() / 1e6:.3f}",
            f"{np.median(areas):,.0f}",
            f"{confs.mean():.3f}",
            f"{pct_hi:.1f}%",
            f"{sharps.mean():.4f}",
            bearing_str,
        ])

    fig, ax = plt.subplots(figsize=(16, 0.6 * (len(methods) + 2)))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)

    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")

    for i in range(len(rows)):
        color = "#f0f0f0" if i % 2 == 0 else "#ffffff"
        for j in range(len(col_labels)):
            table[i + 1, j].set_facecolor(color)

    ax.set_title("Per-Method Summary Statistics\n"
                 "Sentinel-2 change detection  (2023-08-12 \u2192 2023-09-02)",
                 fontsize=12, pad=20)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Written: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Step 5: Statistical Analysis of Change Features")
    print("=" * 60)

    if not os.path.exists(DB_PATH):
        print(f"  ERROR: {DB_PATH} not found. Run step 3 first.")
        sys.exit(1)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n--- Loading data ---")
    polys, bvecs = load_data(SELECTED_METHODS)
    methods = sorted(set(p["method"] for p in polys))
    print(f"  {len(polys)} polygons, {len(bvecs)} boundary vectors")
    print(f"  Methods: {methods}")

    print("\n--- Generating figures ---")

    plot_method_comparison(
        polys, os.path.join(RESULTS_DIR, "analysis_method_comparison.png"))

    plot_bearing_rose(
        polys, os.path.join(RESULTS_DIR, "analysis_bearing_rose.png"))

    plot_inter_method_agreement(
        polys, os.path.join(RESULTS_DIR, "analysis_inter_method_agreement.png"))

    plot_summary_table(
        polys, bvecs,
        os.path.join(RESULTS_DIR, "analysis_summary_table.png"))

    print(f"\nDone. 4 figures saved to {RESULTS_DIR}/analysis_*.png")


if __name__ == "__main__":
    main()
