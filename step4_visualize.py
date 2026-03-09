"""
Step 4 — Visualization

Generates static matplotlib plots and a self-contained interactive HTML map
(Leaflet.js) for all change detection methods.

Static outputs (PNG):
    data/processed/vis_aoi_overview.png              AOI on before/after RGB
    data/processed/vis_change_polygons_{method}.png   Per-method change overlay
    data/processed/vis_gradient_3d.png               3D surface + gradient arrows

Interactive output (HTML):
    data/processed/interactive_map.html       Leaflet map with all layers
                                              (includes Sentinel-2 RGB base layers)
"""

import base64
import json
import os
import sqlite3
import sys
from io import BytesIO

import numpy as np
import rasterio
from rasterio.warp import transform_bounds, transform_geom
from shapely import wkt as shapely_wkt
from shapely.geometry import mapping as shapely_mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PROCESSED_DIR = "data/processed"
RESULTS_DIR = "results"
AOI_PATH = "aoi.geojson"
DB_PATH = os.path.join(PROCESSED_DIR, "change_features.db")

RGB_AFTER_CORR = os.path.join(PROCESSED_DIR, "sentinel2_20230902_rgb_corrected.tif")
RGB_BEFORE_CORR = os.path.join(PROCESSED_DIR, "sentinel2_20230812_rgb_corrected.tif")
RGB_AFTER_ORIG = os.path.join(PROCESSED_DIR, "sentinel2_20230902_rgb.tif")
RGB_BEFORE_ORIG = os.path.join(PROCESSED_DIR, "sentinel2_20230812_rgb.tif")

# Primary RGB for static plots — prefer corrected
RGB_AFTER = RGB_AFTER_CORR if os.path.exists(RGB_AFTER_CORR) else RGB_AFTER_ORIG
RGB_BEFORE = RGB_BEFORE_CORR if os.path.exists(RGB_BEFORE_CORR) else RGB_BEFORE_ORIG

# All methods and their display properties
METHODS = [
    ("euclidean",       "#ff6600", "Euclidean"),
    ("difference",      "#e6194b", "Difference"),
    ("ratio",           "#3cb44b", "Ratio"),
    ("MAD",             "#9933ff", "MAD"),
    ("green_red_index", "#42d4f4", "Green-Red Idx"),
    ("PCA",             "#f58231", "PCA"),
    ("mahalanobis",     "#911eb4", "Mahalanobis"),
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_rgb(path):
    with rasterio.open(path) as src:
        rgb = np.stack([src.read(i) for i in range(1, 4)], axis=-1)
        return rgb, src.transform, src.crs, src.bounds


def load_raster(path):
    with rasterio.open(path) as src:
        return src.read(1), src.transform, src.crs, src.bounds


def load_aoi_pixels(raster_path):
    with open(AOI_PATH) as f:
        aoi = json.load(f)
    geom_4326 = aoi["features"][0]["geometry"]
    with rasterio.open(raster_path) as src:
        geom_native = transform_geom("EPSG:4326", src.crs, geom_4326)
        inv = ~src.transform
        pixel_coords = []
        for x, y in geom_native["coordinates"][0]:
            c, r = inv * (x, y)
            pixel_coords.append((c, r))
    return pixel_coords


def load_db_features(db_path):
    conn = sqlite3.connect(db_path)
    spatialite = False
    try:
        conn.enable_load_extension(True)
        for ext in ["mod_spatialite", "libspatialite"]:
            try:
                conn.load_extension(ext)
                spatialite = True
                break
            except Exception:
                continue
    except Exception:
        pass

    cur = conn.cursor()
    geom_expr = "AsText(geometry)" if spatialite else "geometry"

    polygons = []
    cur.execute(f"SELECT id, method, area_m2, confidence, "
                f"boundary_sharpness, change_front_bearing, "
                f"{geom_expr} FROM change_features")
    for row in cur.fetchall():
        wkt_str = row[6]
        if wkt_str is None or isinstance(wkt_str, bytes):
            continue
        geom = shapely_wkt.loads(wkt_str)
        polygons.append({
            "id": row[0], "method": row[1], "area_m2": row[2],
            "confidence": row[3], "boundary_sharpness": row[4],
            "change_front_bearing": row[5], "geometry": geom,
        })

    gradient_pts = []
    try:
        cur.execute(f"SELECT id, polygon_id, method, magnitude, azimuth_deg, "
                    f"{geom_expr} FROM boundary_vectors")
        for row in cur.fetchall():
            wkt_str = row[5]
            if wkt_str is None or isinstance(wkt_str, bytes):
                continue
            geom = shapely_wkt.loads(wkt_str)
            gradient_pts.append({
                "id": row[0], "polygon_id": row[1], "method": row[2],
                "magnitude": row[3], "azimuth_deg": row[4],
                "lon": geom.x, "lat": geom.y,
            })
    except Exception:
        pass

    conn.close()

    # Count per method
    from collections import Counter
    mcounts = Counter(p["method"] for p in polygons)
    print(f"  Loaded {len(polygons)} polygons, {len(gradient_pts)} gradient pts")
    for m, n in mcounts.items():
        print(f"    {m}: {n}")
    return polygons, gradient_pts


def _find_available_methods():
    """Return list of (method_key, color, label) for methods with files.
    Supports threshold-tagged filenames (e.g. change_MAD_clean_otsu0.4521.tif)."""
    import glob as _glob
    available = []
    for key, color, label in METHODS:
        intensity = os.path.join(PROCESSED_DIR, f"change_{key}.tif")
        if not os.path.exists(intensity):
            continue
        # Find clean or binary file by glob (threshold tag varies)
        candidates = _glob.glob(
            os.path.join(PROCESSED_DIR, f"change_{key}_clean*.tif"))
        if not candidates:
            candidates = _glob.glob(
                os.path.join(PROCESSED_DIR, f"change_{key}_binary*.tif"))
        if candidates:
            binary = max(candidates, key=os.path.getmtime)
            available.append((key, color, label, intensity, binary))
    return available


# ---------------------------------------------------------------------------
# Static plots
# ---------------------------------------------------------------------------

def plot_aoi_overview(aoi_px, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, title, path in [
        (axes[0], "Before (2023-08-12)", RGB_BEFORE),
        (axes[1], "After (2023-09-02)", RGB_AFTER),
    ]:
        img, _, _, _ = load_rgb(path)
        ax.imshow(img)
        xs = [p[0] for p in aoi_px]
        ys = [p[1] for p in aoi_px]
        ax.plot(xs, ys, color='cyan', linewidth=2, linestyle='--', label='AOI')
        ax.set_title(title, fontsize=13)
        ax.legend(loc='upper right', fontsize=9)
        ax.set_xlabel("Column"); ax.set_ylabel("Row")
    fig.suptitle("AOI Overview — Sentinel-2 Before / After", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Written: {out_path}")


def plot_change_polygons_single(rgb, key, color, label, bin_path, aoi_px, out_path):
    """Single-method RGB overlay with change mask."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(rgb)

    binary, _, _, _ = load_raster(bin_path)
    mask = binary > 0

    cr = int(color[1:3], 16) / 255
    cg = int(color[3:5], 16) / 255
    cb = int(color[5:7], 16) / 255

    overlay = np.zeros((*binary.shape, 4), dtype=np.float32)
    overlay[mask] = [cr, cg, cb, 0.5]
    ax.imshow(overlay)

    xs = [p[0] for p in aoi_px]
    ys = [p[1] for p in aoi_px]
    ax.plot(xs, ys, color='cyan', linewidth=1.5, linestyle='--')

    n_px = int(mask.sum())
    ax.set_title(f"{label} — {n_px} change pixels", fontsize=13)
    ax.set_xlabel("Column"); ax.set_ylabel("Row")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Written: {out_path}")


def plot_gradient_3d(intensity_path, binary_path, out_path):
    from scipy.ndimage import binary_dilation, binary_erosion

    intensity, _, _, _ = load_raster(intensity_path)
    binary, _, _, _ = load_raster(binary_path)
    intensity = intensity.astype(np.float32)
    h, w = intensity.shape

    dy, dx = np.gradient(intensity)
    magnitude = np.sqrt(dx ** 2 + dy ** 2)
    azimuth = np.degrees(np.arctan2(dx, -dy)) % 360

    step = 15
    y_idx = np.arange(0, h, step)
    x_idx = np.arange(0, w, step)
    X, Y = np.meshgrid(x_idx, y_idx)
    Z = intensity[np.ix_(y_idx, x_idx)]

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='hot', alpha=0.7,
                           linewidth=0, antialiased=True,
                           rcount=120, ccount=120)

    binary_bool = binary > 0
    boundary = binary_dilation(binary_bool) & ~binary_erosion(binary_bool)

    arrow_step = 50
    ya = np.arange(0, h, arrow_step)
    xa = np.arange(0, w, arrow_step)
    Xa, Ya = np.meshgrid(xa, ya)
    Za = intensity[np.ix_(ya, xa)]
    Ma = magnitude[np.ix_(ya, xa)]
    Az = azimuth[np.ix_(ya, xa)]
    Bnd = boundary[np.ix_(ya, xa)]

    u = Ma * np.sin(np.radians(Az))
    v = -Ma * np.cos(np.radians(Az))
    ww = np.zeros_like(u)

    mask = Bnd & (Ma > 0.005)
    if mask.any():
        ax.quiver(Xa[mask], Ya[mask], Za[mask],
                  u[mask], v[mask], ww[mask],
                  length=8, color='lime', arrow_length_ratio=0.3,
                  linewidth=1.5, alpha=0.9)

    ax.set_xlabel('Column (px)')
    ax.set_ylabel('Row (px)')
    ax.set_zlabel('Change Intensity')
    ax.set_title('Change Intensity Surface with Gradient Vectors', fontsize=14)
    fig.colorbar(surf, ax=ax, shrink=0.5, label='Change Intensity')
    ax.view_init(elev=35, azim=-60)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Written: {out_path}")


# ---------------------------------------------------------------------------
# Interactive HTML map
# ---------------------------------------------------------------------------

def make_raster_overlay_base64(change_map, crs, bounds):
    valid = change_map[change_map > 0]
    p99 = float(np.percentile(valid, 99)) if valid.size > 0 else 1.0
    norm = np.clip(change_map / max(p99, 1e-6), 0, 1)

    cmap = plt.cm.hot
    rgba = cmap(norm)
    rgba[..., 3] = np.where(norm > 0.05, 0.7, 0.0).astype(np.float64)

    buf = BytesIO()
    plt.imsave(buf, rgba.astype(np.float32), format='png')
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')

    bounds_4326 = transform_bounds(crs, "EPSG:4326",
                                   bounds.left, bounds.bottom,
                                   bounds.right, bounds.top)
    leaflet_bounds = [[bounds_4326[1], bounds_4326[0]],
                      [bounds_4326[3], bounds_4326[2]]]
    return b64, leaflet_bounds


def make_rgb_overlay_base64(rgb_path):
    """Convert an RGB GeoTIFF to a base64 PNG with leaflet bounds."""
    with rasterio.open(rgb_path) as src:
        rgb = np.stack([src.read(i) for i in range(1, 4)], axis=-1)
        crs = src.crs
        bounds = src.bounds

    buf = BytesIO()
    plt.imsave(buf, rgb, format='png')
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')

    bounds_4326 = transform_bounds(crs, "EPSG:4326",
                                   bounds.left, bounds.bottom,
                                   bounds.right, bounds.top)
    leaflet_bounds = [[bounds_4326[1], bounds_4326[0]],
                      [bounds_4326[3], bounds_4326[2]]]
    return b64, leaflet_bounds


def _build_html_template(method_entries):
    """Build the Leaflet HTML template dynamically for all methods."""

    # Build JS code for each method's polygon layer
    layer_js = []
    layer_control_entries = []
    legend_entries = []
    for key, color, label in method_entries:
        var_name = f"layer_{key.replace('-', '_')}"
        layer_js.append(f"""
const {var_name} = L.geoJSON(polyData, {{
  filter: f => f.properties.method==='{key}',
  style: f => ({{
    color:'{color}',weight:1.5,
    fillColor:'{color}',
    fillOpacity: 0.2 + Math.min(f.properties.confidence,1)*0.4
  }}),
  onEachFeature:(f,layer)=>{{
    const p=f.properties;
    const dirs=['N','NNE','NE','ENE','E','ESE','SE','SSE',
                'S','SSW','SW','WSW','W','WNW','NW','NNW'];
    const cfb=p.change_front_bearing;
    const dirIdx=Math.round(cfb/22.5)%16;
    layer.bindPopup(
      '<b>{label}</b> (id: '+p.id+')<br>'+
      'Area: <b>'+p.area_m2.toLocaleString()+'</b> m&sup2;<br>'+
      'Confidence: <b>'+p.confidence.toFixed(4)+'</b><br>'+
      'Sharpness: <b>'+p.boundary_sharpness.toFixed(4)+'</b><br>'+
      'Change front: <b>'+cfb.toFixed(1)+'&deg; ('+dirs[dirIdx]+')</b>'
    );
  }}
}}).addTo(map);
""")
        layer_control_entries.append(f"'{label}':{var_name}")
        legend_entries.append(
            f"'<i style=\"background:{color}\"></i> {label}<br>'+")

    layers_code = "\n".join(layer_js)
    control_obj = ",".join(layer_control_entries)
    legend_html = "\n    ".join(legend_entries)


    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sentinel-2 Change Detection &mdash; Interactive Map</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI',-apple-system,BlinkMacSystemFont,sans-serif}
#map{width:100%;height:100vh}
.info-panel{
  padding:10px 14px;background:rgba(255,255,255,.92);
  backdrop-filter:blur(4px);border-radius:8px;
  box-shadow:0 2px 12px rgba(0,0,0,.15);
  font-size:13px;line-height:1.6;max-width:250px;
}
.info-panel h3{margin:0 0 6px;font-size:15px;color:#1a1a1a}
.info-panel .stat{color:#555}
.legend-panel{
  padding:8px 12px;background:rgba(255,255,255,.92);
  backdrop-filter:blur(4px);border-radius:8px;
  box-shadow:0 2px 12px rgba(0,0,0,.15);
  font-size:12px;line-height:2;
}
.legend-panel h4{margin:0 0 4px;font-size:13px}
.legend-panel i{
  display:inline-block;width:14px;height:14px;
  margin-right:6px;vertical-align:middle;border-radius:2px;
}
.leaflet-popup-content{font-size:13px;line-height:1.5}
.leaflet-popup-content b{color:#333}
</style>
</head>
<body>
<div id="map"></div>
<script>
const aoiData    = __AOI_GEOJSON__;
const polyData   = __POLYGONS_GEOJSON__;
const rBounds    = __RASTER_BOUNDS__;
const rImg       = "data:image/png;base64,__RASTER_BASE64__";

// Sentinel-2 RGB base layer images
const s2Bounds   = __S2_BOUNDS__;
const s2BeforeOrig = "__S2_BEFORE_ORIG_B64__";
const s2AfterOrig  = "__S2_AFTER_ORIG_B64__";
const s2BeforeCorr = "__S2_BEFORE_CORR_B64__";
const s2AfterCorr  = "__S2_AFTER_CORR_B64__";

const map = L.map('map',{zoomSnap:0.25});

// Sentinel-2 image base layers
const baseLayers = {};

if(s2AfterCorr!=="") {
  const corrAfter = L.imageOverlay("data:image/png;base64,"+s2AfterCorr, s2Bounds);
  baseLayers["After Corrected (2023-09-02)"] = corrAfter;
  corrAfter.addTo(map);
}
if(s2BeforeCorr!=="") {
  baseLayers["Before Corrected (2023-08-12)"] = L.imageOverlay("data:image/png;base64,"+s2BeforeCorr, s2Bounds);
}
if(s2AfterOrig!=="") {
  baseLayers["After Original (2023-09-02)"] = L.imageOverlay("data:image/png;base64,"+s2AfterOrig, s2Bounds);
}
if(s2BeforeOrig!=="") {
  baseLayers["Before Original (2023-08-12)"] = L.imageOverlay("data:image/png;base64,"+s2BeforeOrig, s2Bounds);
}

// Fallback tile layers
const osm = L.tileLayer(
  'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom:19, attribution:'&copy; OpenStreetMap'}
);
baseLayers['OpenStreetMap'] = osm;
const sat = L.tileLayer(
  'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom:19, attribution:'&copy; Esri'}
);
baseLayers['Satellite (Esri)'] = sat;

// If no corrected after image was added, default to OSM
if(s2AfterCorr==="") osm.addTo(map);

const rasterLayer = L.imageOverlay(rImg, rBounds, {opacity:0.6});

const aoiLayer = L.geoJSON(aoiData, {
  style:{color:'#00e5ff',weight:2.5,fill:false,dashArray:'8 4'}
}).addTo(map);

""" + layers_code + r"""

L.control.layers(
  baseLayers,
  {'Change Raster':rasterLayer,'AOI Boundary':aoiLayer,
   """ + control_obj + """},
  {collapsed:false}
).addTo(map);

map.fitBounds(aoiLayer.getBounds());

const info=L.control({position:'topright'});
info.onAdd=function(){
  const d=L.DomUtil.create('div','info-panel');
  d.innerHTML=
    '<h3>Sentinel-2 Change Detection</h3>'+
    '<span class="stat">Before:</span> 2023-08-12<br>'+
    '<span class="stat">After:</span> 2023-09-02<br>'+
    '<span class="stat">Polygons:</span> __N_POLYGONS__<br>'+
    '<hr style="margin:6px 0;border:none;border-top:1px solid #ddd">'+
    '<span class="stat" style="font-size:11px">Click polygons for details.<br>'+
    'Toggle layers with the control panel.</span>';
  return d;
};
info.addTo(map);

const legend=L.control({position:'bottomright'});
legend.onAdd=function(){
  const d=L.DomUtil.create('div','legend-panel');
  d.innerHTML=
    '<h4>Legend</h4>'+
    """ + legend_html + """
    '<i style="background:transparent;border:2px dashed #00e5ff"></i> AOI';
  return d;
};
legend.addTo(map);
</script>
</body>
</html>"""


def generate_interactive_html(polygons, raster_b64, raster_bounds,
                              method_entries, s2_layers, out_path):
    """
    s2_layers: dict with keys 'before_orig', 'after_orig', 'before_corr',
               'after_corr' — each is (b64_str, leaflet_bounds) or None.
    """
    poly_features = []
    for p in polygons:
        poly_features.append({
            "type": "Feature",
            "geometry": shapely_mapping(p["geometry"]),
            "properties": {
                "id": p["id"], "method": p["method"],
                "area_m2": p["area_m2"], "confidence": p["confidence"],
                "boundary_sharpness": p.get("boundary_sharpness", 0.0),
                "change_front_bearing": p.get("change_front_bearing", 0.0),
            },
        })
    poly_geojson = {"type": "FeatureCollection", "features": poly_features}

    with open(AOI_PATH) as f:
        aoi_geojson = json.load(f)

    # Extract S2 base layer data
    def _get(key):
        entry = s2_layers.get(key)
        return entry if entry else ("", raster_bounds)

    bo_b64, bo_bounds = _get("before_orig")
    ao_b64, ao_bounds = _get("after_orig")
    bc_b64, bc_bounds = _get("before_corr")
    ac_b64, ac_bounds = _get("after_corr")
    s2_bounds = bo_bounds or ao_bounds or bc_bounds or ac_bounds

    html = _build_html_template(method_entries)
    html = html.replace("__AOI_GEOJSON__", json.dumps(aoi_geojson))
    html = html.replace("__POLYGONS_GEOJSON__", json.dumps(poly_geojson))
    html = html.replace("__RASTER_BOUNDS__", json.dumps(raster_bounds))
    html = html.replace("__RASTER_BASE64__", raster_b64)
    html = html.replace("__S2_BOUNDS__", json.dumps(s2_bounds))
    html = html.replace("__S2_BEFORE_ORIG_B64__", bo_b64)
    html = html.replace("__S2_AFTER_ORIG_B64__", ao_b64)
    html = html.replace("__S2_BEFORE_CORR_B64__", bc_b64)
    html = html.replace("__S2_AFTER_CORR_B64__", ac_b64)
    html = html.replace("__N_POLYGONS__", str(len(polygons)))

    with open(out_path, "w") as f:
        f.write(html)
    print(f"  Written: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Step 4: Visualization")
    print("=" * 60)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    for p in (RGB_BEFORE, RGB_AFTER, DB_PATH):
        if not os.path.exists(p):
            print(f"  ERROR: {p} not found. Run previous steps first.")
            sys.exit(1)

    available = _find_available_methods()
    if not available:
        print("  ERROR: No change maps found. Run step 2 first.")
        sys.exit(1)

    print(f"\n  Available methods: {[a[2] for a in available]}")

    # Load data
    print("\n--- Loading data ---")
    rgb_after, _, _, _ = load_rgb(RGB_AFTER)
    aoi_px = load_aoi_pixels(RGB_AFTER)
    polygons, _ = load_db_features(DB_PATH)

    # Use first available method for the raster overlay and 3D plot
    first_int_path = available[0][3]
    first_bin_path = available[0][4]

    # --- Static plots ---
    print("\n--- Generating static plots ---")

    plot_aoi_overview(
        aoi_px,
        os.path.join(RESULTS_DIR, "vis_aoi_overview.png"))

    # Per-method change polygon overlays
    for key, color, label, _, bin_path in available:
        plot_change_polygons_single(
            rgb_after, key, color, label, bin_path, aoi_px,
            os.path.join(RESULTS_DIR, f"vis_change_polygons_{key}.png"))

    plot_gradient_3d(
        first_int_path, first_bin_path,
        os.path.join(RESULTS_DIR, "vis_gradient_3d.png"))

    # --- Interactive HTML map ---
    print("\n--- Generating interactive map ---")
    cm_data, _, cm_crs, cm_bounds = load_raster(first_int_path)
    raster_b64, raster_bounds = make_raster_overlay_base64(
        cm_data, cm_crs, cm_bounds)
    print(f"  Raster overlay: {len(raster_b64) // 1024} KB base64")

    # Sentinel-2 RGB base layers
    print("  Encoding Sentinel-2 RGB base layers...")
    s2_layers = {}
    s2_rgb_files = {
        "before_orig": RGB_BEFORE_ORIG,
        "after_orig": RGB_AFTER_ORIG,
        "before_corr": RGB_BEFORE_CORR,
        "after_corr": RGB_AFTER_CORR,
    }
    for layer_key, path in s2_rgb_files.items():
        if os.path.exists(path):
            b64, bounds = make_rgb_overlay_base64(path)
            s2_layers[layer_key] = (b64, bounds)
            print(f"    {layer_key}: {len(b64) // 1024} KB")
        else:
            print(f"    {layer_key}: not found, skipping")

    # Method entries for the HTML template (only available ones)
    method_entries = [(key, color, label) for key, color, label, _, _ in available]

    generate_interactive_html(
        polygons, raster_b64, raster_bounds,
        method_entries, s2_layers,
        os.path.join(RESULTS_DIR, "interactive_map.html"))

    print("\nDone. Open interactive_map.html in a browser.")


if __name__ == "__main__":
    main()
