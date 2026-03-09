# Sentinel-2 Change Detection Pipeline

Multi-step change detection pipeline for Sentinel-2 MSI 3-band RGB imagery (B02, B03, B04) comparing two acquisition dates: **2023-08-12** and **2023-09-02**.

Implements six change detection algorithms, with analysis focused on three methods:
- **Band Difference** and **MAD** for structural/man-made change (mining expansion)
- **Green-Red Index** for vegetation change (deforestation, drought)

## Project Structure

```
sentinel2-change-detection/
├── data/
│   ├── sentinel2_20230812/       # Input: B02.tif, B03.tif, B04.tif
│   ├── sentinel2_20230902/       # Input: B02.tif, B03.tif, B04.tif
│   └── processed/                # Intermediate rasters, database (generated)
├── results/                      # Final outputs: figures, HTML map (generated)
├── aoi.geojson                   # Area of interest polygon
├── step1_stack_bands.py
├── step1b_seam_correction.py
├── step2_change_detection.py
├── step2b_smooth_changes.py
├── step3_vectorize_and_store.py
├── step4_visualize.py
├── step5_analyze.py
├── test_database.py
├── report.md
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
pip install -r requirements.txt
```

Place the raw Sentinel-2 band files (B02.tif, B03.tif, B04.tif for each date) into `data/sentinel2_20230812/` and `data/sentinel2_20230902/`.

## Pipeline

Run each script in order. Each step reads the outputs of the previous one.

### Step 1 — Band Stacking (`step1_stack_bands.py`)

Loads Sentinel-2 bands B02 (Blue), B03 (Green), B04 (Red) for both dates, verifies CRS/resolution/extent consistency, clips to the AOI, and stacks them into multi-band GeoTIFFs.

**Outputs** (`data/processed/`):
- `sentinel2_YYYYMMDD_stack.tif` — 3-band uint16 stack (Red, Green, Blue)
- `sentinel2_YYYYMMDD_rgb.tif` — uint8 true-colour preview

### Step 1b — Seam Correction (`step1b_seam_correction.py`)

Detects and corrects the diagonal sensor seam artifact present in the Sentinel-2 tiles. Uses gradient-based seam detection within user-specified bounding boxes, masks seam pixels with nodata, and applies a global additive offset to equalise the four quadrants separated by the seam.

**Outputs** (`data/processed/`):
- `sentinel2_YYYYMMDD_stack_corrected.tif` — seam-corrected 3-band stack
- `sentinel2_YYYYMMDD_rgb_corrected.tif` — corrected uint8 preview

**Outputs** (`results/`):
- `seam_correction_diagnostic.png` — before/after comparison

### Step 2 — Change Detection (`step2_change_detection.py`)

Runs six change detection algorithms on the corrected stacks:

1. **Euclidean Distance** — per-pixel L2 norm across bands
2. **Band Difference** — mean absolute per-band difference
3. **Band Ratio** — mean absolute log-ratio per band
4. **MAD** — Multivariate Alteration Detection via canonical correlation analysis
5. **Green-Red Index** — Green/Red band ratio differencing (vegetation proxy)
6. **PCA** — last principal components of the stacked 6-band cube

Each method produces a normalised [0,1] change intensity map and a binary change mask. The binarisation threshold is configurable per method via the `METHOD_THRESHOLDS` dictionary at the top of the script — set to a float to override, or `None` for automatic Otsu thresholding. The threshold used is encoded in the output filename (e.g. `change_MAD_binary_otsu0.4521.tif` or `change_MAD_binary_thr0.6500.tif`).

**Outputs** (`data/processed/`):
- `change_{method}.tif` — float32 change intensity [0,1]
- `change_{method}_binary_{tag}.tif` — uint8 binary mask (0/255)

### Step 2b — Morphological Cleaning (`step2b_smooth_changes.py`)

Cleans up the raw binary change masks:
1. Morphological closing to merge nearby fragments
2. Removal of small connected components below a minimum area
3. Filling of small holes inside change regions
4. Light morphological opening to smooth jagged edges

Threshold tags from step 2 are propagated into the cleaned filenames.

**Outputs** (`data/processed/`):
- `change_{method}_clean_{tag}.tif` — cleaned binary mask

**Outputs** (`results/`):
- `step2b_diagnostic.png` — raw vs cleaned comparison for each method

### Step 3 — Vectorisation and Database Storage (`step3_vectorize_and_store.py`)

Converts binary change rasters into vector polygons, computes per-polygon attributes (area, confidence, boundary sharpness, change front bearing), and stores everything in a SpatiaLite database and GeoPackage.

Per-polygon boundary gradient analysis samples the intensity gradient at inner boundary pixels to compute:
- **Boundary sharpness** — mean gradient magnitude (edge definition quality)
- **Change front bearing** — area-weighted circular mean azimuth of the gradient

**Outputs** (`data/processed/`):
- `change_features.db` — SQLite/SpatiaLite database with `change_features` and `boundary_vectors` tables
- `change_features.gpkg` — GeoPackage with polygon and boundary point layers

### Step 4 — Visualisation (`step4_visualize.py`)

Generates static plots and an interactive Leaflet web map:
- AOI overview with before/after RGB
- Per-method change polygon overlays on the RGB imagery
- 3D surface plot of change intensity with gradient arrows
- Interactive HTML map with Sentinel-2 RGB base layers, toggle-able polygon layers per method, and popup attributes

**Outputs** (`results/`):
- `vis_aoi_overview.png`
- `vis_change_polygons_{method}.png`
- `vis_gradient_3d.png`
- `interactive_map.html`

### Step 5 — Statistical Analysis (`step5_analyze.py`)

Generates analysis figures for the final report, focused on the three selected methods (Difference, MAD, Green-Red Index). Configurable via the `SELECTED_METHODS` list at the top of the script.

**Outputs** (`results/`):
- `analysis_method_comparison.png` — box plots comparing area, confidence, and sharpness
- `analysis_bearing_rose.png` — polar histograms of change front bearing per method
- `analysis_inter_method_agreement.png` — Jaccard index heatmap of spatial overlap
- `analysis_summary_table.png` — per-method summary statistics table

### Test Script (`test_database.py`)

Queries the SQLite database and prints summary statistics about the stored polygons and boundary vectors. Useful for verifying that step 3 completed correctly.

```bash
python test_database.py
```

## Quick Start

```bash
# Full pipeline
python step1_stack_bands.py
python step1b_seam_correction.py
python step2_change_detection.py
python step2b_smooth_changes.py
python step3_vectorize_and_store.py
python step4_visualize.py
python step5_analyze.py

# Verify database
python test_database.py
```

## Report

See [report.md](report.md) for the full analysis report covering method selection, results, and interpretation of the detected changes.
