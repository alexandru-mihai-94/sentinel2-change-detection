# Change Detection Report

**Sentinel-2 MSI (3-band RGB) — 2023-08-12 to 2023-09-02**

---

## 1. Method

Three change detection methods were selected from the six implemented, each chosen for a specific sensitivity profile:

**Band Difference** computes the mean absolute per-band spectral shift between the two dates. It is the most direct measure of radiometric change and responds strongly to abrupt surface modifications — construction, excavation, or demolition — where reflectance changes sharply across all three visible bands simultaneously. It was chosen as the primary structural change detector for its simplicity and interpretability.

**Multivariate Alteration Detection (MAD)** uses canonical correlation analysis to find linear combinations of the three bands that maximise correlation between the two dates. Pixels that deviate from these correlated projections are flagged as change via a chi-squared statistic. MAD is more statistically principled than simple differencing: it accounts for inter-band covariance and is invariant to linear radiometric differences (e.g. illumination shifts between dates). It serves as a second, independent structural change detector and as a cross-validation for the Difference method.

**Green-Red Index** computes the Green/Red band ratio (B03/B04) for each date and takes the absolute difference. This ratio is a proxy for vegetation vigour in the absence of a near-infrared band — green vegetation reflects more in the green band relative to red, so the ratio increases with canopy density. By differencing the index between dates, changes in vegetation cover are isolated from bare-ground spectral shifts. It was chosen specifically to capture vegetation loss that the structural methods are less sensitive to.

## 2. Results

### Thresholding note

The binary change masks used for vectorisation were produced using **Otsu's method** applied to each method's normalised [0,1] change intensity map. Otsu's method automatically selects the threshold that maximises inter-class variance between changed and unchanged pixels — no manual tuning is required. The resulting thresholds range from 0.32 (Green-Red Index) to 0.36 (PCA), reflecting the distribution of change intensity in each map. The threshold used for each method is encoded in the output filenames (e.g. `change_MAD_binary_otsu0.3418.tif`) to allow direct comparison between runs at different sensitivity levels. The pipeline also supports user-specified fixed thresholds via the `METHOD_THRESHOLDS` dictionary in `step2_change_detection.py`.

### Summary statistics

| Method | Category | Polygons | Total area (km²) | Mean confidence | Mean sharpness |
|--------|----------|----------|-------------------|-----------------|----------------|
| Difference | structural | 346 | 26.4 | 0.454 | 0.135 |
| MAD | structural | 295 | 18.0 | 0.495 | 0.166 |
| Green-Red Index | vegetation | 1,320 | 58.7 | 0.361 | 0.097 |

Confidence scores are moderate across all methods, with only 3–4% of structural polygons and less than 1% of vegetation polygons exceeding 0.75. This is expected given the combination of a 21-day interval, 10 m spatial resolution, and RGB-only data (no near-infrared or SWIR bands). The confidence metric is derived from the normalised change intensity at each polygon, and with only three visible bands available, even genuine changes produce moderate rather than high intensity values. These scores should not be interpreted as low detection quality — they reflect the inherent spectral limitations of 3-band visible data without NIR or SWIR channels.

### Spatial patterns

The two structural methods (Difference and MAD) show moderate spatial agreement with a Jaccard index of **0.39**, confirming that both independently detect similar regions of change. These detections cluster around the mining operation footprint, where ground clearing, new access roads, and excavation produce strong broadband spectral shifts. MAD detects fewer but higher-confidence polygons with sharper boundaries, consistent with its statistical filtering of correlated (no-change) variance. Raising the binarisation threshold above the Otsu value increases the agreement between the two methods, as the weakest detections (where they diverge) are progressively eliminated.

The Green-Red Index detects a much larger area of change (58.7 km²) spread broadly across the scene, primarily in vegetated zones away from the mine. Its spatial overlap with the structural methods is near-zero (Jaccard = **0.07** against the combined structural union), confirming that the vegetation signal and the structural signal are spatially independent — these methods are capturing fundamentally different types of change.

## 3. Interpretation

The detected changes fall into several categories:

### Mining expansion (structural methods)

The Difference and MAD detections coincide with the active mining area and its immediate surroundings. The detected polygons correspond to:

- **New excavation and ground clearing** — large, high-confidence polygons with sharp boundaries where bare soil has replaced vegetated or previously undisturbed ground.
- **Access road construction** — elongated, low-compactness polygons following linear features connecting the mine to surrounding infrastructure.
- **Stockpile and staging areas** — compact polygons near the mine perimeter where material has been moved or deposited.

These changes are consistent with active expansion of the mining operation between the two acquisition dates. The 21-day interval is short enough that the detected structures represent rapid, deliberate land modification rather than gradual processes.

### Vegetation change (Green-Red Index)

The Green-Red Index detects widespread vegetation change across the broader landscape outside the mine footprint. Given the 21-day interval (mid-August to early September), this signal likely represents a combination of:

- **Land clearing and deforestation** — the RGB imagery shows a noticeable decrease in tree coverage between the two dates. Some of these clearings are adjacent to the mining concession, suggesting preparatory clearing for future expansion. Others occur in more distant areas and may reflect agricultural land conversion or logging.
- **Seasonal variation** — the August–September window corresponds to dry-season onset in many tropical and subtropical regions. Some of the vegetation index decrease may be attributable to natural leaf senescence, canopy thinning, or drought stress rather than active removal. Without multi-year baselines or precipitation data, seasonal and anthropogenic vegetation loss cannot be fully disentangled from a single image pair.

### Noise and artifacts

The Otsu threshold combined with morphological cleaning (step 2b) suppresses most spurious detections, but some residual artifacts may persist:

- **Atmospheric and illumination differences** — slight differences in sun angle, haze, or cloud shadow between the two dates can produce apparent spectral shifts in stable areas. MAD is partially invariant to these effects; the Difference method is not.
- **Registration misalignment at sharp edges** — sub-pixel co-registration errors at high-contrast boundaries (e.g. water/land, shadow edges) can appear as narrow linear change features. The morphological cleaning in step 2b removes most of these, but some may persist at the edges of large structures.
- **Sensor noise in low-reflectance areas** — dark surfaces (deep water, dense shadow) have low signal-to-noise ratios, and small radiometric fluctuations can be amplified during normalisation. These typically appear as small, low-confidence polygons and are unlikely to affect interpretation at the current threshold.

### Summary

The near-zero spatial overlap between the structural and vegetation binary masks confirms that the pipeline is capturing two distinct processes: rapid, localised mining expansion (detected by Difference and MAD) and broader vegetation loss across the surrounding landscape (detected by the Green-Red Index). The structural changes point to active industrial development, while the vegetation signal reflects either deliberate deforestation or seasonal drought — most likely a combination of both, with the spatial pattern favouring anthropogenic clearing in areas proximate to the mine.
