import os
import json
import time
import zipfile
import logging
import requests
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import box
from fastapi import FastAPI
from fastapi.responses import JSONResponse

# =========================
# Logging
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# =========================
# App & constants
# =========================
app = FastAPI(title="Jacksonville Neighborhoods API")

DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)

CENSUS_YEAR = os.getenv("CENSUS_YEAR", "2023")  # ACS 5-year
STATE_FIPS = "12"  # FL
# Duval, St. Johns, Clay, Nassau, Baker
COUNTIES = ["031", "109", "025", "071", "003"]
COUNTY_NAMES = {
    "031": "Duval County",
    "109": "St. Johns County",
    "025": "Clay County",
    "071": "Nassau County",
    "003": "Baker County",
}

ZCTA_FIELD = "ZCTA5CE20"  # ZCTA code field in TIGER20

# TIGER sources
TRACT_ZIP_URL = "https://www2.census.gov/geo/tiger/TIGER2024/TRACT/tl_2024_12_tract.zip"
ZCTA_ZIP_URL  = "https://www2.census.gov/geo/tiger/TIGER2024/ZCTA520/tl_2024_us_zcta520.zip"

# Cache files
TRACT_CACHE_GPKG     = os.path.join(DATA_DIR, "tracts_fl_jax.gpkg")   # filtered to 5 counties
ZCTA_FL_CACHE_GPKG   = os.path.join(DATA_DIR, "zcta_fl.gpkg")         # Florida-only ZCTAs
ZCTA_FL_JAX_CACHE    = os.path.join(DATA_DIR, "zcta_fl_jax.gpkg")     # Florida-only, clipped to Jax metro footprint
ACS_CACHE_PKL        = os.path.join(DATA_DIR, "acs_fl_jax.pkl")

NEIGHBORHOOD_CSV     = os.path.join(DATA_DIR, "neighborhoods.csv")    # optional CSV with zip/community/neighborhood


# =========================
# Helpers
# =========================
def _download_and_extract(url: str, target_dir: str) -> str:
    """Download a TIGER zip and extract if the shapefile doesn't exist; return shapefile path."""
    filename = os.path.join(target_dir, url.split("/")[-1])
    shp_path = filename.replace(".zip", ".shp")
    if os.path.exists(shp_path):
        logger.info(f"{os.path.basename(shp_path)} exists; skipping download.")
        return shp_path

    logger.info(f"Downloading {url} ...")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(filename, "wb") as f:
            for chunk in r.iter_content(1 << 15):
                f.write(chunk)
    logger.info(f"Extracting {os.path.basename(filename)} ...")
    with zipfile.ZipFile(filename, "r") as z:
        z.extractall(target_dir)
    return shp_path


def _load_or_build_tracts() -> gpd.GeoDataFrame:
    """Load cached (filtered) tracts or build them by downloading + filtering."""
    if os.path.exists(TRACT_CACHE_GPKG):
        logger.info("Loading cached Jax-metro tracts (GPKG) ...")
        gdf = gpd.read_file(TRACT_CACHE_GPKG)
        logger.info(f"Loaded {len(gdf)} tracts from cache.")
        return gdf

    t0 = time.time()
    shp = _download_and_extract(TRACT_ZIP_URL, DATA_DIR)
    logger.info("Reading tract shapefile ...")
    gdf = gpd.read_file(shp).to_crs(epsg=4326)
    # Filter to the 5 counties early
    gdf["COUNTYFP"] = gdf["COUNTYFP"].astype(str)
    gdf = gdf[gdf["COUNTYFP"].isin(COUNTIES)].copy()
    # Ensure GEOID is string
    if "GEOID" in gdf:
        gdf["GEOID"] = gdf["GEOID"].astype(str)
    logger.info(f"Filtered to {len(gdf)} tracts in {time.time()-t0:.2f}s. Caching ...")
    gdf.to_file(TRACT_CACHE_GPKG, driver="GPKG")
    return gdf


def _filter_fl_zcta(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Filter national ZCTA layer down to Florida-like ranges (32/33/34 prefixes)."""
    gdf[ZCTA_FIELD] = gdf[ZCTA_FIELD].astype(str)
    return gdf[gdf[ZCTA_FIELD].str.startswith(("32", "33", "34"))].copy()


def _load_or_build_zcta_fl() -> gpd.GeoDataFrame:
    """Load cached Florida ZCTAs or build them by downloading + filtering."""
    if os.path.exists(ZCTA_FL_CACHE_GPKG):
        logger.info("Loading cached Florida ZCTAs (GPKG) ...")
        gdf = gpd.read_file(ZCTA_FL_CACHE_GPKG)
        logger.info(f"Loaded {len(gdf)} FL ZCTAs from cache.")
        return gdf

    t0 = time.time()
    shp = _download_and_extract(ZCTA_ZIP_URL, DATA_DIR)
    logger.info("Reading ZCTA shapefile (US) ...")
    gdf = gpd.read_file(shp).to_crs(epsg=4326)
    gdf = _filter_fl_zcta(gdf)
    logger.info(f"Filtered to {len(gdf)} FL ZCTAs in {time.time()-t0:.2f}s. Caching ...")
    gdf.to_file(ZCTA_FL_CACHE_GPKG, driver="GPKG")
    return gdf


def _clip_zcta_to_jax(gdf_tracts: gpd.GeoDataFrame, gdf_zcta_fl: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return ZCTAs that intersect the Jacksonville metro tract footprint (bbox + precise). Cache result."""
    if os.path.exists(ZCTA_FL_JAX_CACHE):
        logger.info("Loading cached Florida ZCTAs clipped to Jax footprint ...")
        return gpd.read_file(ZCTA_FL_JAX_CACHE)

    t0 = time.time()
    # 1) bbox coarse filter
    bbox_poly = box(*gdf_tracts.total_bounds)
    zcta_bbox = gdf_zcta_fl[gdf_zcta_fl.intersects(bbox_poly)].copy()
    logger.info(f"ZCTAs after bbox filter: {len(zcta_bbox)}")

    # 2) precise filter against union of tracts (faster after bbox)
    metro_geom = gdf_tracts.unary_union
    zcta_jax = zcta_bbox[zcta_bbox.intersects(metro_geom)].copy()
    logger.info(f"ZCTAs after precise intersects: {len(zcta_jax)} in {time.time()-t0:.2f}s. Caching ...")

    zcta_jax.to_file(ZCTA_FL_JAX_CACHE, driver="GPKG")
    return zcta_jax


def _fetch_or_load_acs() -> pd.DataFrame:
    """Fetch ACS once per county and cache. Returns remapped + engineered DF."""
    if os.path.exists(ACS_CACHE_PKL):
        logger.info(f"Loading cached ACS from {ACS_CACHE_PKL} ...")
        return pd.read_pickle(ACS_CACHE_PKL)

    acs_vars = {
        # Economic / Income
        "B01003_001E": "total_population",
        "B19013_001E": "median_income",
        "B17001_002E": "poverty_count",
        "B19301_001E": "per_capita_income",
        "B23025_003E": "labor_force",
        "B23025_005E": "employed",
        "B19083_001E": "gini_index",
        
        # Housing
        "B25064_001E": "median_rent",
        "B25077_001E": "median_home_value",
        "B25070_001E": "rent_pct_income",
        "B25003_001E": "total_housing_units",
        
        # Commute
        "B08303_001E": "mean_commute_time",
        "B08134_001E": "public_transit_pct",
        
        # Education
        "B15003_022E": "bachelors",
        "B15003_023E": "masters",
        "B15003_024E": "professional",
        "B15003_025E": "doctorate",
        
        # Health / Insurance
        "B27001_001E": "total_insured",
        "B27001_002E": "insured",
    }

    frames = []
    vars_str = ",".join(acs_vars.keys())

    logger.info("Fetching ACS data (per county) ...")
    for cty in COUNTIES:
        url = (
            f"https://api.census.gov/data/{CENSUS_YEAR}/acs/acs5"
            f"?get={vars_str}&for=tract:*&in=state:{STATE_FIPS}+county:{cty}"
        )
        logger.info(f"GET {url}")
        r = requests.get(url, timeout=60)
        if r.status_code != 200 or not r.content.strip():
            logger.warning(f"Skipping county {cty}: HTTP {r.status_code}")
            continue
        data = r.json()
        cols = data[0]
        print("Columns in ACS response:", cols)
        df = pd.DataFrame(data[1:], columns=cols)
        # Build GEOID & enforce types
        df["GEOID"] = (df["state"] + df["county"] + df["tract"]).astype(str)
        # numeric
        for k in acs_vars.keys():
            df[k] = pd.to_numeric(df[k], errors="coerce")

        # sentinel negatives → NaN
        for k in ["B25064_001E", "B19013_001E"]:
            df[k] = df[k].replace([-666666666, -999999999], np.nan)

        # education share
        df["pct_college_or_higher"] = (
            df["B15003_022E"].fillna(0)
            + df["B15003_023E"].fillna(0)
            + df["B15003_024E"].fillna(0)
            + df["B15003_025E"].fillna(0)
        ) / df["B01003_001E"].replace(0, np.nan) * 100

        frames.append(df)
        time.sleep(0.8)  # gentle throttle

    if not frames:
        raise RuntimeError("No ACS data fetched; check API connectivity.")

    df_acs = pd.concat(frames, ignore_index=True)
    df_acs = df_acs.rename(columns=acs_vars)
    logger.info(f"Fetched ACS rows: {len(df_acs)}. Caching ...")
    df_acs.to_pickle(ACS_CACHE_PKL)
    return df_acs


def _load_zip_neighborhoods(csv_path: str) -> pd.DataFrame:
    """Return zip -> [{'community','neighborhood'}, ...] mapping DF."""
    if not os.path.exists(csv_path):
        logger.warning(f"Neighborhood CSV not found at {csv_path}; continuing without neighborhoods.")
        return pd.DataFrame(columns=["zip", "neighborhoods"])
    z = pd.read_csv(csv_path, dtype={"zip": str}, quotechar='"')
    if not {"zip", "community", "neighborhood"}.issubset(set(z.columns)):
        logger.warning("Neighborhood CSV missing required headers: zip, community, neighborhood.")
        return pd.DataFrame(columns=["zip", "neighborhoods"])
    out = (
        z.groupby("zip")
         .apply(lambda x: x[["community", "neighborhood"]].to_dict(orient="records"))
         .reset_index(name="neighborhoods")
    )
    return out


def _normalize_scores(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Min-max normalize with NaN safety."""
    for metric, direction in spec.items():
        col = df[metric]
        mn = col.min(skipna=True)
        mx = col.max(skipna=True)
        if pd.isna(mn) or pd.isna(mx) or mx == mn:
            df[f"{metric}_score"] = np.nan
            continue
        if direction == "direct":
            df[f"{metric}_score"] = (col - mn) / (mx - mn)
        else:
            df[f"{metric}_score"] = (mx - col) / (mx - mn)
    return df


# =========================
# Data preparation (startup)
# =========================
logger.info("=== Startup: loading/caching spatial layers ===")
t_start = time.time()

gdf_tracts = _load_or_build_tracts()        # Jax metro tracts only
gdf_zcta_fl = _load_or_build_zcta_fl()      # Florida-only ZCTAs (cached)
gdf_zcta_jax = _clip_zcta_to_jax(gdf_tracts, gdf_zcta_fl)  # FL ZCTAs intersecting metro footprint

logger.info("=== Loading/caching ACS ===")
df_acs = _fetch_or_load_acs()

logger.info("Merging ACS onto tracts ...")
# Ensure GEOID types align
gdf_tracts["GEOID"] = gdf_tracts["GEOID"].astype(str)
df_acs["GEOID"]     = df_acs["GEOID"].astype(str)
gdf_tracts = gdf_tracts.merge(df_acs, on="GEOID", how="left")

# Track county name for convenience
gdf_tracts["county_name"] = gdf_tracts["COUNTYFP"].map(COUNTY_NAMES)

# =========================
# Spatial join (tract centroids -> ZCTA)
# =========================
logger.info("Spatial join: tract centroids to filtered ZCTAs ...")
gdf_tracts = gdf_tracts.set_geometry("geometry")  # ensure
gdf_tracts["centroid"] = gdf_tracts.geometry.centroid
gdf_tracts_centroids = gdf_tracts.set_geometry("centroid")

# Use inner join to avoid ZCTAs outside our filtered set
joined = gpd.sjoin(
    gdf_tracts_centroids,
    gdf_zcta_jax[[ZCTA_FIELD, "geometry"]].set_geometry("geometry"),
    how="inner",
    predicate="intersects",
)

logger.info(f"Tract→ZCTA join rows: {len(joined)}")

# =========================
# Aggregate per ZCTA
# =========================
logger.info("Aggregating metrics per ZCTA ...")

# Clean sentinel negatives again (safety)
for c in ["median_rent", "median_income", "per_capita_income", "median_home_value", 
          "rent_pct_income", "poverty_count", "insured", "total_insured", "public_transit_pct", "employed"]:
    if c in joined.columns:
        joined[c] = joined[c].replace([-666666666, -999999999], np.nan)

# Build aggregation spec dynamically only for existing columns
agg_spec = {
    "total_population": "sum",
    "median_income": "mean",
    "per_capita_income": "mean",
    "poverty_count": "sum",
    "median_rent": "mean",
    "median_home_value": "mean",
    "rent_pct_income": "mean",
    "mean_commute_time": "mean",
    "public_transit_pct": "mean",
    "bachelors": "sum",
    "masters": "sum",
    "professional": "sum",
    "doctorate": "sum",
    "insured": "sum",
    "total_insured": "sum",
    "COUNTYFP": lambda s: list(pd.unique(s.dropna())),
    "county_name": lambda s: list(pd.unique(s.dropna())),
    "employed": "sum",
}

# Remove any None keys
agg_spec = {k: v for k, v in agg_spec.items() if v is not None}

df_zip_metrics = joined.groupby(ZCTA_FIELD, as_index=False).agg(agg_spec)

# Education %
edu_cols = [c for c in ["bachelors", "masters", "professional", "doctorate"] if c in df_zip_metrics.columns]
if edu_cols and "total_population" in df_zip_metrics.columns:
    df_zip_metrics["pct_college_or_higher"] = df_zip_metrics[edu_cols].sum(axis=1) / df_zip_metrics["total_population"] * 100
else:
    df_zip_metrics["pct_college_or_higher"] = np.nan


# Poverty %
df_zip_metrics["pct_poverty"] = df_zip_metrics["poverty_count"] / df_zip_metrics["total_population"] * 100

# Health / Insurance %
df_zip_metrics["pct_insured"] = df_zip_metrics["insured"] / df_zip_metrics["total_insured"] * 100

logger.info(f"Aggregated {len(df_zip_metrics)} ZCTAs with metrics.")

# Merge metrics back to ZCTA polygons (only the Jax-filtered FL set)
gdf_zcta_merged = gdf_zcta_jax.merge(df_zip_metrics, on=ZCTA_FIELD, how="left")

# =========================
# Compute total_area & population_density
# =========================
gdf_zcta_merged = gdf_zcta_merged.to_crs(epsg=3857)  # metric CRS for area calculation
gdf_zcta_merged["total_area"] = gdf_zcta_merged.geometry.area / 1e6  # m² → km²
gdf_zcta_merged = gdf_zcta_merged.to_crs(epsg=4326)  # back to WGS84
gdf_zcta_merged["population_density"] = (
    gdf_zcta_merged["total_population"] / gdf_zcta_merged["total_area"]
)

# =========================
# Neighborhoods (optional)
# =========================
zip_neigh = _load_zip_neighborhoods(NEIGHBORHOOD_CSV)  # columns: zip, neighborhoods(array)
if not zip_neigh.empty:
    zip_neigh["zip"] = zip_neigh["zip"].astype(str)
    gdf_zcta_merged[ZCTA_FIELD] = gdf_zcta_merged[ZCTA_FIELD].astype(str)
    gdf_zcta_merged = gdf_zcta_merged.merge(
        zip_neigh,
        left_on=ZCTA_FIELD,
        right_on="zip",
        how="left"
    )
else:
    gdf_zcta_merged["neighborhoods"] = None

# =========================
# Scores
# =========================
logger.info("Computing livability scores ...")

score_spec = {
    "median_rent": "inverse",
    "median_income": "direct",
    "mean_commute_time": "inverse",
    "pct_college_or_higher": "direct",
    "employed": "direct",
    "pct_insured": "direct",
    "pct_poverty": "inverse",
    "population_density": "direct",  # or "inverse" if you prefer lower density better
    "public_transit_pct": "direct",
}

# Example weights (sum to 1)
weights = {
    "median_rent_score": 0.1,
    "median_income_score": 0.15,
    "mean_commute_time_score": 0.1,
    "pct_college_or_higher_score": 0.15,
    "employed_score": 0.1,
    "pct_insured_score": 0.1,
    "pct_poverty_score": 0.15,
    "population_density_score": 0.05,
    "public_transit_pct_score": 0.1,
}

gdf_zcta_merged = _normalize_scores(gdf_zcta_merged, score_spec)
score_cols = list(weights.keys())
gdf_zcta_merged["livability_score"] = (
    gdf_zcta_merged[score_cols].mul(pd.Series(weights)).sum(axis=1, skipna=True) * 100
)

logger.info(f"Startup complete in {time.time()-t_start:.2f}s. Ready to serve.")

import json
from shapely.geometry import mapping, base

class ShapelyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, base.BaseGeometry):
            return mapping(obj)
        return super().default(obj)

# =========================
# FastAPI endpoints
# =========================
@app.get("/health")
async def health():
    return {"status": "ok", "tracts": int(len(gdf_tracts)), "zctas": int(len(gdf_zcta_merged))}

@app.get("/neighborhoods")
async def neighborhoods(include_geometry: bool = False):

    if include_geometry:
        df = gdf_zcta_merged.copy()
    else:
        # Present a clean JSON (keep keys, drop geometry)
        df = gdf_zcta_merged.drop(columns="geometry").copy()

    # Normalize output keys
    df = df.rename(columns={
        ZCTA_FIELD: "zip",
        "COUNTYFP": "county_fips",
        "county_name": "counties"
    })
    # Ensure lists
    if "counties" in df.columns:
        df["counties"] = df["counties"].apply(lambda v: v if isinstance(v, list) else ([] if pd.isna(v) else [v]))
    if "county_fips" in df.columns:
        df["county_fips"] = df["county_fips"].apply(lambda v: v if isinstance(v, list) else ([] if pd.isna(v) else [v]))
    if "neighborhoods" in df.columns:
        df["neighborhoods"] = df["neighborhoods"].apply(lambda v: v if isinstance(v, list) else ([] if pd.isna(v) else v))

    records = df.fillna("").to_dict(orient="records")
    return json.loads(json.dumps(records, sort_keys=True, cls=ShapelyEncoder))

