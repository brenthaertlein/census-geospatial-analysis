import os
import zipfile
import requests
import geopandas as gpd
import pandas as pd
import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse

app = FastAPI(title="Jacksonville Neighborhoods API")

# ------------------------
# 1. Paths and TIGER URL
# ------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# TIGER/Line shapefile for Duval County tracts, 2024
# Replace <URL> with actual TIGER ZIP for tracts
TIGER_ZIP_URL = "https://www2.census.gov/geo/tiger/TIGER2024/TRACT/tl_2024_12031_tract.zip"
ZIP_PATH = os.path.join(DATA_DIR, "tl_2024_12031_tract.zip")
SHAPEFILE_PATH = os.path.join(DATA_DIR, "tl_2024_12031_tract.shp")

# Download if not exists
if not os.path.exists(SHAPEFILE_PATH):
    print("Downloading TIGER shapefile...")
    r = requests.get(TIGER_ZIP_URL)
    with open(ZIP_PATH, "wb") as f:
        f.write(r.content)
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)
    print("Shapefile downloaded and extracted.")

# ------------------------
# 2. Load shapefile
# ------------------------
gdf = gpd.read_file(SHAPEFILE_PATH)
gdf = gdf.to_crs(epsg=4326)

# ------------------------
# 3. Fetch ACS data
# ------------------------
acs_vars = {
    "B01003_001E": "total_population",
    "B19013_001E": "median_income",
    "B25064_001E": "median_rent",
    "B08303_001E": "mean_commute_time",
    "B23025_003E": "labor_force",
    "B23025_005E": "employed",
    "B15003_022E": "bachelors",
    "B15003_023E": "masters",
    "B15003_024E": "professional",
    "B15003_025E": "doctorate"
}

state_fips = "12"
county_fips = "031"
vars_str = ",".join(acs_vars.keys())
url = f"https://api.census.gov/data/2023/acs/acs5?get={vars_str}&for=tract:*&in=state:{state_fips}+county:{county_fips}"
r = requests.get(url)
data = r.json()
columns = data[0]
df_acs = pd.DataFrame(data[1:], columns=columns)
df_acs["GEOID"] = df_acs["state"] + df_acs["county"] + df_acs["tract"]
for col in acs_vars.keys():
    df_acs[col] = pd.to_numeric(df_acs[col], errors="coerce")
df_acs["pct_college_or_higher"] = (
    df_acs["B15003_022E"] + df_acs["B15003_023E"] +
    df_acs["B15003_024E"] + df_acs["B15003_025E"]
) / df_acs["B01003_001E"] * 100
df_acs = df_acs.rename(columns=acs_vars)

# Merge
gdf = gdf.merge(df_acs, on="GEOID", how="left")

# ------------------------
# 4. Compute geometry properties
# ------------------------
gdf["centroid_lon"] = gdf.centroid.x
gdf["centroid_lat"] = gdf.centroid.y
gdf["bbox"] = gdf.bounds.apply(lambda row: [row.minx, row.miny, row.maxx, row.maxy], axis=1)

# ------------------------
# 5. Normalize metrics and compute livability
# ------------------------
metrics = {
    "median_rent": "inverse",
    "median_income": "direct",
    "mean_commute_time": "inverse",
    "pct_college_or_higher": "direct",
    "employed": "direct"
}

for metric, direction in metrics.items():
    min_val = gdf[metric].min()
    max_val = gdf[metric].max()
    if direction == "direct":
        gdf[f"{metric}_score"] = (gdf[metric] - min_val) / (max_val - min_val)
    else:
        gdf[f"{metric}_score"] = (max_val - gdf[metric]) / (max_val - min_val)

weights = {f"{m}_score": 0.2 for m in metrics.keys()}
gdf["livability_score"] = sum(gdf[col] * w for col, w in weights.items()) * 100

# Prepare GeoJSON
gdf_json = gdf.to_json()

# ------------------------
# 6. FastAPI endpoint
# ------------------------
@app.get("/neighborhoods")
async def neighborhoods():
    return JSONResponse(content=gdf_json)

