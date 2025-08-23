from fastapi import FastAPI
from fastapi.responses import JSONResponse
import geopandas as gpd
import pandas as pd
import requests
import os
import numpy as np

app = FastAPI(title="Jacksonville Neighborhoods API")

# ------------------------
# 1. Load TIGER Shapefile
# ------------------------
shapefile_path = "~/Downloads/tl_2024_12_tract.shp"  # Adjust path
shapefile_path = os.path.expanduser(shapefile_path)
gdf = gpd.read_file(shapefile_path)
gdf = gdf[gdf['COUNTYFP'] == "031"]  # Duval County
gdf = gdf.to_crs(epsg=4326)

# ------------------------
# 2. Fetch ACS Data
# ------------------------
acs_vars = {
    # Basic demographics
    "B01003_001E": "total_population",
    "B19013_001E": "median_income",
    "B25064_001E": "median_rent",
    # Commuting
    "B08303_001E": "mean_commute_time",
    # Employment
    "B23025_003E": "labor_force",
    "B23025_005E": "employed",
    # Education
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

# Create GEOID
df_acs["GEOID"] = df_acs["state"] + df_acs["county"] + df_acs["tract"]

# Convert numeric columns
for col in acs_vars.keys():
    df_acs[col] = pd.to_numeric(df_acs[col], errors="coerce")

# Compute percent college or higher
df_acs["pct_college_or_higher"] = (
    df_acs["B15003_022E"] +
    df_acs["B15003_023E"] +
    df_acs["B15003_024E"] +
    df_acs["B15003_025E"]
) / df_acs["B01003_001E"] * 100

# Rename columns
df_acs = df_acs.rename(columns=acs_vars)

# ------------------------
# 3. Merge ACS with geometries
# ------------------------
gdf = gdf.merge(df_acs, on="GEOID", how="left")

# ------------------------
# 4. Compute geometry properties
# ------------------------
gdf["centroid_lon"] = gdf.centroid.x
gdf["centroid_lat"] = gdf.centroid.y
gdf["bbox"] = gdf.bounds.apply(lambda row: [row.minx, row.miny, row.maxx, row.maxy], axis=1)

# ------------------------
# 5. Compute normalized subscores and livability score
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

# ------------------------
# 6. Prepare GeoJSON response
# ------------------------
gdf_json = gdf.to_json()

# ------------------------
# 7. FastAPI endpoint
# ------------------------
@app.get("/neighborhoods")
async def neighborhoods():
    return JSONResponse(content=gdf_json)

