"""
Verification script for Reviewer Comment RC9 (L. 305–308):
Directly tests whether Histosols (WRB code 14) and Nitisols (code 19) over
Sumatra/Borneo sustain higher dry-period SM and show a longer SM–precipitation
lag compared to well-drained soils (e.g., Cambisols code 6, Acrisols code 0).
"""
import numpy as np
import pandas as pd
import xarray as xr

from config import get_path

# 1. Load datasets
ds_soil = xr.open_dataset(get_path("wrb_soil", "WRB_MC_soiltype_0p1.nc"), decode_times=False)
ds_smap = xr.open_dataset(get_path("smap_daily", "SMAP_SM_2015_2022_daily.nc"))
ds_pr = xr.open_dataset(get_path("cmorph_daily", "CMORPH_0.25deg-DLY_2015_2022_MC.nc"))

soil = ds_soil["Band1"]
smap = ds_smap["SMAP"].rename({"TAXIS": "time", "LAT": "lat", "LON": "lon"})
pr = ds_pr["cmorph"]

for da in [smap, pr]:
    da["time"] = da["time"].dt.floor("D")

start, end = np.datetime64("2015-03-31"), np.datetime64("2022-07-31")
# Focus on Borneo & Sumatra (95E–120E, 5S–7N) where Histosols & Nitisols are highlighted (L. 305–308)
lat_slice, lon_slice = slice(-5, 7), slice(95, 120)

smap = smap.sel(time=slice(start, end), lat=lat_slice, lon=lon_slice)
pr = pr.sel(time=slice(start, end), lat=lat_slice, lon=lon_slice)
soil = soil.sel(lat=lat_slice, lon=lon_slice)

# Map WRB soil codes onto SMAP and CMORPH grids (nearest-neighbor preserves integer codes)
soil_on_smap = soil.interp(lat=smap["lat"], lon=smap["lon"], method="nearest")
soil_on_pr = soil.interp(lat=pr["lat"], lon=pr["lon"], method="nearest")

SOIL_GROUPS = {
    "Histosols (peat)": 14,
    "Nitisols (clay-rich)": 19,
    "Ferralsols": 10,
    "Cambisols (well-drained)": 6,
    "Acrisols": 0,
}

# Remove seasonal cycle or compute seasonal-cycle lag + daily-anomaly lag
print(f"{'Soil Type':<26} | {'N_pix':>6} | {'Mean SM':>8} | {'Dry-Mo SM':>9} | {'Amp(SM)':>8} | {'Daily Lag':>9} | {'Peak r':>6}")
print("-" * 88)

lags = np.arange(0, 31)  # SM lagging P by 0..30 days

for label, code in SOIL_GROUPS.items():
    m_sm = soil_on_smap == code
    m_pr = soil_on_pr == code
    n_pix = int(m_sm.sum().values)
    if n_pix < 10:
        print(f"{label:<26} | {n_pix:>6} | (too few pixels in domain)")
        continue

    sm_ts = smap.where(m_sm).mean(dim=["lat", "lon"]).to_series()
    pr_ts = pr.where(m_pr).mean(dim=["lat", "lon"]).to_series()

    # Align on common dates
    df = pd.DataFrame({"sm": sm_ts, "pr": pr_ts}).dropna()
    mean_sm = df["sm"].mean()

    # Monthly climatology: dry-period SM (lowest 3 rainfall months) & seasonal amplitude
    clim_m = df.groupby(df.index.month).mean()
    dry_months = clim_m["pr"].nsmallest(3).index
    dry_mo_names = ",".join(pd.Timestamp(2015, int(m), 1).strftime("%b") for m in sorted(dry_months))
    dry_sm = clim_m.loc[dry_months, "sm"].mean()
    sm_amp = clim_m["sm"].max() - clim_m["sm"].min()

    # 30-day smoothed daily cross-correlation to find lag (SM lagging P)
    sm_30 = df["sm"].rolling(30, center=True).mean()
    pr_30 = df["pr"].rolling(30, center=True).mean()
    corrs = [pr_30.corr(sm_30.shift(-lag)) for lag in lags]
    best_idx = int(np.nanargmax(corrs))
    best_lag = lags[best_idx]
    best_r = corrs[best_idx]

    print(f"{label:<26} | {n_pix:>6} | {mean_sm:8.3f} | {dry_sm:9.3f} ({dry_mo_names}) | {sm_amp:8.3f} | {best_lag:+6d} d | {best_r:6.2f}")
