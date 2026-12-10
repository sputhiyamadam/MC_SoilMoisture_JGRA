"""
Figure 12: Boreal winter (Nov–Apr) and boreal summer (May–Oct) composites of
20–100 day bandpass-filtered CMORPH precipitation and SMAP soil moisture anomalies
across active OMI phases (1–8, amplitude >= 1) over the equatorial MC (95°–140°E, 10°S–10°N).
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import t
import matplotlib.pyplot as plt

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style
from mjo_utils import lanczos_bandpass_1d, load_omi

apply_jgr_style(base_fontsize=15)
plt.rcParams["axes.linewidth"] = 1.1

# -------------------------------
# 1. LOAD DATA & APPLY NORMALIZED 20–100d BANDPASS FILTER
# -------------------------------
smap_ds = xr.open_dataset(get_path("smap_daily", "SMAP_SM_2015_2022_daily.nc"))
cmorph_ds = xr.open_dataset(get_path("cmorph_daily", "CMORPH_0.25deg-DLY_2015_2022_MC.nc"))

smap = smap_ds["SMAP"].rename({"TAXIS": "time", "LAT": "lat", "LON": "lon"})
pr = cmorph_ds["cmorph"]

for da in [smap, pr]:
    da["time"] = da["time"].dt.floor("D")

start, end = np.datetime64("2015-03-31"), np.datetime64("2022-07-31")
smap = smap.sel(time=slice(start, end), lat=slice(-10, 10), lon=slice(95, 140))
pr = pr.sel(time=slice(start, end), lat=slice(-10, 10), lon=slice(95, 140))

# Mask CMORPH to land pixels matching SMAP
smap_land = smap.notnull().any(dim="time").astype(float)
pr_land_mask = smap_land.interp(lat=pr["lat"], lon=pr["lon"], method="nearest") > 0.5

sm_ts = smap.mean(dim=["lat", "lon"]).values.astype(float)
pr_ts = pr.where(pr_land_mask).mean(dim=["lat", "lon"]).values.astype(float)
dates = pd.to_datetime(smap["time"].values)

sm_bp = lanczos_bandpass_1d(sm_ts)
pr_bp = lanczos_bandpass_1d(pr_ts)

omi = load_omi(dates=dates)
omi_phase = omi["phase"].to_numpy()
omi_amp = omi["amp"].to_numpy()

months = dates.month.to_numpy()
winter = np.isin(months, [11, 12, 1, 2, 3, 4])
summer = np.isin(months, [5, 6, 7, 8, 9, 10])
phases = np.arange(1, 9)


def phase_composite(ts_vals: np.ndarray, season_mask: np.ndarray):
    mean_anom, ci_low, ci_high = [], [], []
    for p in phases:
        idx = (omi_phase == p) & (omi_amp >= 1.0) & season_mask
        sample = ts_vals[idx]
        sample = sample[~np.isnan(sample)]
        if len(sample) < 5:
            mean_anom.append(np.nan); ci_low.append(np.nan); ci_high.append(np.nan)
            continue
        m = np.mean(sample)
        se = np.std(sample, ddof=1) / np.sqrt(len(sample))
        tcrit = t.ppf(0.975, len(sample) - 1)
        mean_anom.append(m)
        ci_low.append(m - tcrit * se)
        ci_high.append(m + tcrit * se)
    return np.array(mean_anom), np.array(ci_low), np.array(ci_high)


# -------------------------------
# 2. PLOT FIGURE 12 (Aligned dual ticks, 15 pt fonts, unclipped y-limits)
# -------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"wspace": 0.36})

COLOR_PR = "#1f77b4"
COLOR_SM = "#d95f02"

seasons = [
    ("(a) Boreal Winter (Nov–Apr)", winter),
    ("(b) Boreal Summer (May–Oct)", summer),
]

# Proportional 1:4 limits and identical 7-tick grids so left & right ticks align
PR_LIM = (-3.0, 3.0)
PR_TICKS = [-3, -2, -1, 0, 1, 2, 3]

SM_LIM = (-12.0, 12.0)
SM_TICKS = [-12, -8, -4, 0, 4, 8, 12]

for ax1, (title, smask) in zip(axes, seasons):
    pr_m, pr_lo, pr_hi = phase_composite(pr_bp, smask)
    sm_m, sm_lo, sm_hi = phase_composite(sm_bp, smask)

    l1 = ax1.plot(phases, pr_m, "o-", color=COLOR_PR, linewidth=2.2, markersize=6.5, label="Precipitation")
    ax1.fill_between(phases, pr_lo, pr_hi, color=COLOR_PR, alpha=0.20)
    ax1.axhline(0, color="k", linestyle="--", linewidth=0.9)
    
    ax1.set_xticks(phases)
    ax1.set_ylim(PR_LIM)
    ax1.set_yticks(PR_TICKS)
    ax1.set_xlabel("OMI Phase", fontsize=15, fontweight="bold")
    ax1.set_ylabel(r"Precipitation Anomaly ($\mathrm{mm\,day^{-1}}$)", color=COLOR_PR, fontsize=15, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=15)
    ax1.tick_params(axis="y", colors=COLOR_PR, labelsize=15)
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    l2 = ax2.plot(phases, sm_m * 1e3, "s-", color=COLOR_SM, linewidth=2.2, markersize=6.5, label="Soil Moisture")
    ax2.fill_between(phases, sm_lo * 1e3, sm_hi * 1e3, color=COLOR_SM, alpha=0.20)
    
    ax2.set_ylim(SM_LIM)
    ax2.set_yticks(SM_TICKS)
    ax2.set_ylabel(r"Soil Moisture Anomaly ($\times 10^{-3}\,\mathrm{m^3\,m^{-3}}$)", color=COLOR_SM, fontsize=15, fontweight="bold")
    ax2.tick_params(axis="y", colors=COLOR_SM, labelsize=15)

    ax1.set_title(title, fontsize=16, fontweight="bold", pad=10)

    lines = l1 + l2
    ax1.legend(
        lines, [l.get_label() for l in lines],
        loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=12
    )

plt.savefig(FIG_DIR / "Figure12.png", dpi=300, bbox_inches="tight")
plt.savefig(FIG_DIR / "Figure12.pdf", bbox_inches="tight")
print(f"Saved {FIG_DIR / 'Figure12.png'} and {FIG_DIR / 'Figure12.pdf'}")
plt.show()

