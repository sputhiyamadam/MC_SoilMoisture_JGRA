"""
Figure 10:
  (a) 20–100 day Lanczos bandpass-filtered area-averaged land-only SMAP SM and
      CMORPH precipitation over the Maritime Continent (90°E–160°E, 20°S–20°N).
  (b) Lead–lag correlation across Full MC (20°S–20°N), Equatorial MC (10°S–10°N),
      Northern MC (0°–10°N), and Southern MC (10°S–0°).
"""
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style
from mjo_utils import lanczos_bandpass_1d

apply_jgr_style(base_fontsize=12)
plt.rcParams["axes.linewidth"] = 1.1

# -------------------------------
# 1. LOAD DATA & BUILD LAND MASK
# -------------------------------
smap_ds = xr.open_dataset(get_path("smap_daily", "SMAP_SM_2015_2022_daily.nc"))
cmorph_ds = xr.open_dataset(get_path("cmorph_daily", "CMORPH_0.25deg-DLY_2015_2022_MC.nc"))

smap_all = smap_ds["SMAP"].rename({"TAXIS": "time", "LAT": "lat", "LON": "lon"})
pr_all = cmorph_ds["cmorph"]

for da in [smap_all, pr_all]:
    da["time"] = da["time"].dt.floor("D")

start, end = np.datetime64("2015-03-31"), np.datetime64("2022-07-31")
smap_all = smap_all.sel(time=slice(start, end), lat=slice(-20, 20), lon=slice(90, 160))
pr_all = pr_all.sel(time=slice(start, end), lat=slice(-20, 20), lon=slice(90, 160))

# Mask CMORPH to land pixels matching SMAP
smap_land = smap_all.notnull().any(dim="time").astype(float)
pr_land_mask = smap_land.interp(lat=pr_all["lat"], lon=pr_all["lon"], method="nearest") > 0.5
pr_all_land = pr_all.where(pr_land_mask)

dates = pd.to_datetime(smap_all["time"].values)

# -------------------------------
# 2. REGIONAL LEAD–LAG CORRELATIONS
#    Negative lag = SM lags P | Positive lag = SM leads P
# -------------------------------
REGIONS = {
    "Full MC (20°S–20°N)":    (-20, 20),
    "Equatorial (10°S–10°N)": (-10, 10),
    "NH (0°–10°N)":           (0, 10),
    "SH (10°S–0°)":           (-10, 0),
}

lags = np.arange(-25, 26)
results = {}

print(f"{'Region':<25} | {'Peak + (SM lags P)':<22} | {'Peak - (SM leads P)':<22}")
print("-" * 75)

for name, (lat_min, lat_max) in REGIONS.items():
    sm_reg = smap_all.sel(lat=slice(lat_min, lat_max)).mean(dim=["lat", "lon"]).values.astype(float)
    pr_reg = pr_all_land.sel(lat=slice(lat_min, lat_max)).mean(dim=["lat", "lon"]).values.astype(float)

    sm_bp = lanczos_bandpass_1d(sm_reg)
    pr_bp = lanczos_bandpass_1d(pr_reg)

    s_sm, s_pr = pd.Series(sm_bp), pd.Series(pr_bp)
    corrs = np.array([s_sm.shift(lag).corr(s_pr) for lag in lags])

    lag_pos, r_pos = int(lags[np.nanargmax(corrs)]), float(np.nanmax(corrs))
    lag_neg, r_neg = int(lags[np.nanargmin(corrs)]), float(np.nanmin(corrs))

    results[name] = {
        "sm_bp": sm_bp, "pr_bp": pr_bp, "corrs": corrs,
        "lag_pos": lag_pos, "r_pos": r_pos, "lag_neg": lag_neg, "r_neg": r_neg,
    }
    print(f"{name:<25} | lag {lag_pos:+3d} d (r = {r_pos:+.3f}) | lag {lag_neg:+3d} d (r = {r_neg:+.3f})")

# -------------------------------
# 3. PLOT FIGURE 10 (Peak lines + outside-right legend with latitude bands)
# -------------------------------
fig = plt.figure(figsize=(13.2, 8.6))

# Panel (a): Full-width top panel
ax1 = fig.add_axes([0.08, 0.57, 0.84, 0.35])
ax1_r = ax1.twinx()

ax1.set_zorder(ax1_r.get_zorder() + 1)
ax1.patch.set_visible(False)

COLOR_PR = "#C84B61"   # Muted rose-crimson
COLOR_SM = "#006D9C"   # Deep ocean teal-blue

full_res = results["Full MC (20°S–20°N)"]
ax1_r.plot(dates, full_res["pr_bp"], color=COLOR_PR, linewidth=1.2, alpha=0.9)
ax1.plot(dates, full_res["sm_bp"], color=COLOR_SM, linewidth=1.4)

ax1.axhline(0, color="gray", linestyle="--", linewidth=0.7, alpha=0.5)
ax1.set_ylabel(r"Soil Moisture ($\mathrm{m^3\,m^{-3}}$)", color="black", fontsize=16, fontweight="bold")
ax1_r.set_ylabel(r"Precipitation ($\mathrm{mm\,day^{-1}}$)", color="black", fontsize=16, fontweight="bold")

ax1.set_ylim(-0.04, 0.04)
ax1.set_yticks([-0.04, -0.02, 0.00, 0.02, 0.04])
ax1_r.set_ylim(-3.2, 3.2)
ax1_r.set_yticks([-3, -2, -1, 0, 1, 2, 3])

# X-axis formatting: J S D M ticks + centered Year labels below
ax1.set_xlim(pd.Timestamp("2015-03-31"), pd.Timestamp("2022-07-31"))
q_ticks = pd.date_range("2015-06-01", "2022-06-01", freq="3MS")
ax1.set_xticks(q_ticks)
ax1.set_xticklabels([d.strftime("%b")[0] for d in q_ticks], fontsize=12, fontweight="bold")
ax1.tick_params(axis="y", labelsize=18, direction="in", length=5)
ax1.tick_params(axis="x", top=True, direction="in", length=5)
ax1_r.tick_params(axis="y", labelsize=18, direction="in", length=5)

for yr in range(2015, 2023):
    yr_mid = pd.Timestamp(f"{yr}-07-01")
    if pd.Timestamp("2015-03-31") <= yr_mid <= pd.Timestamp("2022-07-31"):
        ax1.text(
            yr_mid, -0.15, str(yr),
            transform=ax1.get_xaxis_transform(),
            ha="center", va="top", fontsize=15, fontweight="bold"
        )

ax1.set_title("(a) 20–100 day bandpass-filtered timeseries", fontsize=18, fontweight="bold", loc="left", pad=10)

# Bold inline color-coded labels (16 pt)
bbox_clean = dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
ax1.text(0.71, 0.85, "Precipitation", transform=ax1.transAxes, color=COLOR_PR, fontsize=16, fontweight="bold", bbox=bbox_clean)
ax1.text(0.90, 0.85, "SM", transform=ax1.transAxes, color=COLOR_SM, fontsize=16, fontweight="bold", bbox=bbox_clean)

# Panel (b): Compact correlation box with outside-right legend
ax2 = fig.add_axes([0.13, 0.08, 0.50, 0.36])

styles = {
    "Full MC (20°S–20°N)":    {"color": "#005070", "lw": 2.6, "ls": "-"},
    "Equatorial (10°S–10°N)": {"color": "#009E73", "lw": 2.2, "ls": "--"},
    "NH (0°–10°N)":           {"color": "#D55E00", "lw": 2.2, "ls": "-."},
    "SH (10°S–0°)":           {"color": "#CC3366", "lw": 2.2, "ls": ":"},
}

for name, res in results.items():
    st = styles[name]
    ax2.plot(lags, res["corrs"], label=name, color=st["color"], linewidth=st["lw"], linestyle=st["ls"], zorder=3)

# Zero crosshairs & vertical dashed red peak lines at lag = -4 and lag = +13
ax2.axhline(0, color="black", linewidth=1.2, zorder=2)
ax2.axvline(0, color="black", linewidth=1.2, zorder=2)
ax2.axvline(-4, color="#8B0000", linestyle="--", linewidth=1.6, zorder=2)
ax2.axvline(13, color="#8B0000", linestyle="--", linewidth=1.6, zorder=2)

ax2.set_xlim(-25, 25)
ax2.set_xticks([-20, -10, 0, 10, 20])
ax2.set_xticks(np.arange(-25, 26, 5), minor=True)

ax2.set_ylim(-1.0, 1.0)
ax2.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
ax2.set_yticks(np.arange(-1.0, 1.01, 0.25), minor=True)

ax2.grid(True, which="both", linestyle="--", linewidth=0.6, color="black", alpha=0.4, zorder=1)
ax2.tick_params(axis="both", which="major", labelsize=18, top=True, right=True, direction="in", length=5)
ax2.tick_params(axis="both", which="minor", top=True, right=True, direction="in", length=3)

ax2.set_xlabel("Lag (days)", fontsize=16, fontweight="bold")
ax2.set_ylabel("Correlation", fontsize=16, fontweight="bold")
ax2.set_title("(b) Lead–Lag Correlation", fontsize=18, fontweight="bold", loc="left", pad=10)

# Clean outside-right legend with latitude bands at 15 pt
ax2.legend(
    loc="center left",
    bbox_to_anchor=(1.03, 0.5),
    fontsize=15,
    frameon=False,
    handlelength=2.2,
    labelspacing=0.9
)

out_png = FIG_DIR / "Figure10.png"
out_pdf = FIG_DIR / "Figure10.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_png} and {out_pdf}")
plt.show()

