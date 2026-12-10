"""
Figure 13: Seasonal spatial composites of 20–100 day Lanczos bandpass-filtered
SMAP soil moisture anomalies for active OMI events (amplitude >= 1):
  - (a, d) MC MJO phases (OMI Phases 4–5)
  - (b, e) Non-MC MJO phases (OMI Phases 1–3 and 6–8)
  - (c, f) Difference (MJO minus Non-MJO)
Top row: Boreal Summer (May–October); Bottom row: Boreal Winter (November–April).
"""
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style
from mjo_utils import lanczos_bandpass_3d, load_omi

apply_jgr_style(base_fontsize=12)
plt.rcParams["axes.linewidth"] = 1.1

# -------------------------------
# 1. LOAD FULL MC SMAP & APPLY NORMALIZED 20–100d BANDPASS FILTER
# -------------------------------
smap_ds = xr.open_dataset(get_path("smap_daily", "SMAP_SM_2015_2022_daily.nc"))
smap_full = smap_ds["SMAP"].rename({"TAXIS": "time", "LAT": "lat", "LON": "lon"})
smap_full["time"] = smap_full["time"].dt.floor("D")

start, end = np.datetime64("2015-03-31"), np.datetime64("2022-07-31")
smap_full = smap_full.sel(time=slice(start, end), lat=slice(-20, 20), lon=slice(90, 160))

sm_bp_3d = lanczos_bandpass_3d(smap_full.values.astype(float))
dates = pd.to_datetime(smap_full["time"].values)
lats = smap_full["lat"].values
lons = smap_full["lon"].values

# -------------------------------
# 2. OMI PHASES & SEASONAL COMPOSITES
# -------------------------------
omi = load_omi(dates=dates)
p_use = omi["phase"].to_numpy()
a_use = omi["amp"].to_numpy()

months = dates.month.to_numpy()
summer = np.isin(months, [5, 6, 7, 8, 9, 10])
winter = np.isin(months, [11, 12, 1, 2, 3, 4])


def make_composites(season_mask: np.ndarray):
    active = (a_use >= 1.0) & season_mask
    mjo_mask = active & np.isin(p_use, [4, 5])
    non_mask = active & np.isin(p_use, [1, 2, 3, 6, 7, 8])
    mjo_comp = np.nanmean(sm_bp_3d[mjo_mask], axis=0)
    non_comp = np.nanmean(sm_bp_3d[non_mask], axis=0)
    return mjo_comp, non_comp, mjo_comp - non_comp


sum_mjo, sum_non, sum_diff = make_composites(summer)
win_mjo, win_non, win_diff = make_composites(winter)

# -------------------------------
# 3. PLOT FIGURE 13 (2x3)
# -------------------------------
panels = [
    (sum_mjo,  "(a) MJO (May–Oct)"),
    (sum_non,  "(b) Non-MJO (May–Oct)"),
    (sum_diff, "(c) MJO minus Non-MJO (May–Oct)"),
    (win_mjo,  "(d) MJO (Nov–Apr)"),
    (win_non,  "(e) Non-MJO (Nov–Apr)"),
    (win_diff, "(f) MJO minus Non-MJO (Nov–Apr)"),
]

fig, axes = plt.subplots(
    2, 3, figsize=(15.0, 6.8),
    subplot_kw={"projection": ccrs.PlateCarree()},
    gridspec_kw={"wspace": 0.08, "hspace": 0.22},
)

vmin, vmax = -0.015, 0.015
cmap = "BrBG"  # brown = dry/negative, teal-green = wet/positive

for idx, (ax, (field, title)) in enumerate(zip(axes.flat, panels)):
    row, col = divmod(idx, 3)
    ax.set_extent([90, 160, -20, 20], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="black")

    im = ax.pcolormesh(
        lons, lats, field, cmap=cmap, vmin=vmin, vmax=vmax,
        transform=ccrs.PlateCarree(), shading="auto",
    )

    ax.set_xticks([90, 110, 130, 150], crs=ccrs.PlateCarree())
    ax.set_yticks([-10, 0, 10], crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(
        axis="both", labelsize=18,
        labelleft=(col == 0), #labelbottom=(row == 1),
        top=False, right=False, direction="out",
    )
    ax.set_title(title, fontsize=16, fontweight="bold", loc="left", pad=6)

fig.canvas.draw()
pos_top = axes[0, 2].get_position()
pos_bot = axes[1, 2].get_position()
cbar_ax = fig.add_axes([pos_top.x1 + 0.015, pos_bot.y0, 0.016, pos_top.y1 - pos_bot.y0])
cbar = fig.colorbar(im, cax=cbar_ax, extend="both", ticks=[-0.015, -0.010, -0.005, 0.0, 0.005, 0.010, 0.015])
cbar.set_label(r"20–100 day SM Anomaly ($\mathrm{m^3\,m^{-3}}$)", fontsize=13, fontweight="bold")
cbar.ax.tick_params(labelsize=15)

out_png = FIG_DIR / "Figure13.png"
out_pdf = FIG_DIR / "Figure13.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_png} and {out_pdf}")
plt.show()
