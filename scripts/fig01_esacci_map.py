"""
Figure 1: Global annual mean ESA CCI soil moisture (2015–2022) with Maritime
Continent study domain (red box) and Sumatra in-situ station inset (black box).
"""
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from shapely.geometry import box
from cartopy.feature import ShapelyFeature

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style

# -------------------------------
# 1. LOAD DATA
# -------------------------------
esa_file = get_path("esa_cci", "ESA_CCI_C3S_SM_2015_2022_ymonmean.nc")
ds = xr.open_dataset(esa_file)
sm_mean = ds["sm"].mean(dim="time")

# Study domain box (90E–160E, 20S–20N) & Sumatra inset box
mc_box = ShapelyFeature(
    [box(90, -20, 160, 20)],
    ccrs.PlateCarree(),
    edgecolor="red",
    facecolor="none",
    linewidth=1.2,
)
inset_box = ShapelyFeature(
    [box(95, -4, 110, 4)],
    ccrs.PlateCarree(),
    edgecolor="black",
    facecolor="none",
    linewidth=1.2,
)

# -------------------------------
# 2. GLOBAL FONT & SIZE SETTINGS
# -------------------------------
apply_jgr_style(base_fontsize=15)
fig = plt.figure(figsize=(12, 5.5))

# -------------------------------
# 3. MAIN MAP PANEL
# -------------------------------
ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
ax.set_global()
ax.add_feature(cfeature.COASTLINE, linewidth=0.4)
ax.add_feature(cfeature.BORDERS, linewidth=0.3)

gl = ax.gridlines(
    draw_labels=True, dms=True, x_inline=False, y_inline=False,
    linewidth=0.5, color="gray", alpha=0.5,
)
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {"size": 15}
gl.ylabel_style = {"size": 15}

# Non-white dry-to-wet colormap so white land pixels clearly indicate missing retrievals
sm_cmap = mcolors.LinearSegmentedColormap.from_list(
    "dry_to_wet", ["#d9b382", "#a6d96a", "#1a9850", "#005a32", "#08306b"]
)

im = sm_mean.plot(
    ax=ax,
    transform=ccrs.PlateCarree(),
    cmap=sm_cmap,
    robust=False,
    vmin=0,
    vmax=0.35,
    cbar_kwargs={
        "label": r"Soil Moisture ($\mathrm{m^3\,m^{-3}}$)",
        "shrink": 0.4,
        "orientation": "horizontal",
        "pad": 0.08,
    },
)
im.colorbar.set_label(r"Soil Moisture ($\mathrm{m^3\,m^{-3}}$)", fontsize=14)
im.colorbar.ax.tick_params(labelsize=12)

ax.add_feature(mc_box)
ax.add_feature(inset_box)
ax.set_title("ESA CCI Soil Moisture (2015–2022)", fontsize=16, pad=12)

# -------------------------------
# 4. INSET MAP PANEL (Sumatra BRG/SESAME stations)
# -------------------------------
station_lats = [-2.12, -1.71, -1.44]
station_lons = [104.05, 103.88, 103.97]

axins = fig.add_axes([0.725, 0.05, 0.22, 0.42], projection=ccrs.PlateCarree())
axins.set_extent([95, 110, -4, 4], crs=ccrs.PlateCarree())
axins.add_feature(cfeature.LAND, facecolor="white", edgecolor="black", linewidth=0.5)
axins.add_feature(cfeature.COASTLINE, linewidth=0.5)
axins.add_feature(cfeature.BORDERS, linewidth=0.3)

sm_mean.plot(
    ax=axins,
    transform=ccrs.PlateCarree(),
    cmap=sm_cmap,
    vmin=0,
    vmax=0.35,
    add_colorbar=False,
)

gl1 = axins.gridlines(
    draw_labels=True, dms=True, x_inline=False, y_inline=False,
    linewidth=0.5, color="gray", alpha=0.5,
)
gl1.top_labels = False
gl1.right_labels = False
gl1.xlocator = mticker.FixedLocator([96, 100, 104, 108])
gl1.ylocator = mticker.FixedLocator([-3, -1, 1, 3])
gl1.xlabel_style = {"size": 11}
gl1.ylabel_style = {"size": 11}

axins.scatter(
    station_lons, station_lats,
    transform=ccrs.PlateCarree(),
    s=25, facecolor="red", edgecolor="black", linewidth=0.5, zorder=10,
)

# Save without plt.tight_layout() to avoid inset Axes incompatibility warning
out_file = FIG_DIR / "Figure1.png"
plt.savefig(out_file, dpi=300, bbox_inches="tight")
print(f"Saved {out_file}")
plt.show()
