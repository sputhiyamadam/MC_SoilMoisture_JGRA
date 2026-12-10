"""
Figure 4: Spatial distribution of seasonal cycle departures from the annual mean
for (a–d) CMORPH precipitation and (e–h) SMAP L4 soil moisture (2015–2022).
"""
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style

# Use BrBG (colorblind-friendly brown-dry to teal-wet); switch to cmocean.cm.curl_r if preferred
cmap_div = plt.get_cmap("BrBG")

# ============================================================
# 1. GLOBAL FONT SETTINGS
# ============================================================
apply_jgr_style(base_fontsize=12)

# ============================================================
# 2. LOAD & PREPARE DATA
# ============================================================
ds_smap = xr.open_dataset(get_path("smap_ymon", "smap_2015_2022_ymon.nc"), decode_times=False)
ds_cmorph = xr.open_dataset(get_path("cmorph_clim", "CMORPH_0.25_2015_2022_ymonmean.nc"), decode_times=False)

cmorph = ds_cmorph["cmorph"]
sm = ds_smap["sm_clim"]


def standardize_coords(da: xr.DataArray) -> xr.DataArray:
    rename_map = {}
    for dim in da.dims:
        if "lat" in dim.lower():
            rename_map[dim] = "lat"
        elif "lon" in dim.lower():
            rename_map[dim] = "lon"
        elif "time" in dim.lower():
            rename_map[dim] = "time"
    return da.rename(rename_map)


cmorph = standardize_coords(cmorph)
sm = standardize_coords(sm)

# Regrid SMAP onto CMORPH spatial grid
sm_regridded = sm.interp(lat=cmorph.lat, lon=cmorph.lon, method="linear")


def get_seasonal_anomalies(da: xr.DataArray):
    ann_mean = da.mean(dim="time")
    djf = da.isel(time=[11, 0, 1]).mean(dim="time") - ann_mean
    mam = da.isel(time=[2, 3, 4]).mean(dim="time") - ann_mean
    jja = da.isel(time=[5, 6, 7]).mean(dim="time") - ann_mean
    son = da.isel(time=[8, 9, 10]).mean(dim="time") - ann_mean
    return [djf, mam, jja, son]


precip_anoms = get_seasonal_anomalies(cmorph)
sm_anoms = get_seasonal_anomalies(sm_regridded)

# ============================================================
# 3. PLOTTING (Compact 2 Rows x 4 Columns)
# ============================================================
fig, axes = plt.subplots(
    nrows=2, ncols=4,
    figsize=(14.5, 5.1),
    subplot_kw={"projection": ccrs.PlateCarree()},
    gridspec_kw={"wspace": 0.09, "hspace": 0.34},
)

seasons = ["DJF", "MAM", "JJA", "SON"]
panel_labels_row1 = ["(a)", "(b)", "(c)", "(d)"]
panel_labels_row2 = ["(e)", "(f)", "(g)", "(h)"]

precip_levels = np.arange(-8, 8.1, 1)
sm_levels = np.arange(-0.1, 0.101, 0.02)


def setup_map_axes(ax, show_left=False, show_bottom=False):
    ax.set_extent([90, 160, -20, 20], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="black")

    ax.set_xticks([90, 110, 130, 150], crs=ccrs.PlateCarree())
    ax.set_yticks([-10, 0, 10], crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())

    ax.tick_params(
        axis="both", which="major", labelsize=12.5,
        labelleft=show_left, labelbottom=show_bottom,
        top=False, right=False, direction="out",
    )
    for spine in ax.spines.values():
        spine.set_linewidth(1.1)


# --- Row 1: CMORPH Precipitation Anomalies ---
for col in range(4):
    ax = axes[0, col]
    setup_map_axes(ax, show_left=(col == 0), show_bottom=False)
    cf1 = precip_anoms[col].plot.contourf(
        ax=ax, transform=ccrs.PlateCarree(),
        levels=precip_levels, cmap=cmap_div, extend="both",
        add_colorbar=False, add_labels=False,
    )
    ax.text(0.0, 1.03, panel_labels_row1[col], transform=ax.transAxes, fontsize=14, fontweight="bold")
    ax.text(137, 14.5, seasons[col], transform=ccrs.PlateCarree(), fontsize=14, fontweight="bold")

# --- Row 2: SMAP Soil Moisture Anomalies ---
for col in range(4):
    ax = axes[1, col]
    setup_map_axes(ax, show_left=(col == 0), show_bottom=True)
    cf2 = sm_anoms[col].plot.contourf(
        ax=ax, transform=ccrs.PlateCarree(),
        levels=sm_levels, cmap=cmap_div, extend="both",
        add_colorbar=False, add_labels=False,
    )
    ax.text(0.0, 1.03, panel_labels_row2[col], transform=ax.transAxes, fontsize=14, fontweight="bold")
    ax.text(137, 14.5, seasons[col], transform=ccrs.PlateCarree(), fontsize=14, fontweight="bold")

# ============================================================
# 4. CENTERED ROW TITLES & COMPACT COLORBARS
# ============================================================
fig.subplots_adjust(left=0.05, right=0.91, top=0.88, bottom=0.09)

x_center = (axes[0, 0].get_position().x0 + axes[0, 3].get_position().x1) / 2

pos1 = axes[0, 3].get_position()
fig.text(
    x_center, pos1.y1 + 0.045,
    r"Precipitation ($\mathrm{mm\,day^{-1}}$)",
    ha="center", va="bottom", fontsize=15, fontweight="bold",
)

pos2 = axes[1, 3].get_position()
fig.text(
    x_center, pos2.y1 + 0.045,
    r"Soil Moisture ($\mathrm{m^3\,m^{-3}}$)",
    ha="center", va="bottom", fontsize=15, fontweight="bold",
)

cbar_ax1 = fig.add_axes([pos1.x1 + 0.015, pos1.y0 + 0.03, 0.014, pos1.height - 0.06])
cbar1 = fig.colorbar(cf1, cax=cbar_ax1, ticks=[-8, -4, 0, 4, 8])
cbar1.ax.tick_params(labelsize=13)

cbar_ax2 = fig.add_axes([pos2.x1 + 0.015, pos2.y0 + 0.03, 0.014, pos2.height - 0.06])
cbar2 = fig.colorbar(cf2, cax=cbar_ax2, ticks=[-0.1, 0.0, 0.1])
cbar2.ax.tick_params(labelsize=13)

out_png = FIG_DIR / "Figure4.png"
out_pdf = FIG_DIR / "Figure4.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_png} and {out_pdf}")
plt.show()
