"""
Figure 9: Percentage of intraseasonal (20–100 day) SMAP soil moisture variance
relative to unfiltered variance for (a) May–October and (b) November–April.
"""
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style

# ============================================================
# 1. GLOBAL STYLE & COLORMAP
# ============================================================
apply_jgr_style(base_fontsize=13)
plt.rcParams["axes.linewidth"] = 1.2

ocean_temp_colors = [
    "#3b28cc",  # 0: deep blue-violet
    "#1e6be6",  # 5: royal blue
    "#10a388",  # 10: teal-green
    "#38b000",  # 15: bright green
    "#ffe600",  # 20: yellow
    "#ff8800",  # 25: orange
    "#e60000",  # 30: bright red
    "#a80000",  # 40: crimson
    "#590000",  # 50+: dark maroon
]
cmap_ocean_temp = mcolors.LinearSegmentedColormap.from_list("ocean_temp", ocean_temp_colors, N=256)

# ============================================================
# 2. LOAD & REGRID DATA
# ============================================================
ds_smap = xr.open_dataset(get_path("smap_clim_grid", "smap_clim_2015_2019_LST.nc"), decode_times=False)
ds_var = xr.open_dataset(get_path("intraseasonal_var", "variance_raw_data.nc"), decode_times=False)


def standardize_coords(da: xr.DataArray) -> xr.DataArray:
    rename_map = {}
    for dim in da.dims:
        if "lat" in dim.lower():
            rename_map[dim] = "lat"
        elif "lon" in dim.lower():
            rename_map[dim] = "lon"
    return da.rename(rename_map).squeeze()


sm_clim = standardize_coords(ds_smap["SM_CLIM"] if "SM_CLIM" in ds_smap else ds_smap[list(ds_smap.data_vars)[0]])
summer_raw = standardize_coords(ds_var["summer"] if "summer" in ds_var else ds_var["SUMMER"])
winter_raw = standardize_coords(ds_var["winter"] if "winter" in ds_var else ds_var["WINTER"])

summer_regrid = summer_raw.interp(lat=sm_clim.lat, lon=sm_clim.lon, method="linear")
winter_regrid = winter_raw.interp(lat=sm_clim.lat, lon=sm_clim.lon, method="linear")

# ============================================================
# 3. PLOTTING
# ============================================================
fig, axes = plt.subplots(
    nrows=1, ncols=2,
    figsize=(13.5, 4.6),
    subplot_kw={"projection": ccrs.PlateCarree()},
    gridspec_kw={"wspace": 0.06},
)

var_levels = np.arange(0, 50.1, 2)
panels = [
    (axes[0], summer_regrid, "(a) May–October", True),
    (axes[1], winter_regrid, "(b) November–April", False),
]

for ax, data, title_label, show_left in panels:
    ax.set_extent([90, 160, -19, 19], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.9, edgecolor="black", zorder=3)

    ax.set_xticks([90, 110, 130, 150], crs=ccrs.PlateCarree())
    ax.set_xticks(np.arange(90, 161, 10), minor=True, crs=ccrs.PlateCarree())
    ax.set_yticks([-10, 0, 10], crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(-15, 16, 5), minor=True, crs=ccrs.PlateCarree())

    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=False,
        linewidth=0.65, color="black", alpha=0.65, linestyle="--", zorder=4,
    )
    gl.xlocator = plt.FixedLocator(np.arange(90, 161, 10))
    gl.ylocator = plt.FixedLocator(np.arange(-15, 16, 5))

    ax.tick_params(
        axis="both", which="major", labelsize=15,
        labelleft=show_left, labelbottom=True,
        top=True, right=True, direction="out", length=4,
    )
    ax.tick_params(axis="both", which="minor", top=True, right=True, direction="out", length=2.5)

    cf = data.plot.contourf(
        ax=ax, transform=ccrs.PlateCarree(),
        levels=var_levels, cmap=cmap_ocean_temp, extend="max",
        add_colorbar=False, add_labels=False, zorder=2,
    )
    ax.text(0.0, 1.04, title_label, transform=ax.transAxes, fontsize=16, fontweight="bold")

# ============================================================
# 4. COLORBAR
# ============================================================
fig.canvas.draw()
pos_b = axes[1].get_position()
cbar_ax = fig.add_axes([pos_b.x1 + 0.015, pos_b.y0, 0.016, pos_b.height])
cbar = fig.colorbar(cf, cax=cbar_ax, ticks=np.arange(0, 51, 10))
cbar.set_label("Intraseasonal Variance (%)", fontsize=14, fontweight="bold")
cbar.ax.tick_params(labelsize=14)

out_png = FIG_DIR / "Figure9.png"
out_pdf = FIG_DIR / "Figure9.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_png} and {out_pdf}")
plt.show()
