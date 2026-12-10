"""
Figure 3: Annual mean (a) CMORPH precipitation, (b) ETOPO1 topography,
(c) SMAP L4 soil moisture, (d) MODIS EVI, and (e) WRB soil types over
the Maritime Continent (2015–2022).
"""
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style

# -------------------------------
# 1. LOAD DATA
# -------------------------------
ds_etopo = xr.open_dataset(get_path("etopo_mc", "etopo1_MC.nc"), decode_times=False)
ds_cmorph = xr.open_dataset(get_path("cmorph_clim", "CMORPH_0.25_2015_2022_ymonmean.nc"))
ds_smap = xr.open_dataset(get_path("smap_clim", "smap_clim_2015_2022.nc"), decode_times=False)
ds_evi = xr.open_dataset(get_path("modis_evi", "MODIS_EVI_2015_2023.nc"), decode_times=False)
ds_soil = xr.open_dataset(get_path("wrb_soil", "WRB_MC_soiltype_0p1.nc"), decode_times=False)

soil = ds_soil["Band1"]
smap = ds_smap["sm_clim"].mean(dim="time")
precip = ds_cmorph["cmorph"].mean(dim="time")
evi = ds_evi["EVI"].mean(dim="TIME") / 10000.0
topo = ds_etopo["B_BATHY"].mean(dim="TIME") * 1e-3  # m -> km

soil_lat, soil_lon = ds_soil["lat"], ds_soil["lon"]
smap_lat, smap_lon = ds_smap["lat"], ds_smap["lon"]
precip_lat, precip_lon = ds_cmorph["lat"], ds_cmorph["lon"]
evi_lat, evi_lon = ds_evi["LAT1401_2201"], ds_evi["LON5401_6801"]
topo_lat, topo_lon = ds_etopo["LAT4201_6601"], ds_etopo["LON16201_20401"]

# -------------------------------
# 2. WRB SOIL TYPE PALETTE
# -------------------------------
SOIL_TYPE_DICT = {
    0:  {"name": "Acrisols",     "color": "#1a1a1a"},
    1:  {"name": "Albeluvisols", "color": "#333333"},
    2:  {"name": "Alisols",      "color": "#4d4d4d"},
    3:  {"name": "Andosols",     "color": "#7b241c"},
    4:  {"name": "Arenosols",    "color": "#a93226"},
    5:  {"name": "Calcisols",    "color": "#c0392b"},
    6:  {"name": "Cambisols",    "color": "#cd6155"},
    7:  {"name": "Chernozems",   "color": "#e74c3c"},
    8:  {"name": "Cryosols",     "color": "#d35400"},
    9:  {"name": "Durisols",     "color": "#e67e22"},
    10: {"name": "Ferralsols",   "color": "#f39c12"},
    11: {"name": "Fluvisols",    "color": "#f1c40f"},
    12: {"name": "Gleysols",     "color": "#f4d03f"},
    13: {"name": "Gypsisols",    "color": "#f7dc6f"},
    14: {"name": "Histosols",    "color": "#145a32"},
    15: {"name": "Kastanozems",  "color": "#27ae60"},
    16: {"name": "Leptosols",    "color": "#154360"},
    17: {"name": "Lixisols",     "color": "#2980b9"},
    18: {"name": "Luvisols",     "color": "#3498db"},
    19: {"name": "Nitisols",     "color": "#5dade2"},
    20: {"name": "Phaeozems",    "color": "#85c1e9"},
    21: {"name": "Planosols",    "color": "#2e0854"},
    22: {"name": "Plinthosols",  "color": "#4a235a"},
    23: {"name": "Podzols",      "color": "#6c3483"},
    24: {"name": "Regosols",     "color": "#512e5f"},
    25: {"name": "Solonchaks",   "color": "#884ea0"},
    26: {"name": "Solonetz",     "color": "#9b59b6"},
    27: {"name": "Stagnosols",   "color": "#7f8c8d"},
    28: {"name": "Umbrisols",    "color": "#95a5a6"},
    29: {"name": "Vertisols",    "color": "#b2babb"},
}

soil_vals = soil.values
present_vals = np.unique(soil_vals[~np.isnan(soil_vals)]).astype(int)
val_to_idx = {code: i for i, code in enumerate(present_vals)}
default_idx = len(present_vals)

soil_vals_filled = np.where(np.isnan(soil_vals), -1, soil_vals).astype(int)
soil_remapped = np.vectorize(lambda x: val_to_idx.get(x, default_idx))(soil_vals_filled)

color_list = [SOIL_TYPE_DICT[code]["color"] for code in present_vals] + ["white"]
label_list = [SOIL_TYPE_DICT[code]["name"] for code in present_vals] + ["Ocean"]
cmap_soil = mcolors.ListedColormap(color_list)
norm_soil = mcolors.BoundaryNorm(np.arange(len(color_list) + 1) - 0.5, len(color_list))

# -------------------------------
# 3. PLOT FIGURE 3 (MATCHED JGR SERIF STYLE)
# -------------------------------
apply_jgr_style(base_fontsize=12)

fig, axs = plt.subplots(
    nrows=3, ncols=2, figsize=(11.5, 9.2),
    subplot_kw={"projection": ccrs.PlateCarree()},
)
axs = axs.flatten()


def decorate_ax(ax):
    ax.set_extent([90, 160, -20, 20], crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.65)
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.5)
    gl = ax.gridlines(draw_labels=False, linestyle="--", linewidth=0.25, color="gray", alpha=0.7)
    gl.xlocator = plt.FixedLocator(np.arange(90, 161, 10))
    gl.ylocator = plt.FixedLocator(np.arange(-20, 21, 10))

    lons = np.arange(90, 161, 10)
    lats = np.arange(-20, 21, 10)
    ax.set_xticks(lons, crs=ccrs.PlateCarree())
    ax.set_xticklabels([f"{lon}°E" for lon in lons], fontsize=12)
    ax.set_yticks(lats, crs=ccrs.PlateCarree())
    ax.set_yticklabels(
        [f"{abs(lat)}°S" if lat < 0 else f"{lat}°N" if lat > 0 else "0°" for lat in lats],
        fontsize=12,
    )
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def style_colorbar(cbar, label_text):
    cbar.set_label(label_text, fontsize=11)
    cbar.ax.tick_params(labelsize=12)


# (a) Precipitation
p_pr = axs[0].pcolormesh(precip_lon, precip_lat, precip, cmap="Blues", shading="auto", vmin=0, vmax=16)
axs[0].set_title(r"(a) Mean Precipitation ($\mathrm{mm\,day^{-1}}$)", fontsize=15, fontweight="bold")
style_colorbar(fig.colorbar(p_pr, ax=axs[0], orientation="vertical", extend="max", fraction=0.025, pad=0.02),
               r"$\mathrm{mm\,day^{-1}}$")
decorate_ax(axs[0])

# (b) Topography
topo_land = topo.where(topo >= 0, np.nan)
p_to = axs[1].pcolormesh(topo_lon, topo_lat, topo_land, cmap="YlOrBr", shading="auto", vmin=0, vmax=2)
axs[1].set_title("(b) Topography (km)", fontsize=15, fontweight="bold")
style_colorbar(fig.colorbar(p_to, ax=axs[1], orientation="vertical", extend="max", fraction=0.025, pad=0.02), "km")
decorate_ax(axs[1])

# (c) Soil Moisture
p_sm = axs[2].pcolormesh(smap_lon, smap_lat, smap, cmap="RdBu_r", shading="auto", vmin=0, vmax=0.6)
axs[2].set_title(r"(c) Mean Soil Moisture ($\mathrm{m^3\,m^{-3}}$)", fontsize=15, fontweight="bold")
style_colorbar(fig.colorbar(p_sm, ax=axs[2], orientation="vertical", extend="max", fraction=0.025, pad=0.02),
               r"$\mathrm{m^3\,m^{-3}}$")
decorate_ax(axs[2])

# (d) MODIS EVI
p_ev = axs[3].pcolormesh(evi_lon, evi_lat, evi, cmap="viridis", shading="auto", vmin=0.1, vmax=0.6)
axs[3].set_title("(d) MODIS EVI", fontsize=15, fontweight="bold")
style_colorbar(fig.colorbar(p_ev, ax=axs[3], orientation="vertical", extend="both", fraction=0.025, pad=0.02), "EVI")
decorate_ax(axs[3])

# (e) Soil Types (WRB)
axs[4].pcolormesh(soil_lon, soil_lat, soil_remapped, cmap=cmap_soil, norm=norm_soil, shading="auto")
axs[4].set_title("(e) Global Soil Types (WRB)", fontsize=15, fontweight="bold")
decorate_ax(axs[4])

# Legend in 6th subplot slot
axs[5].set_axis_off()
legend_elements = [
    Patch(facecolor=color_list[i], edgecolor="k", linewidth=0.5, label=label_list[i])
    for i in range(len(label_list))
]
axs[5].legend(
    handles=legend_elements,
    loc="center",
    bbox_to_anchor=(0.45, 0.5),
    ncol=3,
    frameon=True,
    fontsize=10.5,
    title="Soil Types",
    title_fontsize=11,
)

plt.tight_layout()

# Align panel (e) width and left edge exactly with panels (a) and (c)
pos_c = axs[2].get_position()
pos_e = axs[4].get_position()
axs[4].set_position([pos_c.x0, pos_e.y0, pos_c.width, pos_e.height])

out_png = FIG_DIR / "Figure3.png"
out_pdf = FIG_DIR / "Figure3.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_png} and {out_pdf}")
plt.show()
