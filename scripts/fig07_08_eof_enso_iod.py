"""
Figures 7 & 8:
  - Figure 7: Leading two EOF spatial modes (a, c) and standardized PC time series (b, d)
              of daily SMAP soil moisture anomalies (2015–2022).
  - Figure 8: Standardized PC-1 compared with (a) Oceanic Niño Index (ONI) and
              (b) Dipole Mode Index (DMI).
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style

# ============================================================
# 1. GLOBAL STYLE
# ============================================================
apply_jgr_style(base_fontsize=13)
plt.rcParams["axes.linewidth"] = 1.2


def decode_ferret_time(ds: xr.Dataset) -> pd.DatetimeIndex:
    """Decode Ferret/CF NetCDF time axes (months, days, hours, seconds) safely."""
    time_name = [c for c in ds.coords if "time" in c.lower() or c.lower() == "t"][0]
    t_var = ds[time_name]
    vals = t_var.values
    units = t_var.attrs.get("units", "days since 2015-01-01")

    match = re.search(r"(months?|days?|hours?|minutes?|seconds?)\s+since\s+([0-9A-Za-z\- :]+)", units, re.I)
    if not match:
        return pd.date_range("2015-01-01", periods=len(vals), freq="D")

    unit_str = match.group(1).lower()
    origin_str = match.group(2).strip()
    if "0000" in origin_str:
        origin_str = "2015-01-01"
    origin = pd.Timestamp(origin_str)

    if unit_str.startswith("month"):
        return pd.DatetimeIndex([origin + pd.DateOffset(months=int(round(v))) for v in vals])
    if unit_str.startswith("day"):
        return origin + pd.to_timedelta(vals, unit="D")
    if unit_str.startswith("hour"):
        return origin + pd.to_timedelta(vals, unit="h")
    if unit_str.startswith("min"):
        return origin + pd.to_timedelta(vals, unit="m")
    return origin + pd.to_timedelta(vals, unit="s")


def load_series(nc_path: Path, var_candidates: list[str], col_idx: int | None = None) -> pd.Series:
    """Load a 1D time series with decoded calendar dates."""
    ds = xr.open_dataset(nc_path, decode_times=False)
    time_name = [c for c in ds.coords if "time" in c.lower() or c.lower() == "t"][0]
    dates = decode_ferret_time(ds)

    vars_lower = {k.lower(): k for k in ds.data_vars}
    var_name = next(
        (vars_lower[v.lower()] for v in var_candidates if v.lower() in vars_lower),
        list(ds.data_vars)[0],
    )
    da = ds[var_name]
    if col_idx is not None:
        other_dims = [d for d in da.dims if d != time_name]
        da = da.isel({other_dims[0]: col_idx}) if other_dims else da[:, col_idx]

    s = pd.Series(da.squeeze().values, index=dates).sort_index()
    print(f"Loaded {var_name} from {nc_path.name}: {len(s)} pts ({s.index.min().date()} to {s.index.max().date()})")
    return s


# ============================================================
# 2. FIGURE 7: SPATIAL EOFs & PC TIME SERIES
# ============================================================
eof_path = get_path("smap_eof", "smap_eof_analysis_2015_2022_ano.nc")
ds_eof = xr.open_dataset(eof_path, decode_times=False)

eof_var = ds_eof["eof_map"]
mode_dim = [d for d in eof_var.dims if d.lower() not in ("lat", "latitude", "lon", "longitude")][0]
eof1 = eof_var.isel({mode_dim: 0}).squeeze() * -1.0
eof2 = eof_var.isel({mode_dim: 1}).squeeze() * -1.0

s_pc1_full = load_series(eof_path, ["PC", "pc"], col_idx=0)
s_pc2_full = load_series(eof_path, ["PC", "pc"], col_idx=1)


def process_pc(s: pd.Series) -> pd.Series:
    s_norm = s / s.std(ddof=1)
    return s_norm.rolling(window=3, center=True, min_periods=1).mean() * -1.0


aa1 = process_pc(s_pc1_full)
aa2 = process_pc(s_pc2_full)

fig7 = plt.figure(figsize=(16.5, 7.6))
gs = gridspec.GridSpec(
    nrows=2, ncols=2,
    width_ratios=[1.0, 2.05],
    wspace=0.14, hspace=0.32,
)

blue_darkred = mcolors.LinearSegmentedColormap.from_list(
    "blue_darkred",
    ["#00008B", "#1E90FF", "#ADD8E6", "#FFFFFF", "#F4A460", "#DC143C", "#8B0000"],
)
eof_levels = np.arange(-0.015, 0.0151, 0.0025)


def format_eof_map(ax, title_text: str) -> None:
    ax.set_extent([90, 160, -20, 20], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.9, edgecolor="black")
    ax.set_xticks([90, 110, 130, 150], crs=ccrs.PlateCarree())
    ax.set_yticks([-10, 0, 10], crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="both", labelsize=16, top=True, right=True, direction="in", length=4)
    ax.text(0.0, 1.05, title_text, transform=ax.transAxes, fontsize=17, fontweight="bold")


def format_pc_axis(ax, series: pd.Series, label_text: str) -> None:
    ax.axhline(0, color="gray", linestyle="--", linewidth=1.2, zorder=1)
    ax.plot(series.index, series.values, color="black", linewidth=1.2, zorder=2)
    ax.set_ylim(-3, 3)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xlim(series.index.min(), series.index.max())

    q_ticks = pd.date_range("2015-03-01", "2022-09-01", freq="3MS")
    ax.set_xticks(q_ticks)
    ax.set_xticklabels([d.strftime("%b")[0] for d in q_ticks], fontsize=13)
    ax.tick_params(axis="both", labelsize=16, top=True, right=True, direction="in", length=4)

    for yr in range(2015, 2023):
        ax.text(
            pd.Timestamp(f"{yr}-07-01"), -0.15, str(yr),
            transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=16,
        )
    ax.text(0.0, 1.05, label_text, transform=ax.transAxes, fontsize=17, fontweight="bold")


ax_a = fig7.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
format_eof_map(ax_a, "(a) EOF-1 (56.9%)")
eof1.plot.contourf(
    ax=ax_a, transform=ccrs.PlateCarree(),
    levels=eof_levels, cmap=blue_darkred, extend="both",
    add_colorbar=False, add_labels=False,
)

ax_c = fig7.add_subplot(gs[1, 0], projection=ccrs.PlateCarree())
format_eof_map(ax_c, "(c) EOF-2 (18.7%)")
cf2 = eof2.plot.contourf(
    ax=ax_c, transform=ccrs.PlateCarree(),
    levels=eof_levels, cmap=blue_darkred, extend="both",
    add_colorbar=False, add_labels=False,
)

ax_b = fig7.add_subplot(gs[0, 1])
format_pc_axis(ax_b, aa1, "(b) PC-1")

ax_d = fig7.add_subplot(gs[1, 1])
format_pc_axis(ax_d, aa2, "(d) PC-2")

fig7.canvas.draw()
pos_a, pos_b = ax_a.get_position(), ax_b.get_position()
ax_b.set_position([pos_b.x0, pos_a.y0, pos_b.width, pos_a.height])
pos_c, pos_d = ax_c.get_position(), ax_d.get_position()
ax_d.set_position([pos_d.x0, pos_c.y0, pos_d.width, pos_c.height])

cax = fig7.add_axes([pos_c.x0, pos_c.y0 - 0.11, pos_c.width, 0.024])
cb = fig7.colorbar(
    cf2, cax=cax, orientation="horizontal",
    ticks=[-0.015, -0.010, -0.005, 0.000, 0.005, 0.010, 0.015],
)
cb.ax.tick_params(labelsize=13)

fig7.savefig(FIG_DIR / "Figure7.png", dpi=300, bbox_inches="tight")
fig7.savefig(FIG_DIR / "Figure7.pdf", bbox_inches="tight")
print(f"Saved {FIG_DIR / 'Figure7.png'}")
plt.show()

# ============================================================
# 3. FIGURE 8: PC-1 VS. ONI & DMI INDICES
# ============================================================
s_oni_full = load_series(get_path("oni", "oceanic_nino_index_2015_2022_ano.nc"), ["ONI", "oni"])
s_dmi_full = load_series(get_path("dmi", "dmi.nc"), ["dmi", "DMI"])

p_oni = s_oni_full.loc["2015-03-31":"2022-11-17"]


def regrid_to_target(src_series: pd.Series, target_index: pd.DatetimeIndex) -> pd.Series:
    combined = src_series.reindex(src_series.index.union(target_index)).interpolate(method="time")
    return combined.reindex(target_index)


pc1_on_oni = regrid_to_target(s_pc1_full, p_oni.index)
dmi_on_oni = regrid_to_target(s_dmi_full, p_oni.index)

r_dmi_smooth = dmi_on_oni.rolling(window=3, center=True, min_periods=1).mean()
pc1_plot = (pc1_on_oni / pc1_on_oni.std(ddof=1)).rolling(window=3, center=True, min_periods=1).mean() * -1.0

corr_oni = np.corrcoef(p_oni.values, (pc1_on_oni * -1.0).values)[0, 1]
corr_dmi = np.corrcoef(r_dmi_smooth.values, pc1_plot.values)[0, 1]
print(f"r(ONI, PC1) = {corr_oni:.2f}, r(DMI_smooth, PC1_smooth) = {corr_dmi:.2f}")

fig8, axes = plt.subplots(nrows=2, ncols=1, figsize=(10, 7.2), gridspec_kw={"hspace": 0.34})

COLOR_POS = "#FF1E6E"
COLOR_NEG = "#6A4CE6"


def plot_index_panel(ax, bar_series, pc_series, ylabel_str, panel_letter, corr_val, show_thresholds=False):
    bar_width = np.median(np.diff(bar_series.index).astype("timedelta64[D]").astype(float))
    ax.bar(bar_series.index, bar_series.clip(lower=0).values, width=bar_width, color=COLOR_POS, edgecolor="none", zorder=2)
    ax.bar(bar_series.index, bar_series.clip(upper=0).values, width=bar_width, color=COLOR_NEG, edgecolor="none", zorder=2)

    if show_thresholds:
        ax.axhline(0.5, color=(0.80, 0.30, 0.40), linestyle="--", linewidth=1.3, zorder=3)
        ax.axhline(-0.5, color=(0.00, 0.40, 0.80), linestyle="--", linewidth=1.3, zorder=3)

    ax.plot(pc_series.index, pc_series.values, color="black", linewidth=2.2, zorder=4)
    ax.set_ylim(-3, 3)
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_ylabel(ylabel_str, fontsize=14, fontweight="bold")
    ax.set_xlim(pd.Timestamp("2015-03-15"), pd.Timestamp("2022-12-15"))

    q_ticks = pd.date_range("2015-06-15", "2022-12-15", freq="3MS") + pd.Timedelta(days=14)
    ax.set_xticks(q_ticks)
    ax.set_xticklabels([d.strftime("%b")[0] for d in q_ticks], fontsize=12, fontweight="bold")
    ax.tick_params(axis="both", labelsize=13, top=True, right=True, direction="in", length=4)

    for yr in range(2015, 2023):
        ax.text(
            pd.Timestamp(f"{yr}-07-01"), -0.15, str(yr),
            transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=13, fontweight="bold",
        )

    ax.text(0.0, 1.05, panel_letter, transform=ax.transAxes, fontsize=15, fontweight="bold")
    ax.text(0.66, 0.82, f"correlation = {corr_val:.2f}", transform=ax.transAxes, fontsize=14, fontweight="bold")


plot_index_panel(
    axes[0], p_oni, pc1_plot,
    ylabel_str="Oceanic Niño Index / PC-1",
    panel_letter="(a)",
    corr_val=corr_oni,
    show_thresholds=True,
)
plot_index_panel(
    axes[1], r_dmi_smooth, pc1_plot,
    ylabel_str="Dipole Mode Index / PC-1",
    panel_letter="(b)",
    corr_val=corr_dmi,
    show_thresholds=False,
)

fig8.savefig(FIG_DIR / "Figure8.png", dpi=300, bbox_inches="tight")
fig8.savefig(FIG_DIR / "Figure8.pdf", bbox_inches="tight")
print(f"Saved {FIG_DIR / 'Figure8.png'}")
plt.show()
