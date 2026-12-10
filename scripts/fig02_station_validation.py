"""
Figure 2: Validation of SMAP L4 surface soil moisture anomalies (0–5 cm) against
in-situ BRG/SESAME peatland telemetry stations (10 cm) in Sumatra, Indonesia.
"""
import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import cftime
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style

# -------------------------------
# 1. PATHS & HELPER FUNCTIONS
# -------------------------------
BASE_DIR = get_path("brg_base", "BRG/GWL_Sesame")
STATION_DIR = BASE_DIR / "station_data"
SMAP_DIR = BASE_DIR / "smap_data"


def open_and_decode_station(path: Path) -> xr.Dataset:
    """Open station NetCDF and fix MATLAB year-0000 time axis."""
    ds = xr.open_dataset(path, decode_times=False)
    time_var = "time" if "time" in ds.variables else "TIME"
    raw_time = ds[time_var].values
    units = ds[time_var].attrs["units"].replace("0000", "0001")
    cal = ds[time_var].attrs.get("calendar", "standard").lower()
    decoded = cftime.num2date(raw_time, units=units, calendar=cal)

    corrected = []
    for dt in decoded:
        try:
            nd = datetime.datetime(dt.year - 1, dt.month, dt.day, dt.hour, dt.minute, dt.second)
        except ValueError:
            nd = datetime.datetime(dt.year - 1, 2, 28, dt.hour, dt.minute, dt.second)
        corrected.append(pd.Timestamp(nd))

    ds = ds.assign_coords({time_var: corrected})
    return ds.sel({time_var: ~pd.Index(ds[time_var].values).duplicated()})


def apply_station_qc(
    da: xr.DataArray,
    min_val: float = 0.0,
    max_val: float = 90.0,
    spike_window: int = 50,
    spike_thresh: float = 90.0,
    const_dur: int = 5,
) -> xr.DataArray:
    """Apply range, contextual spike, constant-value, and NaN QC filters; convert % -> m3 m-3."""
    v = da.values.astype(float)

    # 1. Range & missing check
    m_range = (v < min_val) | (v > max_val) | np.isnan(v)

    # 2. Constant-value (stuck sensor) check
    m_const = np.zeros_like(v, dtype=bool)
    cnt = 1
    for i in range(1, len(v)):
        if not np.isnan(v[i]) and not np.isnan(v[i - 1]) and np.isclose(v[i], v[i - 1], atol=1e-6):
            cnt += 1
        else:
            cnt = 1
        if cnt >= const_dur:
            m_const[i - const_dur + 1 : i + 1] = True

    # 3. Contextual spike check
    s = pd.Series(v)
    rm = s.shift(spike_window).fillna(v[0]).rolling(spike_window).mean().values
    m_spike = np.abs(v - rm) > spike_thresh

    mask = m_range | m_const | m_spike
    return xr.DataArray(np.where(mask, np.nan, v) / 100.0, coords=da.coords, dims=da.dims)


# -------------------------------
# 2. LOAD & VALIDATE STATIONS
# -------------------------------
# (station_id, display_name, lat_S, lon_E)
STATIONS_TO_PLOT = [
    (3,  "Sungai Merang, South Sumatra", 2.12, 104.05),
    (24, "Sumber Agung, Jambi",          1.71, 103.88),
    (27, "Seponjen, Jambi",              1.44, 103.97),
]

station_results = []
for st_id, label_name, lat_v, lon_v in STATIONS_TO_PLOT:
    ds_smap = xr.open_dataset(SMAP_DIR / f"smap_station{st_id}.nc")
    ds_st = open_and_decode_station(STATION_DIR / f"sm_staion_{st_id}.nc")

    var_st = apply_station_qc(ds_st["SM"].squeeze())
    tmin = max(var_st["time"].min().values, ds_smap["TIME"].min().values)
    tmax = min(var_st["time"].max().values, ds_smap["TIME"].max().values)

    var_smap = ds_smap["SM"].sel(TIME=slice(tmin, tmax)).squeeze()
    var_st_c = var_st.sel(time=slice(tmin, tmax)).squeeze()

    # Align coincident 3-hourly timestamps for skill scores
    s_st = pd.Series(var_st_c.values, index=var_st_c["time"].values)
    s_smap = pd.Series(var_smap.values, index=var_smap["TIME"].values)
    a, b = s_st.align(s_smap, join="inner")
    valid = a.notna() & b.notna()
    a_v, b_v = a[valid], b[valid]

    r_val, p_val = stats.pearsonr(a_v, b_v)
    ubrmse = np.sqrt(np.mean(((b_v - b_v.mean()) - (a_v - a_v.mean())) ** 2))
    n_val = len(a_v)

    station_results.append({
        "id": st_id,
        "name": label_name,
        "lat": lat_v,
        "lon": lon_v,
        "smap_time": var_smap["TIME"].values,
        "smap_anom": (var_smap - var_smap.mean()).values,
        "st_time": var_st_c["time"].values,
        "st_anom": (var_st_c - var_st_c.mean()).values,
        "r": r_val,
        "p": p_val,
        "ubrmse": ubrmse,
        "n": n_val,
    })
    print(f"{label_name}: r = {r_val:.3f} (p={p_val:.2e}), ubRMSE = {ubrmse:.3f} m3 m-3, N = {n_val}")

# -------------------------------
# 3. PLOT FIGURE 2 (MATCHED JGR SERIF STYLE)
# -------------------------------
apply_jgr_style(base_fontsize=15)
plt.rcParams["axes.linewidth"] = 0.9

FIG_SIZE = (9.0, 8.8)
COLOR_SMAP = "#757575"       # medium gray
COLOR_STATION = "#d95f02"    # burnt orange
YLIM = (-0.36, 0.48)
YTICKS = [-0.30, -0.15, 0.00, 0.15, 0.30]

fig, axs = plt.subplots(3, 1, figsize=FIG_SIZE, dpi=300)

for i, res in enumerate(station_results):
    ax = axs[i]
    ax.axhline(0, color="#444444", linestyle="--", linewidth=0.9, zorder=1)

    ax.plot(
        res["smap_time"], res["smap_anom"],
        color=COLOR_SMAP, linewidth=1.6, alpha=0.92,
        label="SMAP L4 (0–5 cm)", zorder=3,
    )
    ax.plot(
        res["st_time"], res["st_anom"],
        color=COLOR_STATION, linewidth=1.05, alpha=0.85,
        label="In-situ BRG/SESAME (10 cm)", zorder=2,
    )

    ax.set_title(
        f"({chr(97 + i)}) {res['name']} ({res['lat']:.2f}°S, {res['lon']:.2f}°E)",
        loc="left", fontweight="bold", fontsize=13, pad=6,
    )

    p_str = "p < 0.001" if res["p"] < 0.001 else f"p = {res['p']:.3f}"
    stats_txt = (
        f"$r$ = {res['r']:.2f} ({p_str})\n"
        f"ubRMSE = {res['ubrmse']:.3f} $\\mathrm{{m^3\\,m^{{-3}}}}$\n"
        f"$N$ = {res['n']:,}"
    )
    ax.text(
        0.985, 1.02, stats_txt,
        transform=ax.transAxes, va="top", ha="right", fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        zorder=5,
    )

    ax.set_ylim(*YLIM)
    ax.set_yticks(YTICKS)
    ax.set_ylabel(r"SM Anomaly ($\mathrm{m^3\,m^{-3}}$)", fontsize=12)
    ax.grid(True, linestyle=":", linewidth=0.6, color="#bbbbbb", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

axs[-1].set_xlabel("Time", fontweight="bold", fontsize=12, labelpad=6)

handles, labels = axs[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="lower center",
    bbox_to_anchor=(0.52, 0.021),
    ncol=2,
    frameon=True,
    facecolor="white",
    edgecolor="#cccccc",
    columnspacing=2.0,
    handlelength=2.5,
    fontsize=11.5,
)

plt.tight_layout(h_pad=1.3, rect=[0, 0.045, 1, 1])

out_png = FIG_DIR / "Figure2.png"
out_pdf = FIG_DIR / "Figure2.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_png} and {out_pdf}")
plt.show()
