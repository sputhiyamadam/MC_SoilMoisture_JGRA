"""
Figures 5 & 6: Area-averaged daily SMAP SM and CMORPH precipitation time series,
daily climatologies (with 30-day running mean), and ERA5-Land monthly terrestrial
water budget (P, E, R, TWS, P-E-R) over:
  - Figure 5: Northern MC (0°–10°N, 90°E–160°E)
  - Figure 6: Southern MC (10°S–0°, 90°E–160°E)
"""
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style

# ============================================================
# 1. GLOBAL STYLE & COLORS
# ============================================================
apply_jgr_style(base_fontsize=12)
plt.rcParams["axes.linewidth"] = 1.2

COLOR_PRECIP = (0.80, 0.30, 0.40)   # crimson/rose
COLOR_SM = (0.00, 0.50, 0.70)       # teal-blue
COLOR_PER = (0.90, 0.80, 0.00)      # gold


def get_1d_var(ds: xr.Dataset, candidate_names: list[str]) -> xr.DataArray:
    """Find matching variable name (case-insensitive) and squeeze to 1D."""
    vars_lower = {k.lower(): k for k in ds.data_vars}
    for name in candidate_names:
        if name.lower() in vars_lower:
            return ds[vars_lower[name.lower()]].squeeze()
    raise KeyError(f"None of {candidate_names} found. Available: {list(ds.data_vars)}")


def format_single_letter_months(ax) -> None:
    """Format x-axis with centered single-letter month labels: J F M A M J J A S O N D."""
    ax.set_xlim(pd.Timestamp("2015-01-01"), pd.Timestamp("2015-12-31"))
    mid_months = [pd.Timestamp(f"2015-{m:02d}-15") for m in range(1, 13)]
    month_letters = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    ax.set_xticks(mid_months)
    ax.set_xticklabels(month_letters, fontweight="bold")
    ax.tick_params(axis="both", labelsize=11, top=True, right=True, direction="in", length=4)


def generate_hemisphere_figure(hemi: str = "NH", fig_num: int = 5) -> None:
    """Generate the 5-panel (a–e) water-budget figure for NH (Fig. 5) or SH (Fig. 6)."""
    base_dir = get_path("hemi_ts_base", "timeseries_analysis")
    era5_dir = get_path("hemi_era5_base", "hemisphere_wise")

    # ============================================================
    # 2. LOAD & PREPARE DATA
    # ============================================================
    ds_cmorph_ts = xr.open_dataset(base_dir / "cmorph" / f"{hemi}_cmorph_timeseries_MC_avg.nc", decode_times=False)
    ds_sm_ts = xr.open_dataset(base_dir / "SMAP" / f"{hemi}_sm_MC_averaged_daily_2015_22.nc", decode_times=False)
    ds_cmorph_clim = xr.open_dataset(base_dir / "cmorph" / f"{hemi}_cmorph_clim_2015_2022_area_avg.nc", decode_times=False)
    ds_sm_clim = xr.open_dataset(base_dir / "SMAP" / f"{hemi}_sm_clim_2015_22_area_avg.nc", decode_times=False)
    ds_era5 = xr.open_dataset(era5_dir / f"era5-land_{hemi}_clim.nc", decode_times=False)
    ds_tws = xr.open_dataset(era5_dir / "TWS_era5-land_clim.nc", decode_times=False)

    # 1) Daily Time Series (2015-01-01 to 2022-12-31)
    precip_ts_raw = get_1d_var(ds_cmorph_ts, ["CMORPH_MC_AVG", "cmorph_mc_avg"]).values
    sm_ts_raw = get_1d_var(ds_sm_ts, ["sm_MC_MEAN", "SM_MC_MEAN"]).values

    dates_daily = pd.date_range("2015-01-01", "2022-12-31", freq="D")
    s_precip = pd.Series(precip_ts_raw[:len(dates_daily)], index=dates_daily[:len(precip_ts_raw)])
    s_sm = pd.Series(sm_ts_raw[:len(dates_daily)], index=dates_daily[:len(sm_ts_raw)])

    s_precip_smooth = s_precip.rolling(window=5, center=True, min_periods=1).mean()
    s_precip_sub = s_precip_smooth.loc["2015-04-01":"2022-08-31"]
    s_sm_sub = s_sm.loc["2015-04-01":"2022-08-31"]

    # 2) Daily Climatology (365 days)
    precip_clim = get_1d_var(ds_cmorph_clim, ["CMORPH_CLIM", "cmorph_clim"]).values
    sm_clim = get_1d_var(ds_sm_clim, ["SM_CLIM", "sm_clim"]).values

    s_p_clim = pd.Series(precip_clim, index=pd.date_range("2015-01-01", periods=len(precip_clim), freq="D"))
    s_s_clim = pd.Series(sm_clim, index=pd.date_range("2015-01-01", periods=len(sm_clim), freq="D"))

    s_p_clim_30 = s_p_clim.rolling(window=30, center=True, min_periods=1).mean()
    s_s_clim_30 = s_s_clim.rolling(window=30, center=True, min_periods=1).mean()

    # 3) Monthly ERA5-Land Water Budget & TWS Climatology
    months = pd.to_datetime([f"2015-{m:02d}-15" for m in range(1, 13)])
    scale_factor = 1000.0 * 24.0 / 30.0

    tp_raw = get_1d_var(ds_era5, ["TP_AVG_clim", "tp_avg_clim"]).values[:12]
    ro_raw = get_1d_var(ds_era5, ["RO_AVG_clim", "ro_avg_clim"]).values[:12]
    e_raw = get_1d_var(ds_era5, ["E_AVG_clim", "e_avg_clim"]).values[:12]

    tp_clim = tp_raw * scale_factor
    ro_clim = ro_raw * scale_factor
    e_clim = e_raw * -1.0 * scale_factor

    tws_raw = get_1d_var(ds_tws, [f"{hemi}_TWS_CLIM", f"TWS_{hemi}_CLIM", f"{hemi}_tws_clim"]).values[:12]
    tws_clim = tws_raw * -1000.0 * 24.0 / 30.0
    per_clim = (tp_raw + e_raw - ro_raw) * scale_factor

    # ============================================================
    # 3. PLOTTING
    # ============================================================
    fig = plt.figure(figsize=(11, 9.2))
    gs = gridspec.GridSpec(
        nrows=3, ncols=2,
        height_ratios=[1.05, 1.0, 1.0],
        hspace=0.38, wspace=0.28,
    )

    # --- Panel (a): Dual-Axis Time Series ---
    ax_sm = fig.add_subplot(gs[0, :])
    ax_pr = ax_sm.twinx()

    ax_sm.set_zorder(ax_pr.get_zorder() + 1)
    ax_sm.patch.set_visible(False)

    ax_pr.plot(s_precip_sub.index, s_precip_sub.values, color=COLOR_PRECIP, linewidth=1.6)
    ax_pr.set_ylim(0, 16)
    ax_pr.set_yticks([0, 4, 8, 12, 16])
    ax_pr.set_ylabel(r"Precipitation ($\mathrm{mm\,day^{-1}}$)", color="black", fontsize=12, fontweight="bold")
    ax_pr.tick_params(axis="y", colors="black", labelsize=11, direction="in", length=4)

    ax_sm.plot(s_sm_sub.index, s_sm_sub.values, color=COLOR_SM, linewidth=1.8)
    ax_sm.set_ylim(0.20, 0.50)
    ax_sm.set_yticks([0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    ax_sm.set_ylabel(r"Soil Moisture ($\mathrm{m^3\,m^{-3}}$)", color="black", fontsize=12, fontweight="bold")
    ax_sm.tick_params(axis="y", colors="black", labelsize=11, direction="in", length=4)

    ax_sm.set_xlim(pd.Timestamp("2015-04-01"), pd.Timestamp("2022-08-31"))
    quarter_ticks = pd.date_range("2015-06-01", "2022-06-01", freq="3MS")
    ax_sm.set_xticks(quarter_ticks)
    ax_sm.set_xticklabels([d.strftime("%b")[0] for d in quarter_ticks], fontweight="bold")
    ax_sm.tick_params(axis="x", labelsize=10, top=True, direction="in", length=4)

    for yr in range(2015, 2023):
        yr_center = pd.Timestamp(f"{yr}-07-01")
        if pd.Timestamp("2015-04-01") <= yr_center <= pd.Timestamp("2022-08-31"):
            ax_sm.text(
                yr_center, -0.14, str(yr),
                transform=ax_sm.get_xaxis_transform(),
                ha="center", va="top", fontsize=11, fontweight="bold",
            )

    ax_sm.text(0.0, 1.05, "(a)", transform=ax_sm.transAxes, fontsize=13, fontweight="bold")
    bbox_props = dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
    ax_sm.text(0.60, 0.87, "Precipitation", transform=ax_sm.transAxes, color=COLOR_PRECIP, fontsize=12, fontweight="bold", bbox=bbox_props)
    ax_sm.text(0.77, 0.87, "Soil moisture", transform=ax_sm.transAxes, color=COLOR_SM, fontsize=12, fontweight="bold", bbox=bbox_props)

    # --- Panel (b): Daily Precipitation Climatology ---
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.plot(s_p_clim.index, s_p_clim.values, color=COLOR_PRECIP, linewidth=1.6)
    ax_b.plot(s_p_clim_30.index, s_p_clim_30.values, color="black", linestyle="--", linewidth=1.8)
    ax_b.set_ylabel(r"Precipitation ($\mathrm{mm\,day^{-1}}$)", fontsize=12, fontweight="bold")

    p_min, p_max = np.floor(s_p_clim.min()), np.ceil(s_p_clim.max())
    ax_b.set_ylim(p_min - 0.5, p_max + 0.5)
    ax_b.set_yticks(np.arange(p_min, p_max + 1, 2.0))
    format_single_letter_months(ax_b)
    ax_b.text(0.0, 1.05, "(b)", transform=ax_b.transAxes, fontsize=13, fontweight="bold")

    # --- Panel (c): Daily Soil Moisture Climatology ---
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.plot(s_s_clim.index, s_s_clim.values, color=COLOR_SM, linewidth=1.6)
    ax_c.plot(s_s_clim_30.index, s_s_clim_30.values, color="black", linestyle="--", linewidth=1.8)
    ax_c.set_ylabel(r"Soil Moisture ($\mathrm{m^3\,m^{-3}}$)", fontsize=12, fontweight="bold")

    sm_low = np.floor(s_s_clim.min() * 50) / 50 - 0.01
    sm_high = np.ceil(s_s_clim.max() * 50) / 50 + 0.01
    ax_c.set_ylim(sm_low, sm_high)
    ax_c.set_yticks(np.round(np.arange(sm_low + 0.01, sm_high, 0.04), 2))
    format_single_letter_months(ax_c)
    ax_c.text(0.0, 1.05, "(c)", transform=ax_c.transAxes, fontsize=13, fontweight="bold")

    # --- Panel (d): ERA5-Land P, E, R Monthly Climatology ---
    ax_d = fig.add_subplot(gs[2, 0])
    ax_d.plot(months, tp_clim, color="black", linewidth=2.0)
    ax_d.plot(months, ro_clim, color=COLOR_PRECIP, linewidth=2.0)
    ax_d.plot(months, e_clim, color=COLOR_SM, linewidth=2.0)
    ax_d.set_ylabel(r"$\mathrm{mm\,day^{-1}}$", fontsize=12, fontweight="bold")

    d_max = np.ceil(tp_clim.max() / 2.0) * 2.0 + 0.5
    ax_d.set_ylim(0, d_max)
    ax_d.set_yticks(np.arange(0, d_max, 4.0))
    format_single_letter_months(ax_d)
    ax_d.text(0.0, 1.05, "(d)", transform=ax_d.transAxes, fontsize=13, fontweight="bold")

    ax_d.text(0.03, 0.05, "Precipitation", transform=ax_d.transAxes, color="black", fontsize=11, fontweight="bold")
    ax_d.text(0.38, 0.05, "Runoff", transform=ax_d.transAxes, color=COLOR_PRECIP, fontsize=11, fontweight="bold")
    ax_d.text(0.60, 0.05, "Evaporation", transform=ax_d.transAxes, color=COLOR_SM, fontsize=11, fontweight="bold")

    # --- Panel (e): TWS & P - E - R Monthly Climatology (with 0 mm/day line per RC16) ---
    ax_e = fig.add_subplot(gs[2, 1])
    ax_e.axhline(0, color="gray", linestyle="-", linewidth=0.9, alpha=0.7, zorder=1)
    ax_e.plot(months, tws_clim, color="black", linestyle="--", linewidth=2.0, zorder=2)
    ax_e.plot(months, per_clim, color=COLOR_PER, linestyle="--", linewidth=2.0, zorder=2)
    ax_e.set_ylim(-2.5, 2.5)
    ax_e.set_yticks([-2, -1, 0, 1, 2])
    ax_e.set_ylabel(r"$\mathrm{mm\,day^{-1}}$", fontsize=12, fontweight="bold")
    format_single_letter_months(ax_e)
    ax_e.text(0.0, 1.05, "(e)", transform=ax_e.transAxes, fontsize=13, fontweight="bold")

    ax_e.text(0.35, 0.05, "TWS", transform=ax_e.transAxes, color="black", fontsize=11, fontweight="bold")
    ax_e.text(0.55, 0.05, "P-E-R", transform=ax_e.transAxes, color=COLOR_PER, fontsize=11, fontweight="bold")

    out_png = FIG_DIR / f"Figure{fig_num}.png"
    out_pdf = FIG_DIR / f"Figure{fig_num}.pdf"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved {out_png} and {out_pdf}")
    plt.show()


if __name__ == "__main__":
    generate_hemisphere_figure("NH", fig_num=5)
    generate_hemisphere_figure("SH", fig_num=6)
