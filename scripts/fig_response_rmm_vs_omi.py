"""
Reviewer Response Figure (RC11): Direct comparison of RMM vs. OMI for:
  - Top row: (a) RMM and (b) OMI Wheeler–Hendon lagged regression phase diagrams (SM PC-2)
  - Bottom row: 20–100 day bandpass-filtered SMAP SM phase composites comparing RMM vs. OMI
                in (c) Boreal Winter (Nov–Apr) and (d) Boreal Summer (May–Oct).
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style
from mjo_utils import lanczos_bandpass_1d, load_omi, load_rmm

apply_jgr_style(base_fontsize=12)
plt.rcParams["axes.linewidth"] = 1.1

# ============================================================
# 1. PHASE DIAGRAM DATA (RMM vs. OMI)
# ============================================================
tdate_smap = pd.date_range("2015-03-31", "2022-11-17", freq="D")
omi_pd = load_omi(dates=tdate_smap)
rmm_pd = load_rmm(dates=tdate_smap)

ds_eof = xr.open_dataset(get_path("smap_eof", "smap_eof_analysis_2015_2022_ano.nc"), decode_times=False)
pc = ds_eof["pc"].values * -1.0
pc2 = pc[:, 1] if pc.shape[0] == len(tdate_smap) else pc[1, :]
sm_pc = (pc2 - np.mean(pc2)) / np.std(pc2, ddof=1)

lags = np.arange(-30, 31)
sm_series = pd.Series(sm_pc)
y_lags = np.column_stack([sm_series.shift(lag).to_numpy() for lag in lags])


def compute_phase_regression(df_idx: pd.DataFrame):
    x1 = df_idx["x"].to_numpy()
    x2 = df_idx["y"].to_numpy()
    b = np.full((2, len(lags)), np.nan)
    pval = np.full((2, len(lags)), np.nan)
    for i in range(len(lags)):
        yi = y_lags[:, i]
        v1 = ~np.isnan(yi) & ~np.isnan(x1)
        r1 = stats.linregress(x1[v1], yi[v1])
        b[0, i], pval[0, i] = r1.slope, r1.pvalue

        v2 = ~np.isnan(yi) & ~np.isnan(x2)
        r2 = stats.linregress(x2[v2], yi[v2])
        b[1, i], pval[1, i] = r2.slope, r2.pvalue
    return b, pval


b_rmm, p_rmm = compute_phase_regression(rmm_pd)
b_omi, p_omi = compute_phase_regression(omi_pd)

# ============================================================
# 2. SEASONAL PHASE COMPOSITES (20–100d Filtered SMAP SM)
# ============================================================
smap_ds = xr.open_dataset(get_path("smap_daily", "SMAP_SM_2015_2022_daily.nc"))
smap = smap_ds["SMAP"].rename({"TAXIS": "time", "LAT": "lat", "LON": "lon"})
smap["time"] = smap["time"].dt.floor("D")
smap = smap.sel(time=slice(np.datetime64("2015-03-31"), np.datetime64("2022-07-31")),
                lat=slice(-10, 10), lon=slice(95, 140))

sm_bp = lanczos_bandpass_1d(smap.mean(dim=["lat", "lon"]).values.astype(float))
dates_c = pd.to_datetime(smap["time"].values)
omi_c = load_omi(dates=dates_c)
rmm_c = load_rmm(dates=dates_c)

months = dates_c.month.to_numpy()
winter = np.isin(months, [11, 12, 1, 2, 3, 4])
summer = np.isin(months, [5, 6, 7, 8, 9, 10])
phases = np.arange(1, 9)


def sm_composite(df_idx: pd.DataFrame, season_mask: np.ndarray):
    pv = df_idx["phase"].to_numpy()
    av = df_idx["amp"].to_numpy()
    m_arr, lo_arr, hi_arr = [], [], []
    for p in phases:
        sample = sm_bp[(pv == p) & (av >= 1.0) & season_mask]
        sample = sample[~np.isnan(sample)]
        m = np.mean(sample)
        se = np.std(sample, ddof=1) / np.sqrt(len(sample))
        tc = stats.t.ppf(0.975, len(sample) - 1)
        m_arr.append(m * 1e3); lo_arr.append((m - tc * se) * 1e3); hi_arr.append((m + tc * se) * 1e3)
    return np.array(m_arr), np.array(lo_arr), np.array(hi_arr)


# ============================================================
# 3. PLOT 2x2 COMPARISON FIGURE
# ============================================================
fig = plt.figure(figsize=(13.0, 10.5))
gs = gridspec.GridSpec(2, 2, height_ratios=[1.25, 0.9], hspace=0.34, wspace=0.26)

idx_13 = int(np.where(lags == 13)[0][0])
phase_labels = [
    (-0.16, -0.07, "1"), (-0.05, -0.15, "2"), (0.05, -0.15, "3"), (0.15, -0.07, "4"),
    (0.15,  0.12,  "5"), (0.05,  0.13,  "6"), (-0.075, 0.16, "7"), (-0.16, 0.07,  "8"),
]

# Top row: (a) RMM and (b) OMI Phase Diagrams
for col, (b_mat, p_mat, title, xl, yl, ann_dx, ann_dy) in enumerate([
    (b_rmm, p_rmm, "(a) RMM Phase Diagram", "Regression Coeff. (RMM1 & SM PC-2)", "Regression Coeff. (RMM2 & SM PC-2)", 0.035, -0.025),
    (b_omi, p_omi, "(b) OMI Phase Diagram", "Regression Coeff. (OMI PC2 & SM PC-2)", "Regression Coeff. (−OMI PC1 & SM PC-2)", -0.075, 0.025),
]):
    ax = fig.add_subplot(gs[0, col])
    sc = ax.scatter(b_mat[0], b_mat[1], s=95, c=lags, cmap="viridis", linewidths=0.8, edgecolors="#1f4e99", zorder=3)
    sig = (p_mat[0] < 0.05) & (p_mat[1] < 0.05)
    ax.scatter(b_mat[0, sig], b_mat[1, sig], s=26, c="white", zorder=4)
    ax.scatter(b_mat[0, sig], b_mat[1, sig], s=26, c="k", marker="*", zorder=5)

    ax.scatter(b_mat[0, idx_13], b_mat[1, idx_13], s=140, facecolors="none", edgecolors="k", linewidths=1.3, zorder=6)
    ax.scatter(b_mat[0, idx_13], b_mat[1, idx_13], s=110, c="k", marker="*", zorder=7)
    ax.annotate(
        "day +13", xy=(b_mat[0, idx_13], b_mat[1, idx_13]),
        xytext=(b_mat[0, idx_13] + ann_dx, b_mat[1, idx_13] + ann_dy),
        fontsize=9, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="k", lw=1.1), zorder=8,
    )

    for xs, ys in [([0, 0], [-0.5, 0.5]), ([-0.5, 0.5], [0, 0]), ([-0.5, 0.5], [0.5, -0.5]), ([0.5, -0.5], [0.5, -0.5])]:
        ax.plot(xs, ys, linestyle="--", color="#2b5cb8", linewidth=0.9, zorder=1)
    for xp, yp, lbl in phase_labels:
        ax.text(xp, yp, lbl, fontsize=11.5, fontweight="bold", color="#1f4e99", ha="center", va="center")

    ax.set_xlim(-0.2, 0.2)
    ax.set_ylim(-0.2, 0.2)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xl, fontsize=11.5, fontweight="bold")
    ax.set_ylabel(yl, fontsize=11.5, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.6)

# Shared colorbar for top row
fig.canvas.draw()
pos_b = fig.axes[1].get_position()
cax = fig.add_axes([pos_b.x1 + 0.015, pos_b.y0, 0.016, pos_b.height])
cbar = fig.colorbar(sc, cax=cax)
cbar.set_label("Lag (days)", fontsize=12, fontweight="bold")

# Bottom row: (c) Winter & (d) Summer SMAP SM Composites (RMM vs. OMI)
for col, (season_title, smask) in enumerate([
    ("(c) Boreal Winter (Nov–Apr): SMAP SM", winter),
    ("(d) Boreal Summer (May–Oct): SMAP SM", summer),
]):
    ax = fig.add_subplot(gs[1, col])
    rmm_m, rmm_lo, rmm_hi = sm_composite(rmm_c, smask)
    omi_m, omi_lo, omi_hi = sm_composite(omi_c, smask)

    ax.plot(phases, rmm_m, "o--", color="#1f77b4", linewidth=2.0, label="RMM")
    ax.fill_between(phases, rmm_lo, rmm_hi, color="#1f77b4", alpha=0.18)

    ax.plot(phases, omi_m, "s-", color="#d95f02", linewidth=2.2, label="OMI")
    ax.fill_between(phases, omi_lo, omi_hi, color="#d95f02", alpha=0.20)

    ax.axhline(0, color="k", linestyle="--", linewidth=0.9)
    ax.set_xticks(phases)
    ax.set_ylim(-11, 12.5)
    ax.set_xlabel("MJO Phase", fontsize=12, fontweight="bold")
    ax.set_ylabel(r"20–100d SM Anomaly ($\times 10^{-3}\,\mathrm{m^3\,m^{-3}}$)", fontsize=11.5, fontweight="bold")
    ax.set_title(season_title, fontsize=13, fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, facecolor="white", fontsize=11)

out_png = FIG_DIR / "Response_Fig_RMM_vs_OMI.png"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
print(f"Saved {out_png}")
plt.show()
