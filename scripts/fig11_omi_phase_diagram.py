"""
Figure 11: Lagged linear regression of standardized SMAP SM PC-2 onto the
OLR-based MJO Index (OMI; Kiladis et al., 2014) in Wheeler–Hendon phase space
(x = OMI PC2, y = -OMI PC1). Positive lags indicate SM leads OMI.
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
import matplotlib.pyplot as plt

from config import FIG_DIR, get_path
from plot_style import apply_jgr_style
from mjo_utils import load_omi

apply_jgr_style(base_fontsize=13)
plt.rcParams["axes.linewidth"] = 1.1

# -------------------------------
# 1. LOAD OMI & SMAP PC-2
# -------------------------------
tdate_smap = pd.date_range("2015-03-31", "2022-11-17", freq="D")

omi = load_omi(dates=tdate_smap)
x1 = omi["x"].to_numpy()   # OMI PC2 (Wheeler–Hendon x-axis)
x2 = omi["y"].to_numpy()   # -OMI PC1 (Wheeler–Hendon y-axis)

ds_eof = xr.open_dataset(get_path("smap_eof", "smap_eof_analysis_2015_2022_ano.nc"), decode_times=False)
pc = ds_eof["pc"].values * -1.0
pc2 = pc[:, 1] if pc.shape[0] == len(tdate_smap) else pc[1, :]
sm_pc = (pc2 - np.mean(pc2)) / np.std(pc2, ddof=1)

# -------------------------------
# 2. LAGGED LINEAR REGRESSION (-30 to +30 days)
#    Positive lag: SM leads OMI
# -------------------------------
max_lag = 30
lags = np.arange(-max_lag, max_lag + 1)
sm_series = pd.Series(sm_pc)
y_lags = np.column_stack([sm_series.shift(lag).to_numpy() for lag in lags])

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

# -------------------------------
# 3. PLOT FIGURE 11 (OMI PHASE DIAGRAM)
# -------------------------------
fig, ax = plt.subplots(figsize=(8.2, 7.2))

sc = ax.scatter(
    b[0, :], b[1, :],
    s=120, c=lags, cmap="viridis",
    linewidths=0.9, edgecolors="#1f4e99", zorder=3,
)

ax.set_xlim(-0.2, 0.2)
ax.set_ylim(-0.2, 0.2)
ax.set_aspect("equal", adjustable="box")
ax.tick_params(labelsize=12)

cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Lag (days)", fontsize=14, fontweight="bold")
cbar.ax.tick_params(labelsize=12)

# Statistically significant lags (both components p < 0.05)
sig = (pval[0, :] < 0.05) & (pval[1, :] < 0.05)
ax.scatter(b[0, sig], b[1, sig], s=32, c="white", zorder=4)
ax.scatter(b[0, sig], b[1, sig], s=32, c="k", marker="*", zorder=5)

# Highlight day +13
idx_13 = int(np.where(lags == 13)[0][0])
ax.scatter(b[0, idx_13], b[1, idx_13], s=170, facecolors="none", edgecolors="k", linewidths=1.4, zorder=6)
ax.scatter(b[0, idx_13], b[1, idx_13], s=140, c="k", marker="*", zorder=7)
ax.annotate(
    "day +13",
    xy=(b[0, idx_13], b[1, idx_13]),
    xytext=(b[0, idx_13] - 0.065, b[1, idx_13] + 0.025),
    fontsize=12, fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="k", lw=1.2),
    zorder=8,
)

# Phase diagram reference lines
for xs, ys in [([0, 0], [-0.5, 0.5]), ([-0.5, 0.5], [0, 0]), ([-0.5, 0.5], [0.5, -0.5]), ([0.5, -0.5], [0.5, -0.5])]:
    ax.plot(xs, ys, linestyle="--", color="#2b5cb8", linewidth=1.0, zorder=1)

ax.set_xlabel("Regression Coefficient (OMI PC2 and SM PC-2)", fontsize=13.5, fontweight="bold")
ax.set_ylabel("Regression Coefficient (−OMI PC1 and SM PC-2)", fontsize=13.5, fontweight="bold")
ax.set_title("OMI Phase Diagram", fontsize=15, fontweight="bold", pad=10)
ax.grid(True, color=(0.6, 0.6, 0.6), linestyle=":", linewidth=0.7)

# Phase labels (1–8)
phase_labels = [
    (-0.16, -0.07, "1"), (-0.05, -0.15, "2"), (0.05, -0.15, "3"), (0.15, -0.07, "4"),
    (0.15,  0.12,  "5"), (0.05,  0.13,  "6"), (-0.075, 0.16, "7"), (-0.16, 0.07,  "8"),
]
for xp, yp, lbl in phase_labels:
    ax.text(xp, yp, lbl, fontsize=13, fontweight="bold", color="#1f4e99", ha="center", va="center")

# Ocean basin labels
ax.text(0.0,   0.188, "Western Pacific",      fontsize=12, fontweight="bold", color="k", ha="center", va="center")
ax.text(0.0,  -0.188, "Indian Ocean",         fontsize=12, fontweight="bold", color="k", ha="center", va="center")
ax.text(-0.188, 0.0,  "West. Hem. and Africa", fontsize=12, fontweight="bold", color="k", ha="center", va="center", rotation=90)
ax.text(0.188,  0.0,  "Maritime Continent",   fontsize=12, fontweight="bold", color="k", ha="center", va="center", rotation=90)

plt.tight_layout()
out_png = FIG_DIR / "Figure11.png"
out_pdf = FIG_DIR / "Figure11.pdf"
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.savefig(out_pdf, bbox_inches="tight")
print(f"Saved {out_png} and {out_pdf}")
plt.show()
