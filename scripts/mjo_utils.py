"""
Shared intraseasonal filtering (normalized 20–100 day Lanczos bandpass, Duchon 1979)
and MJO index loaders (OMI from NOAA PSL; RMM from local NetCDF) for Figures 10–13.
"""
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import convolve1d

from config import get_path

OMI_URL = "https://psl.noaa.gov/mjo/mjoindex/omi.1x.txt"


def lanczos_lowpass_weights(window: int, cutoff: float) -> np.ndarray:
    """Compute Lanczos low-pass filter weights (Duchon 1979)."""
    order = (window - 1) // 2
    nwts = 2 * order + 1
    w = np.zeros(nwts)
    n = nwts // 2
    w[n] = 2.0 * cutoff
    k = np.arange(1, n)
    sigma = np.sin(np.pi * k / n) * n / (np.pi * k)
    firstfactor = np.sin(2.0 * np.pi * cutoff * k) / (np.pi * k)
    w[n - 1 : 0 : -1] = firstfactor * sigma
    w[n + 1 : -1] = firstfactor * sigma
    return w


def lanczos_bandpass_weights(
    window: int = 201, low_period: float = 20.0, high_period: float = 100.0
) -> np.ndarray:
    """Return normalized Lanczos bandpass weights whose sum is identically 0 (no DC offset)."""
    w_high = lanczos_lowpass_weights(window, 1.0 / low_period)
    w_low = lanczos_lowpass_weights(window, 1.0 / high_period)
    w_high /= w_high.sum()
    w_low /= w_low.sum()
    return w_high - w_low


def lanczos_bandpass_1d(
    arr: np.ndarray, window: int = 201, low_period: float = 20.0, high_period: float = 100.0
) -> np.ndarray:
    """Apply normalized 20–100 day Lanczos bandpass filter to a 1D daily time series."""
    s = pd.Series(arr, dtype=float)
    nan_mask = s.isna().to_numpy()
    s_interp = s.interpolate(limit_direction="both").to_numpy(copy=True)
    s_interp = s_interp - np.mean(s_interp)

    w_bp = lanczos_bandpass_weights(window, low_period, high_period)
    half = (window - 1) // 2
    valid = np.convolve(s_interp, w_bp, mode="valid")

    out = np.full(len(arr), np.nan)
    out[half : len(arr) - half] = valid
    out[nan_mask] = np.nan
    return out


def lanczos_bandpass_3d(
    data: np.ndarray, window: int = 201, low_period: float = 20.0, high_period: float = 100.0
) -> np.ndarray:
    """Apply normalized 20–100 day Lanczos bandpass filter along axis=0 of a (time, lat, lon) array."""
    ntime, nlat, nlon = data.shape
    w_bp = lanczos_bandpass_weights(window, low_period, high_period)
    half = (window - 1) // 2

    flat = data.reshape(ntime, -1)
    land_mask = np.isfinite(flat).sum(axis=0) > 0.5 * ntime

    land_df = pd.DataFrame(flat[:, land_mask])
    land_interp = land_df.interpolate(limit_direction="both").to_numpy(copy=True)
    land_interp = land_interp - np.mean(land_interp, axis=0, keepdims=True)

    land_bp = convolve1d(land_interp, w_bp, axis=0, mode="constant", cval=0.0)
    land_bp[:half, :] = np.nan
    land_bp[-half:, :] = np.nan

    out = np.full_like(flat, np.nan)
    out[:, land_mask] = land_bp
    return out.reshape(ntime, nlat, nlon)


def load_omi(dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """
    Load NOAA PSL OLR-based MJO Index (OMI; Kiladis et al., 2014).
    Maps onto Wheeler–Hendon phase space using x = PC2, y = -PC1.
    """
    omi = pd.read_csv(
        OMI_URL,
        sep=r"\s+",
        header=None,
        names=["year", "month", "day", "pc1", "pc2", "amp"],
    )
    omi["date"] = pd.to_datetime(omi[["year", "month", "day"]])
    omi = omi.set_index("date")
    omi["x"] = omi["pc2"]
    omi["y"] = -omi["pc1"]

    angle = np.degrees(np.arctan2(omi["y"], omi["x"]))
    phase = (np.floor((angle + 180.0) / 45.0) % 8) + 1
    omi["phase"] = np.where(omi["x"].isna() | omi["y"].isna(), -1, phase).astype(int)

    if dates is not None:
        omi = omi.reindex(dates)
        omi["phase"] = omi["phase"].fillna(-1).astype(int)
    return omi


def load_rmm(dates: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Load local RMM index NetCDF (for RMM vs. OMI verification)."""
    ds = xr.open_dataset(get_path("mjo_rmm", "MJO_index_2015_2022.nc"))
    ds["time"] = ds["time"].dt.floor("D")
    df = pd.DataFrame(
        {
            "x": ds["rmm1"].values.squeeze(),
            "y": ds["rmm2"].values.squeeze(),
            "phase": ds["phase"].values.squeeze().astype(int),
            "amp": ds["amplitude"].values.squeeze(),
        },
        index=pd.to_datetime(ds["time"].values),
    )
    if dates is not None:
        df = df.reindex(dates)
        df["phase"] = df["phase"].fillna(-1).astype(int)
    return df
