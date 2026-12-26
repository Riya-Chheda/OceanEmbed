import numpy as np, xarray as xr
from pathlib import Path
from scipy.ndimage import uniform_filter1d

IN_VARS = ["sst", "sla", "ugos", "vgos"]


def load_all(root):
    files = sorted(Path(root, "data/processed/monthly").glob("*.nc"))
    if not files:
        raise FileNotFoundError("no monthly files found")
    return xr.open_mfdataset(files, combine="by_coords").load()


def clim_doy(arr, day_mask, doy):
    """Smoothed day-of-year climatology from the days selected by day_mask (training days)."""
    out = np.full((365,) + arr.shape[1:], np.nan, dtype=np.float32)
    have = np.zeros(365, bool)
    for k in range(365):
        sel = day_mask & (doy == k + 1)
        if sel.any():
            out[k] = arr[sel].mean(0)
            have[k] = True
    if not have.any():
        raise ValueError("no training days")
    if not have.all():                                   # fill missing days with nearest available day
        idx = np.where(have)[0]
        for k in np.where(~have)[0]:
            dist = np.minimum(np.abs(idx - k), 365 - np.abs(idx - k))
            out[k] = out[idx[np.argmin(dist)]]
    return uniform_filter1d(out, size=31, axis=0, mode="wrap")


def prepare(ds, train_years, val_start, test_years):
    time = ds.time.values
    years = ds.time.dt.year.values
    doy = np.minimum(ds.time.dt.dayofyear.values, 365)

    in_train_years = np.isin(years, train_years)
    val = (in_train_years & (time >= np.datetime64(val_start))) if val_start else np.zeros(len(time), bool)
    tr = in_train_years & ~val
    te = np.isin(years, test_years)

    T = ds["T"].transpose("time", "depth", "latitude", "longitude").values.astype(np.float32)
    clim_T = clim_doy(T, tr, doy)
    valid3d = np.isfinite(T).all(0)                       # (D,H,W) ocean cells with data at each depth
    Ta = T - clim_T[doy - 1]
    del T

    ins, clim_in = [], []
    for v in IN_VARS:
        a = ds[v].transpose("time", "latitude", "longitude").values.astype(np.float32)
        c = clim_doy(a, tr, doy)
        clim_in.append(c)
        ins.append(a - c[doy - 1])
    Xraw = np.stack(ins, 1)                               # (N,4,H,W)
    finite = np.isfinite(Xraw).all(1)                     # (N,H,W)

    mu = np.nanmean(Xraw[tr], axis=(0, 2, 3))
    sd = np.nanstd(Xraw[tr], axis=(0, 2, 3))
    Xn = np.nan_to_num((Xraw - mu[None, :, None, None]) / sd[None, :, None, None], nan=0.0)

    N, _, H, W = Xn.shape
    ang = 2 * np.pi * doy / 365.0
    sin = np.broadcast_to(np.sin(ang)[:, None, None, None], (N, 1, H, W))
    cos = np.broadcast_to(np.cos(ang)[:, None, None, None], (N, 1, H, W))
    ocean = np.broadcast_to(valid3d[0][None, None], (N, 1, H, W))
    X = np.concatenate([Xn, sin, cos, ocean], 1).astype(np.float32)   # 7 channels

    tr_idx = np.where(tr)[0]
    ysd = np.array([np.nanstd(Ta[tr_idx, d][:, valid3d[d]]) for d in range(Ta.shape[1])], dtype=np.float32)
    Y = np.nan_to_num(Ta / ysd[None, :, None, None], nan=0.0).astype(np.float32)
    M = valid3d[None] & finite[:, None]                   # (N,D,H,W), same mask rule as the baselines

    return dict(X=X, Y=Y, M=M, ysd=ysd, depths=ds.depth.values,
                tr=tr, val=val, te=te, doy=doy,
                clim_T=clim_T, clim_in=np.stack(clim_in), in_mu=mu, in_sd=sd)