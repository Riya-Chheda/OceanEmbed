import os, calendar
from pathlib import Path
import numpy as np, xarray as xr
import copernicusmarine as cm

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(os.environ.get("OE_TMP", ROOT / "data" / "raw_tmp"))
OUT = Path(os.environ.get("OE_OUT", ROOT / "data" / "processed" / "monthly"))
TMP.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

YEARS = [int(y) for y in os.environ.get("OE_YEARS", "2018").split(",")]
MONTHS = [int(x) for x in os.environ.get("OE_MONTHS", "1").split(",")]

BOX = dict(minimum_longitude=45, maximum_longitude=78,
           minimum_latitude=5, maximum_latitude=30)
DEPTHS = [0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000]
LAT = np.arange(5, 30.01, 0.25)
LON = np.arange(45, 78.01, 0.25)

SOURCES = {
    "glorys": ("cmems_mod_glo_phy_my_0.083deg_P1D-m", ["thetao"]),
    "ostia": ("METOFFICE-GLO-SST-L4-REP-OBS-SST", ["analysed_sst"]),
    "duacs": ("cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D",
              ["sla", "ugos", "vgos"]),
}

def download(name, year, month):
    dataset_id, variables = SOURCES[name]
    last = calendar.monthrange(year, month)[1]
    fn = f"{name}_{year}-{month:02d}.nc"
    path = TMP / fn
    if path.exists():
        path.unlink()                       # avoid the "(1)" renaming problem
    kw = dict(dataset_id=dataset_id, variables=variables,
              start_datetime=f"{year}-{month:02d}-01",
              end_datetime=f"{year}-{month:02d}-{last}",
              output_filename=fn, output_directory=str(TMP), **BOX)
    if name == "glorys":
        kw.update(minimum_depth=0, maximum_depth=1100)
    cm.subset(**kw)
    return path

def prep(ds):
    return ds.assign_coords(time=ds.time.dt.floor("D"))

def harmonize(gp, sp, dp):
    g, s, d = (prep(xr.open_dataset(p)) for p in (gp, sp, dp))
    T = (g.thetao.interp(depth=DEPTHS, kwargs={"fill_value": "extrapolate"})
                 .interp(latitude=LAT, longitude=LON))
    sst = s.analysed_sst.interp(latitude=LAT, longitude=LON)
    if float(sst.mean()) > 100:             # Kelvin to Celsius
        sst = sst - 273.15
    ds = xr.Dataset({
        "T": T,
        "sst": sst,
        "sla": d.sla.interp(latitude=LAT, longitude=LON),
        "ugos": d.ugos.interp(latitude=LAT, longitude=LON),
        "vgos": d.vgos.interp(latitude=LAT, longitude=LON),
    })
    ds = ds.dropna("time", how="all", subset=["sst"])   # drop days with no inputs
    return ds.astype("float32").load()

if __name__ == "__main__":
    for year in YEARS:
        for month in MONTHS:
            out = OUT / f"{year}-{month:02d}.nc"
            if out.exists():
                print("skip", out.name); continue
            try:
                paths = [download(n, year, month) for n in SOURCES]
                ds = harmonize(*paths)
                ds.to_netcdf(out)
                print("saved", out.name, dict(ds.sizes))
                for p in paths:
                    p.unlink()              # delete raw files to save disk
            except Exception as e:
                print("FAILED", year, month, "->", e)