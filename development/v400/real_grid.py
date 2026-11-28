"""Real DWD temperature integration smoke test, not a production generator."""
import bz2
import json
import tempfile
import re
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urljoin
import numpy as np
from scipy.spatial import cKDTree
from eccodes import codes_grib_new_from_file, codes_get, codes_get_array, codes_release
from grid_codec import encode, decode
from probe_dwd import probe, BASE, listing

REGIONS = {"icon-d2": (5.5,15.5,47,55.2,450,450),
           "icon-eu": (2,27,44,58,500,350)}

def sample(model):
    inventory = probe(model)
    stamp = inventory["run"]
    root = f"{BASE}{model}/grib/{stamp[-2:]}/t_2m/"
    candidates = [n for n in listing(root) if re.search("_"+stamp+r"_006(?:_|\.)",n)
                  and n.endswith(".grib2.bz2")]
    grid = "icosahedral" if model == "icon-d2" else "regular-lat-lon"
    candidates = [n for n in candidates if grid in n and "single-level" in n]
    if len(candidates) != 1:
        raise ValueError(f"Ambiguous temperature source: {candidates}")
    with urlopen(urljoin(root,candidates[0]),timeout=120) as response:
        data = bz2.decompress(response.read())
    with tempfile.TemporaryFile() as f:
        f.write(data)
        f.seek(0)
        gid = codes_grib_new_from_file(f)
        if gid is None:
            raise ValueError("Empty GRIB")
        try:
            meta = {k: codes_get(gid,k) for k in ("units","shortName","typeOfLevel","level","dataDate","dataTime","validityDate","validityTime","stepType","gridType")}
            if meta["units"] != "K" or meta["typeOfLevel"] != "heightAboveGround" or meta["level"] != 2:
                raise ValueError(f"Unexpected temperature metadata: {meta}")
            lat,lon,val = [np.asarray(codes_get_array(gid,k)) for k in ("latitudes","longitudes","values")]
        finally:
            codes_release(gid)
    lon = (lon+180)%360-180
    west,east,south,north,w,h = REGIONS[model]
    mask = (lat>=south-.5)&(lat<=north+.5)&(lon>=west-.5)&(lon<=east+.5)&np.isfinite(val)&(val>180)&(val<340)
    if mask.sum()<100:
        raise ValueError("Insufficient valid source points")
    x,y = np.meshgrid(np.linspace(west,east,w),np.linspace(south,north,h))
    scale = np.cos(np.deg2rad((south+north)/2))
    tree = cKDTree(np.column_stack((lon[mask]*scale,lat[mask])))
    dist,idx = tree.query(np.column_stack((x.ravel()*scale,y.ravel())),k=4)
    weights = 1/np.maximum(dist,1e-9)**2
    z = ((val[mask][idx]-273.15)*weights).sum(axis=1)/weights.sum(axis=1)
    z[dist[:,0]>.15] = np.nan
    if np.isfinite(z).mean()<.95:
        raise ValueError("Insufficient target coverage")
    blob = encode(z,w,h,-100,.1)
    _, restored = decode(blob)
    restored = np.array([np.nan if v is None else v for v in restored])
    assert np.array_equal(np.isnan(z),np.isnan(restored))
    error = float(np.nanmax(np.abs(z-restored)))
    assert error <= .050001
    out = Path("real-grid-output")/model
    out.mkdir(parents=True,exist_ok=True)
    (out/"t2-006.grid.gz").write_bytes(blob)
    result = dict(model=model,run=stamp,source=candidates[0],metadata=meta,bounds=[west,east,south,north],width=w,height=h,bytes=len(blob),coverage=float(np.isfinite(z).mean()),min_c=float(np.nanmin(z)),max_c=float(np.nanmax(z)),max_quantization_error=error)
    (out/"metadata.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__ == "__main__":
    for model in REGIONS:
        sample(model)
