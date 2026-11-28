"""Subtle reusable relief from actual DWD model orography."""
import bz2,json,tempfile
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urljoin
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from eccodes import codes_grib_new_from_file,codes_get,codes_get_array,codes_release
from PIL import Image
from probe_dwd import BASE,listing
from real_grid import REGIONS

def render(model):
    meta=json.loads((Path("real-grid-output")/model/"metadata.json").read_text())
    stamp=meta["run"]
    root=f"{BASE}{model}/grib/{stamp[-2:]}/hsurf/"
    names=[n for n in listing(root) if stamp in n and "regular-lat-lon" in n and n.endswith(".grib2.bz2")]
    if len(names)!=1:
        raise ValueError(f"Expected one terrain file for {model}: {names}")
    with urlopen(urljoin(root,names[0]),timeout=120) as response:
        raw=bz2.decompress(response.read())
    with tempfile.TemporaryFile() as f:
        f.write(raw);f.seek(0)
        gid=codes_grib_new_from_file(f)
        if gid is None:raise ValueError("Empty terrain GRIB")
        try:
            units=codes_get(gid,"units")
            if units not in ("m","gpm"):raise ValueError(f"Unexpected terrain units: {units}")
            lat,lon,z=[np.asarray(codes_get_array(gid,k)) for k in ("latitudes","longitudes","values")]
        finally:codes_release(gid)
    lon=(lon+180)%360-180
    west,east,south,north,w,h=REGIONS[model]
    mask=(lat>=south-.5)&(lat<=north+.5)&(lon>=west-.5)&(lon<=east+.5)&np.isfinite(z)&(z>=-500)&(z<9000)
    if mask.sum()<100:raise ValueError("Insufficient terrain points")
    scale=np.cos(np.deg2rad((south+north)/2))
    x,y=np.meshgrid(np.linspace(west,east,w),np.linspace(south,north,h))
    d,i=cKDTree(np.column_stack((lon[mask]*scale,lat[mask]))).query(np.column_stack((x.ravel()*scale,y.ravel())),k=4)
    if (d[:,0]>.15).any():raise ValueError("Terrain coverage incomplete")
    weights=1/np.maximum(d,1e-9)**2
    height=gaussian_filter(((z[mask][i]*weights).sum(1)/weights.sum(1)).reshape(h,w),.8)
    dy,dx=np.gradient(height,(north-south)*111195/(h-1),(east-west)*111195*scale/(w-1))
    shade=np.clip((dx-dy)*1.8,-1,1)
    rgba=np.zeros((h,w,4),dtype=np.uint8)
    rgba[:,:,:3]=np.where(shade[:,:,None]>0,255,0)
    rgba[:,:,3]=np.rint(np.abs(shade)*25).astype(np.uint8)
    out=Path("terrain-output")/model
    out.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgba[::-1]).save(out/"relief.png")
    print(model,names[0],float(height.min()),float(height.max()),int(rgba[:,:,3].max()),flush=True)
    assert height.max()>1000 and rgba[:,:,3].max()>0

if __name__=="__main__":
    for model in REGIONS:render(model)
