"""Direct temperature products on the shared V4 grid."""
import bz2,json,re,tempfile
from datetime import datetime,timedelta
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urljoin
import numpy as np
from scipy.spatial import cKDTree
from eccodes import codes_grib_new_from_file,codes_get,codes_get_array,codes_release
from probe_dwd import BASE,listing
from real_grid import REGIONS
from grid_codec import encode
from compose import render

PRODUCTS={"t2":("t_2m","heightAboveGround",2,"Temperatur in 2 m Höhe"),"dewpoint":("td_2m","heightAboveGround",2,"Taupunkt in 2 m Höhe"),"ground_surface":("t_g","surface",0,"Oberflächentemperatur")}

def load(model,stamp,field,kind,level,lead):
    family={"depthBelowLand":"soil-level","isobaricInhPa":"pressure-level"}.get(kind,"single-level")
    root=f"{BASE}{model}/grib/{stamp[-2:]}/{field}/"
    names=[n for n in listing(root) if re.search("_"+stamp+f"_{lead:03d}"+r"(?:_|\.)",n) and "regular-lat-lon" in n and family in n and n.endswith(".grib2.bz2")]
    if family!="single-level":
        names=[n for n in names if re.search(f"_{lead:03d}_{level}_",n)]
    if len(names)!=1:raise ValueError(f"Ambiguous source {model} {field}: {names}")
    with urlopen(urljoin(root,names[0]),timeout=120) as response:raw=bz2.decompress(response.read())
    with tempfile.TemporaryFile() as f:
        f.write(raw);f.seek(0)
        gid=codes_grib_new_from_file(f)
        if gid is None:raise ValueError("Empty GRIB")
        try:
            if (codes_get(gid,"units"),codes_get(gid,"typeOfLevel"),codes_get(gid,"stepType"))!=("K",kind,"instant"):raise ValueError("Unexpected GRIB metadata")
            if kind=="depthBelowLand":
                depth=codes_get(gid,"scaledValueOfFirstFixedSurface")*10**(-codes_get(gid,"scaleFactorOfFirstFixedSurface"))
                if abs(depth-level/100)>1e-6:raise ValueError("Wrong soil depth")
            elif codes_get(gid,"level")!=level:raise ValueError("Wrong level")
            valid=datetime.strptime(f'{codes_get(gid,"validityDate"):08d}{codes_get(gid,"validityTime"):04d}',"%Y%m%d%H%M")
            expected=datetime.strptime(stamp,"%Y%m%d%H")+timedelta(hours=lead)
            if valid!=expected:raise ValueError(f"Wrong forecast validity: {valid} != {expected}")
            lat,lon,z=[np.asarray(codes_get_array(gid,k)) for k in ("latitudes","longitudes","values")]
        finally:codes_release(gid)
    lon=(lon+180)%360-180
    west,east,south,north,w,h=REGIONS[model]
    mask=(lat>=south-.5)&(lat<=north+.5)&(lon>=west-.5)&(lon<=east+.5)&np.isfinite(z)&(z>180)&(z<350)
    if mask.sum()<100:raise ValueError("Insufficient source points")
    scale=np.cos(np.deg2rad((south+north)/2))
    x,y=np.meshgrid(np.linspace(west,east,w),np.linspace(south,north,h))
    d,i=cKDTree(np.column_stack((lon[mask]*scale,lat[mask]))).query(np.column_stack((x.ravel()*scale,y.ravel())),k=4)
    weights=1/np.maximum(d,1e-9)**2
    values=((z[mask][i]-273.15)*weights).sum(1)/weights.sum(1)
    values[d[:,0]>.15]=np.nan
    if np.isfinite(values).mean()<.95:raise ValueError("Insufficient coverage")
    return values

def main():
    for model in REGIONS:
        root=Path("real-grid-output")/model
        stamp=json.loads((root/"metadata.json").read_text())["run"]
        w,h=REGIONS[model][-2:]
        grids={}
        for product,(field,kind,level,title) in PRODUCTS.items():
            values=load(model,stamp,field,kind,level,6)
            grids[product]=values
            blob=encode(values,w,h,-100,.1)
            (root/f"{product}-006.grid.gz").write_bytes(blob)
            render(model,product,title,6,output_root="temperature-preview")
            print(model,product,len(blob),float(np.nanmin(values)),float(np.nanmax(values)),flush=True)
        for target,lo,hi in [(5,2,6),(20,18,54)]:
            a=load(model,stamp,"t_so","depthBelowLand",lo,6)
            b=load(model,stamp,"t_so","depthBelowLand",hi,6)
            values=a+(b-a)*(target-lo)/(hi-lo)
            product=f"soil_{target}cm"
            (root/f"{product}-006.grid.gz").write_bytes(encode(values,w,h,-100,.1))
            render(model,product,f"Bodentemperatur {target} cm (interpoliert)",6,output_root="temperature-preview")
        a=load(model,stamp,"t_2m","heightAboveGround",2,0)
        b=load(model,stamp,"t_2m","heightAboveGround",2,24)
        (root/"tchange24-024.grid.gz").write_bytes(encode(b-a,w,h,-100,.1))
        print(model,"24h temperature change grid verified",flush=True)
        # Pressure fields are decoded but not published until below-ground masking is validated.
        for level in (850,500):
            values=load(model,stamp,"t","isobaricInhPa",level,6)
            (root/f"t{level}-006.grid.gz").write_bytes(encode(values,w,h,-100,.1))
            print(model,level,"hPa decoded; terrain mask pending",flush=True)
        excess=grids["dewpoint"]-grids["t2"]
        print(model,"dewpoint excess > 1 K fraction",float(np.nanmean(excess>1)),flush=True)
        if np.nanmean(excess>1)>.01:raise ValueError("Dewpoint consistency check failed")

if __name__=="__main__":main()
