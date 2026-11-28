"""Validate direct temperature inputs before enabling derived products."""
import bz2,json,re,tempfile
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urljoin
import numpy as np
from eccodes import codes_grib_new_from_file,codes_get,codes_get_array,codes_release
from probe_dwd import BASE,listing

FIELDS={"t_2m":"t2","td_2m":"dewpoint","t_g":"ground_surface","t_so":"soil","t":"upper_air","tmin_2m":"tmin","tmax_2m":"tmax"}
def inspect(model,stamp):
    result={}
    for field,product in FIELDS.items():
        root=f"{BASE}{model}/grib/{stamp[-2:]}/{field}/"
        names=[n for n in listing(root) if re.search("_"+stamp+r"_006(?:_|\.)",n) and "regular-lat-lon" in n and n.endswith(".grib2.bz2")]
        if field=="t":
            names=[n for n in names if "pressure-level" in n and re.search(r"_(500|850)_",n)]
        if field=="t_so":
            names=[n for n in names if "soil-level" in n]
        rows=[]
        for name in names:
            with urlopen(urljoin(root,name),timeout=120) as response:raw=bz2.decompress(response.read())
            with tempfile.TemporaryFile() as f:
                f.write(raw);f.seek(0)
                gid=codes_grib_new_from_file(f)
                if gid is None:raise ValueError("Empty GRIB: "+name)
                try:
                    meta={k:codes_get(gid,k) for k in ("units","shortName","typeOfLevel","level","stepType","startStep","endStep","dataDate","dataTime","validityDate","validityTime")}
                    if field=="t_so":
                        meta.update({k:codes_get(gid,k) for k in ("scaleFactorOfFirstFixedSurface","scaledValueOfFirstFixedSurface","typeOfFirstFixedSurface")})
                        meta["depth_m"]=meta["scaledValueOfFirstFixedSurface"]*10**(-meta["scaleFactorOfFirstFixedSurface"])
                    if meta["units"]!="K":raise ValueError(str(meta))
                    z=np.asarray(codes_get_array(gid,"values"))
                    valid=z[np.isfinite(z)&(z>180)&(z<350)]
                    if not len(valid):raise ValueError("No plausible temperature values")
                    rows.append(dict(file=name,metadata=meta,min_c=float(valid.min()-273.15),max_c=float(valid.max()-273.15),valid_fraction=float(len(valid)/len(z))))
                finally:codes_release(gid)
        result[product]=dict(samples=rows,status="metadata inspected" if rows else "not verified")
    for required in ("t2","dewpoint","ground_surface"):
        if not result[required]["samples"]:raise ValueError(f"{model}: missing {required}")
    return result

if __name__=="__main__":
    out={}
    for model in ("icon-d2","icon-eu"):
        stamp=json.loads((Path("real-grid-output")/model/"metadata.json").read_text())["run"]
        out[model]=inspect(model,stamp)
    Path("temperature-inventory.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
