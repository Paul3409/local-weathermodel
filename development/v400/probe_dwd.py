"""Read-only inventory probe; no production changes or GRIB downloads."""
import json
import re
from datetime import datetime, timezone, timedelta
from urllib.request import urlopen
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor

BASE = "https://opendata.dwd.de/weather/nwp/"
FIELDS = "t_2m td_2m t_g t_so tmin_2m tmax_2m t tot_prec ww h_snow snow_gsp snow_con snowlmt rain_gsp rain_con vmax_10m u_10m v_10m u v pmsl fi clct clcl clcm clch vis ceiling htop dursun tqv cape_ml cin_ml dbz_cmax hsurf aswdir_s aswdifd_s athb_s".split()

def listing(url):
    try:
        with urlopen(url,timeout=25) as response:
            return re.findall(r'href="([^"]+)"',response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 404:
            return []
        raise

def probe(model):
    period = 3 if model == "icon-d2" else 6
    now = datetime.now(timezone.utc)
    cycle = now.replace(hour=now.hour//period*period,minute=0,second=0,microsecond=0)
    for offset in range(0,37,period):
        run = cycle-timedelta(hours=offset)
        root = f"{BASE}{model}/grib/{run:%H}/"
        stamp = run.strftime("%Y%m%d%H")
        def names(field):
            return [n for n in listing(root+field+"/") if "_"+stamp+"_" in n and n.endswith(".grib2.bz2") and (model!="icon-eu" or "regular-lat-lon" in n)]
        if len(names("t_2m")) >= (25 if model=="icon-d2" else 17):
            break
    else:
        raise RuntimeError("No candidate cycle: "+model)
    def field_info(field):
        try:
            files = names(field)
            leads = sorted({int(m.group(1)) for n in files if (m:=re.search("_"+stamp+r"_(\d{3})(?:_|\.)",n))})
            return field,dict(count=len(files),leads=leads,examples=files[:3])
        except Exception as exc:
            return field,dict(error=str(exc))
    with ThreadPoolExecutor(max_workers=4) as pool:
        fields=dict(pool.map(field_info,FIELDS))
    return dict(model=model,run=stamp,fields=fields,note="Filename inventory only; GRIB units, levels and completeness require validation.")

if __name__ == "__main__":
    print(json.dumps([probe(m) for m in ("icon-d2","icon-eu")],indent=2))
