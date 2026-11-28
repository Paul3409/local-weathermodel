"""First real-data Signature export prototype."""
import json
from pathlib import Path
from datetime import datetime,timezone,timedelta
from zoneinfo import ZoneInfo
import numpy as np
from scipy.ndimage import zoom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,ListedColormap,BoundaryNorm
from matplotlib.patches import Circle,FancyArrowPatch
from PIL import Image
from grid_codec import decode

def render(model, product='t2', title='Temperatur in 2 m Höhe', lead=6, source_root='real-grid-output', output_root='signature-output'):
    root=Path(source_root)/model
    meta=json.loads((root/"metadata.json").read_text())
    grid,values=decode((root/f"{product}-{lead:03d}.grid.gz").read_bytes())
    z=np.array([np.nan if v is None else v for v in values]).reshape(grid["height"],grid["width"])
    cold=LinearSegmentedColormap.from_list("cold",["#63208a","#2364c4","#a5e2ff"])(np.linspace(0,1,30))
    warm=LinearSegmentedColormap.from_list("warm",["#7bc66b","#ffe34b","#e54a27","#8b164d"])(np.linspace(0,1,45))
    cmap=ListedColormap(np.vstack((cold,warm)))
    norm=BoundaryNorm(np.arange(-30,46),cmap.N,clip=True)
    geo=Image.open(Path("cartography-output")/model/"geography.png").convert("RGBA")
    relief=Image.open(Path("terrain-output")/model/"relief.png").convert("RGBA")
    w,h=geo.size
    dpi=200
    total=h+500
    fig=plt.figure(figsize=(w/dpi,total/dpi),dpi=dpi,facecolor="#101e32")
    ax=fig.add_axes([0,160/total,1,h/total])
    ax.set_axis_off()
    ax.imshow(zoom(z,2,order=1),origin="lower",cmap=cmap,norm=norm,extent=(0,1,0,1),interpolation="nearest",aspect="auto")
    for layer in (relief,geo):
        ax.imshow(layer,extent=(0,1,0,1),origin="upper",interpolation="bilinear",aspect="auto")
    ax.set_xlim(0,1);ax.set_ylim(0,1)
    logo=fig.add_axes([.035,(h+280)/total,.065,100/total])
    logo.set_aspect("equal");logo.axis("off")
    logo.add_patch(Circle((.5,.5),.43,fill=False,edgecolor="#58d9ff",linewidth=2))
    logo.add_patch(FancyArrowPatch((.23,.5),(.84,.5),arrowstyle="-|>",mutation_scale=18,color="#58d9ff",linewidth=2))
    brand=fig.text(.115,(h+330)/total,"Meteo",fontsize=24,color="white",weight="bold",va="center")
    renderer=fig.canvas.get_renderer()
    fig.text(brand.get_window_extent(renderer).x1/fig.bbox.width,(h+330)/total,"OST",fontsize=24,color="#58d9ff",weight="bold",va="center")
    fig.text(.96,(h+330)/total,model.upper(),ha="right",va="center",color="#58d9ff",fontsize=15,weight="bold")
    fig.text(.04,(h+225)/total,title,color="white",fontsize=16,weight="bold")
    run=datetime.strptime(meta["run"],"%Y%m%d%H").replace(tzinfo=timezone.utc)
    valid=run+timedelta(hours=lead)
    local=valid.astimezone(ZoneInfo("Europe/Berlin"))
    fig.text(.04,(h+180)/total,f"Lauf {run:%d.%m.%Y %H} UTC  |  +{lead} h  |  Gültig {local:%d.%m.%Y %H:%M} "+("MESZ" if local.dst() else "MEZ"),color="#c8d8eb",fontsize=10)
    cbax=fig.add_axes([.06,78/total,.88,30/total])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cbax,orientation="horizontal",ticks=np.arange(-30,46,5),extend="both")
    cb.ax.tick_params(colors="white",labelsize=8,length=3)
    cb.outline.set_edgecolor("#c8d8eb")
    fig.text(.04,18/total,"Daten: DWD ICON · Kartografie: Natural Earth · V4 Entwicklungsstand",color="#c8d8eb",fontsize=8)
    fig.text(.96,18/total,"°C",color="white",fontsize=10,ha="right")
    out=Path(output_root);out.mkdir(exist_ok=True)
    path=out/f"{model}-{product}.png"
    fig.savefig(path,dpi=dpi,facecolor=fig.get_facecolor())
    plt.close(fig)
    with Image.open(path) as im:assert im.size==(w,total)
    print(path,w,total,path.stat().st_size,flush=True)

if __name__=="__main__":
    for model in ("icon-d2","icon-eu"):render(model)
