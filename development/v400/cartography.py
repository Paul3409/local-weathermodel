"""Reusable transparent geographic overlays, aligned to the V4 numeric grid."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import cartopy.crs as ccrs
import cartopy.feature as cf
from cartopy.io import shapereader
from PIL import Image

REGIONS={"icon-d2":(5.5,15.5,47,55.2,2000,1640),"icon-eu":(2,27,44,58,2400,1344)}
CITIES=[("Berlin",52.52,13.405),("Hamburg",53.55,9.99),("München",48.14,11.58),("Köln",50.94,6.96),("Frankfurt",50.11,8.68),("Leipzig",51.34,12.37),("Stuttgart",48.78,9.18),("Bremen",53.08,8.8),("Dresden",51.05,13.74),("Hannover",52.37,9.73),("Nürnberg",49.45,11.08),("Paris",48.86,2.35),("Wien",48.21,16.37),("Warschau",52.23,21.01),("Prag",50.08,14.44),("Amsterdam",52.37,4.9),("Brüssel",50.85,4.35),("Kopenhagen",55.68,12.57),("Zürich",47.37,8.54),("Mailand",45.46,9.19),("Budapest",47.5,19.04)]

def render(model):
    west,east,south,north,w,h=REGIONS[model]
    dpi=200
    fig=plt.figure(figsize=(w/dpi,h/dpi),dpi=dpi)
    ax=fig.add_axes([0,0,1,1],projection=ccrs.PlateCarree())
    ax.set_extent([west,east,south,north],crs=ccrs.PlateCarree())
    ax.set_aspect("auto")
    ax.set_axis_off()
    outline=[pe.Stroke(linewidth=1.05,foreground="white"),pe.Normal()]
    ax.add_feature(cf.BORDERS.with_scale("10m"),linewidth=.48,edgecolor="#10151c",path_effects=outline,zorder=4)
    ax.coastlines(resolution="10m",linewidth=.48,color="#10151c",path_effects=outline,zorder=4)
    ax.add_feature(cf.RIVERS.with_scale("50m"),edgecolor="#10151c",linewidth=.35,alpha=.35,zorder=3)
    ax.add_feature(cf.LAKES.with_scale("50m"),facecolor="#10151c",edgecolor="none",alpha=.17,zorder=3)
    if model=="icon-d2":
        source=shapereader.natural_earth("10m","cultural","admin_1_states_provinces")
        states=[]
        for record in shapereader.Reader(source).records():
            attrs={str(k).lower():str(v).strip().lower() for k,v in record.attributes.items()}
            if attrs.get("adm0_a3")=="deu" or attrs.get("admin")=="germany" or attrs.get("iso_a2")=="de":
                states.append(record.geometry)
        from shapely.ops import unary_union
        geoms=[unary_union([g.boundary for g in states]).difference(unary_union(states).boundary)] if states else []
        print("German state polygons:",len(states),flush=True)
        if not geoms:
            raise ValueError("German state boundaries not found")
        ax.add_geometries(geoms,ccrs.PlateCarree(),facecolor="none",edgecolor="#28313b",linewidth=.28,alpha=.7,zorder=3)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    occupied=[]
    for name,lat,lon in CITIES:
        if not(west<lon<east and south<lat<north):
            continue
        ax.plot(lon,lat,"k.",ms=3,zorder=5)
        for dx,dy,ha,va in [(3,4,"left","bottom"),(-3,4,"right","bottom"),(3,-4,"left","top"),(-3,-4,"right","top")]:
            label=ax.annotate(name,(lon,lat),xytext=(dx,dy),textcoords="offset points",ha=ha,va=va,fontsize=7.5,color="#142136",zorder=6,path_effects=[pe.withStroke(linewidth=1.8,foreground="white")])
            box=label.get_window_extent(renderer).expanded(1.1,1.2)
            if ax.bbox.contains(box.x0,box.y0) and ax.bbox.contains(box.x1,box.y1) and not any(box.overlaps(b) for b in occupied):
                occupied.append(box)
                break
            label.remove()
    out=Path("cartography-output")/model
    out.mkdir(parents=True,exist_ok=True)
    path=out/"geography.png"
    fig.savefig(path,dpi=dpi,transparent=True)
    plt.close(fig)
    with Image.open(path) as im:
        assert im.size==(w,h) and im.mode=="RGBA"
        assert im.getchannel("A").getextrema()==(0,255)
    (out/"metadata.json").write_text(json.dumps(dict(bounds=[west,east,south,north],width=w,height=h,labels=len(occupied),source="Natural Earth",bytes=path.stat().st_size)))
    print(model,path.stat().st_size,"bytes",len(occupied),"labels")

if __name__=="__main__":
    for model in REGIONS:
        render(model)
