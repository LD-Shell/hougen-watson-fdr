"""Generate the figures and editable table inputs from analytical results.

All panels are vector drawings. Use HW_FIGURES to redirect output. Figure 2
regenerates the pressures of the experiment in worked_example.py. Figure 3 shows
the errors caused by omitted terms. Figure 4 uses the median percentage errors
from Table 2 with paired bootstrap intervals. Figure 5 shows three of the further
cases in scenarios.py. The supplement compares
two refits of the archived power study and gives the power calculations for
methanol synthesis.
"""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import os
import json
import numpy as np
import pandas as pd
import design as ds
from check_calibration import wilson
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm
from matplotlib.font_manager import FontProperties

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("HW_BASE", HERE.parents[1])).resolve()
R = HERE / "results"
OUT = Path(os.environ.get("HW_FIGURES", HERE.parent / "paper")).resolve()
FONT = "Liberation Sans"


# Matplotlib embeds PDF resources in path order. The radical in Figure S1
# uses STIXGeneral from Matplotlib. Stage it beside the four bundled faces
# so the order is independent of the Python and archive install locations.
def register_fonts(folder):
    import shutil
    folder = Path(folder)
    radical = Path(mpl.get_data_path()) / "fonts/ttf/STIXGeneral.ttf"
    shutil.copyfile(radical, folder / "0-STIXGeneral.ttf")
    for path in sorted((HERE / "fonts").glob("*.ttf")):
        shutil.copyfile(path, folder / path.name)
    fm.fontManager.ttflist[:] = [
        v for v in fm.fontManager.ttflist
        if v.name != FONT and Path(v.fname).name != radical.name
    ]
    for path in sorted(folder.glob("*.ttf")):
        fm.fontManager.addfont(str(path))
    assert Path(fm.findfont(FontProperties(family=FONT))).parent == folder


BLACK="#13171B"
GRAY="#646C74"
RED="#BD450F"
BLUE="#0068A7"
GREEN="#007753"
VIOLET="#7E418E"
INK="#122C40"
LIGHT="#DCE2E5"
TEAL="#006C65"
WIDTH=6.50  # in. Matches the LaTeX text block without scaling.
mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":[FONT,"DejaVu Sans"],
    "font.size":9, "mathtext.fontset":"custom","mathtext.rm":FONT,
    "mathtext.it":FONT+":italic","mathtext.bf":FONT+":bold",
    "mathtext.bfit":FONT+":bold:italic","mathtext.sf":FONT,
    "mathtext.cal":FONT+":italic","mathtext.fallback":"stixsans","axes.labelsize":9.5,"axes.labelpad":4.0,
    # Close the frame on every panel.
    "axes.spines.top":True,"axes.spines.right":True,
    "axes.spines.bottom":True,"axes.spines.left":True,
    "axes.linewidth":.84,"axes.edgecolor":BLACK,"axes.axisbelow":True,
    "axes.labelcolor":BLACK,"text.color":BLACK,
    "xtick.color":BLACK,"ytick.color":BLACK,
    "xtick.labelsize":8.2,"ytick.labelsize":8.2,
    "xtick.direction":"out","ytick.direction":"out",
    "xtick.major.width":.8,"ytick.major.width":.8,
    "xtick.major.size":3.0,"ytick.major.size":3.0,
    "xtick.major.pad":3.2,"ytick.major.pad":3.2,
    "xtick.minor.width":.65,"ytick.minor.width":.65,
    "xtick.minor.size":1.9,"ytick.minor.size":1.9,
    "legend.fontsize":8.6,"legend.frameon":False,"legend.borderaxespad":0,
    "pdf.fonttype":42,"ps.fonttype":42,"axes.unicode_minus":True,
    "lines.solid_capstyle":"round","lines.dash_capstyle":"butt",
    "pdf.compression":7, "savefig.facecolor":"white","figure.facecolor":"white",
})
ARMS = ("repeat","coupled","independent","greedy_D")
ARMLABEL = ("Replication","Correlated",r"Independent $p_{\mathrm{C}}$","Sequential $D$")
PREFIX = ("FL_BY","BIC","AIC")
FITS = (*PREFIX,"full")
TARGET = r"Targeted at $p_{\mathrm{C}}$"
SEVEN_ARMS = (*ARMS,"weighted_Ds","fixed","weighted_Ds_170")
SEVEN_LABELS = (*ARMLABEL,TARGET,"170 kPa","170 kPa, targeted")
METHODS = {
    # symbol, colour, face colour, legend label
    "FL_BY":("s",RED,RED,"Conditional BY"),
    "marginal_BY":("o",BLUE,"white","Marginal BY"),
    "BIC":("v",VIOLET,VIOLET,"BIC"),
    "AIC":("^",GREEN,"white","AIC"),
    "full":("o",INK,"white","All four terms")
}
TEMPS={
    230:("o",BLUE,BLUE,"230 °C"),
    240:("s",RED,"white","240 °C"),
    250:("^",GREEN,GREEN,"250 °C"),
}

AUTHOR = "Olanrewaju M. Daramola"

def save(fig, name, title):
    fig.savefig(OUT/(name+".pdf"),metadata={"Author":AUTHOR,"Creator":"Matplotlib","Title":title,
                                          "CreationDate":None,"ModDate":None})
    # The notebook shows the same panels in frontends without a PDF viewer.
    if os.environ.get("HW_PREVIEWS") == "1":
        fig.savefig(OUT/(name+".png"), dpi=220, metadata={"Author":AUTHOR,"Title":title})
    plt.close(fig)
def rows(file, parts):
    (OUT/(file+"_rows.tex")).write_text("\n".join(parts)+"\n")
def row(parts):
    return " & ".join(str(s) for s in parts) + r" \\"

def mark(style,size=4.35):
    sym,c,fc,_=style
    return dict(marker=sym,markersize=size,markerfacecolor=fc,markeredgecolor=c,
                markeredgewidth=.92 if fc=="white" else .62,color=c)
def key(style,size=4.8,line="none"):
    return Line2D([],[],**mark(style,size),linestyle=line,lw=1.15,label=style[3])
def legend(fig,artists,cy,*,gap=1.6,handle=1.45):
    return fig.legend(handles=artists,loc="center",bbox_to_anchor=(.5,cy),
                      handlelength=handle,handletextpad=.48,ncols=len(artists),
                      columnspacing=gap,borderpad=0,markerscale=1.)
def error_axis(ax,low,high,ticks):
    """Logarithmic axis for errors that differ by more than a factor of ten."""
    ax.set_xscale("log")
    ax.set_xlim(low,high)
    ax.set_xticks(ticks,[str(v) for v in ticks])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
def panel(ax,letter,label,dy=1.07):
    ax.text(0,dy,"("+letter+")",weight="bold",size=9.7,
            ha="left",va="baseline",transform=ax.transAxes)
    ax.annotate(label,xy=(0,dy),xycoords="axes fraction",xytext=(16,0),
                textcoords="offset points",ha="left",va="baseline",fontsize=9.2)
def target(ax,y):
    ax.axhline(y,c=GRAY,lw=.82,ls=(0,(4,2.8)),zorder=.7)
def bars(x,lo,hi):
    """Lengths of error bars. Rounding can put a limit of 100% just below the estimate."""
    err=np.stack((x-lo,hi-x))
    assert (err>-1e-9).all()
    return np.maximum(err,0)
def prop_labels(ax,ticks):
    ax.set_yticks(ticks,[f"{v:.1f}" for v in ticks])
def compact_key(fig,labels,cy):
    return legend(fig,[key(METHODS[m]) for m in labels],cy,gap=2.4,handle=1.1)

def calplot():
    data=pd.DataFrame(json.loads((BASE/"results/calibration.json").read_text())["cells"])
    names={"FL_BY":"FDR conditional (BY)","marginal_BY":"FDR marginal (BY)",
           "BIC":"BIC","AIC":"AIC"}
    cond=[("global_null","randomized",.05,"FDP","No adsorption","Probability of any selection"),
          ("main","coupled_0.5",.05,"FDP",r"$\rho=0.50$","False discovery rate"),
          ("main","coupled_0.95",.20,"power",r"$\rho=0.95$","Power")]
    fig,axes=plt.subplots(1,3,figsize=(WIDTH,2.49))
    fig.subplots_adjust(left=.084,right=.991,bottom=.285,top=.854,wspace=.405)
    ticks=[12,24,48,96,192]
    for i,(ax,(scenario,design,sigma,metric,title,ylab)) in enumerate(zip(axes,cond)):
        part=data[(data.scenario==scenario)&(data.design==design)&(data.sigma==sigma)]
        panel(ax,"abc"[i],title,dy=1.094)
        ax.set_ylabel(ylab)
        ax.set_xlim(-.54,4.54)
        ax.set_xticks(range(len(ticks)),[str(x) for x in ticks])
        if i<2:
            ax.set_ylim(-.019,.46)
            prop_labels(ax,np.arange(0,.41,.10))
            target(ax,.10)
        else:
            ax.set_ylim(-.04,1.04)
            prop_labels(ax,np.arange(0,1.01,.2))
        for k,(m,name) in enumerate(names.items()):
            a=part[part.method==name].sort_values("n")
            assert a.n.tolist()==ticks
            x=np.arange(5)+(k-1.5)*.232
            err=2*a[metric+"_se"].to_numpy()
            y=a[metric].to_numpy()
            assert (y-err>ax.get_ylim()[0]).all() and (y+err<ax.get_ylim()[1]).all()
            ax.errorbar(x,y,err,**mark(METHODS[m],3.78),ls="none",elinewidth=.85,
                        ecolor=METHODS[m][1],capsize=1.6,zorder=3)
    fig.text(.536,.122,"Number of runs",size=9.5,ha="center")
    compact_key(fig,names,.044)
    save(fig,"Figure_1","False discovery rate and power at five sample sizes")

def spaceplot():
    """One simulated experiment of worked_example.py in the plane of the pressures of A and C."""
    from worked_example import designs,DELTA,SIGMA
    import targeted as tg
    rng=np.random.default_rng(ds.cell_seed(ds.SEEDLABEL,DELTA,SIGMA,0))
    arms=designs(rng,0)
    error=np.exp(SIGMA*rng.standard_normal(24))
    first=arms["coupled"][:12]
    K={s:v/.9 for s,v in zip(ds.SPECIES,(1.,1.,DELTA)) if v}
    rates=ds.FAMILY.rate(ds.mapping(first),ds.A_TRUE,K)*error[:12]
    aimed=tg.designs(first,rates,ds.FAMILY)
    for name in ("weighted_Ds","weighted_Ds_170"):
        arms[name]=np.vstack([first,aimed[name]])
    fig,axes=plt.subplots(2,4,figsize=(WIDTH,3.95))
    fig.subplots_adjust(left=.075,right=.992,bottom=.118,top=.925,hspace=.36,wspace=.13)
    shade=mpl.colors.LinearSegmentedColormap.from_list("pB",["#FFFFFF","#A9CCE3","#2E7FB5","#0B3553"])
    norm=mpl.colors.Normalize(10,100)
    pitch=6.6  # kPa between runs drawn side by side
    for k,(ax,arm,label) in enumerate(zip(axes.flat,SEVEN_ARMS,SEVEN_LABELS)):
        panel(ax,"abcdefg"[k],label,dy=1.055)
        new=100*arms[arm][12:]
        assert len(new)==12 and np.array_equal(arms[arm][:12],first)
        ax.scatter(100*first[:,0],100*first[:,2],s=9,c="#A3ABB1",linewidths=0,zorder=2)
        for point in np.unique(new[:,[0,2]],axis=0):
            same=new[(new[:,[0,2]]==point).all(axis=1)]
            pB=np.sort(same[:,1])
            cols=min(3,len(pB)); rows_=int(np.ceil(len(pB)/cols))
            for i,b in enumerate(pB):
                r,c=divmod(i,cols)
                width=min(cols,len(pB)-r*cols)
                ax.plot(point[0]+(c-(width-1)/2)*pitch,point[1]+((rows_-1)/2-r)*pitch,"s",ms=4.1,
                        mfc=shade(norm(b)),mec=BLACK,mew=.55,zorder=3)
        ax.plot(20,80,"*",ms=9.5,mfc=RED,mec="white",mew=.6,zorder=5)
        ax.plot(42.5,42.5,"D",ms=4.8,mfc=RED,mec="white",mew=.6,zorder=5)
        ax.set(xlim=(-6,116),ylim=(-6,116),xticks=[10,55,100],yticks=[10,55,100])
        ax.set_aspect("equal")
        if k%4: ax.set_yticklabels([])
        else: ax.set_ylabel(r"$p_{\mathrm{C}}$ (kPa)",labelpad=1.5)
        if k<3: ax.set_xticklabels([])
        else: ax.set_xlabel(r"$p_{\mathrm{A}}$ (kPa)",labelpad=2)
    info=axes[1,3]; info.set_axis_off()
    box=info.get_position()
    handles=[Line2D([],[],ls="none",marker="o",ms=3.2,mfc="#A3ABB1",mec="none",label="First 12 runs"),
             Line2D([],[],ls="none",marker="s",ms=4.6,mfc=shade(.45),mec=BLACK,mew=.55,label="Next 12 runs"),
             Line2D([],[],ls="none",marker="D",ms=5,mfc=RED,mec="white",mew=.6,label="Outlet, $x=0.5$"),
             Line2D([],[],ls="none",marker="*",ms=9.5,mfc=RED,mec="white",mew=.6,label="Outlet, $x=0.8$")]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(box.x0+.012,box.y1+.012),handletextpad=.5,labelspacing=.55,handlelength=1.1)
    bar=fig.add_axes([box.x0+.022,box.y0+.075,box.width*.80,.026])
    cb=fig.colorbar(mpl.cm.ScalarMappable(norm,shade),cax=bar,orientation="horizontal",ticks=[10,55,100])
    cb.outline.set_linewidth(.7); cb.ax.tick_params(length=2.2,pad=2)
    fig.text(box.x0+.022,box.y0+.117,r"$p_{\mathrm{B}}$, next runs (kPa)",size=8.6,ha="left",va="bottom")
    save(fig,"Figure_2","Partial pressures in one simulated experiment with seven designs")

def omission(x,delta,plug):
    """Percentage error in catalyst mass when the term for C is omitted from the dual-site equation."""
    z=np.linspace(0,x,4001) if plug else np.array([x])
    p=1.7*np.stack([2-2*z,2-2*z,2*z])/(5-2*z)
    reduced=1+(p[0]+p[1])/.9
    drive=p[0]*p[1]
    omit,true=(h**2/drive for h in (reduced,reduced+delta*p[2]/.9))
    if plug: omit,true=(np.trapezoid(v,z) for v in (omit,true))
    return float(np.squeeze(100*(omit/true-1)))

GROUPS=(("A, B and C","#B4BCC2","A, B and C kept"),("C omitted","#EFA25C","C omitted"),("A omitted","#8E2B05","A omitted"),("Other","#13171B","Other"))
def error_records():
    """Signed errors after the conditional BY test and the full fit under weak inhibition."""
    use=["delta_C","sigma","rep","design","method","terms","ratio80"]
    d=pd.read_csv(R/"design_records.csv.gz",keep_default_na=False,usecols=use)
    d=d[(d.delta_C==.25)&(d.sigma==.1)]
    t=pd.read_csv(R/"targeted_records.csv.gz",keep_default_na=False,usecols=["case",*use[2:]])
    t=t[(t.case=="dual_site_0.25_0.1")&(t.design=="weighted_Ds")]
    d=pd.concat([d,t],ignore_index=True)
    d=d[d.method.isin(["FL_BY","full"])]
    d["error"]=100*(d.ratio80.astype(float)-1)
    has={s:d.terms.str.contains(s) for s in "ABC"}
    d["group"]="Other"
    d.loc[has["A"]&has["B"]&has["C"],"group"]="A, B and C"
    d.loc[has["A"]&has["B"]&~has["C"],"group"]="C omitted"
    d.loc[~has["A"],"group"]="A omitted"
    return d

def errorplot():
    d=error_records()
    saved=pd.read_csv(R/"sizing_direction_terms.csv").query("case=='dual_site_0.25_0.1' and method=='FL_BY'")
    saved=saved.set_index(["design","selected"]).n
    for (arm,g),part in d[d.method=="FL_BY"].groupby(["design","group"]):
        name={"C omitted":"A and B without C","A omitted":"without A","Other":"other"}.get(g,g)
        assert len(part)==saved[arm,name]
    fig=plt.figure(figsize=(WIDTH,3.45))
    a=fig.add_axes([.082,.215,.325,.70])
    panel(a,"a","Omission of C",dy=1.035)
    x=np.linspace(.01,.95,95)
    for delta,c in ((.25,BLUE),(1.,VIOLET)):
        for plug,ls in ((False,"-"),(True,(0,(4,2)))):
            a.plot(100*x,[omission(v,delta,plug) for v in x],color=c,ls=ls,lw=1.3)
    a.axhline(0,c=GRAY,lw=.7)
    for v in (.5,.8): a.axvline(100*v,c=LIGHT,lw=.8,zorder=0)
    a.set(xlim=(0,97),ylim=(-82,4),xticks=[0,25,50,80],yticks=[-80,-60,-40,-20,0])
    a.set_xlabel("Conversion of A (%)"); a.set_ylabel("Error in catalyst mass (%)",labelpad=2)
    a.legend(handles=[Line2D([],[],color=BLUE,lw=1.3,label=r"$\delta_{\mathrm{C}}=0.25$"),Line2D([],[],color=VIOLET,lw=1.3,label=r"$\delta_{\mathrm{C}}=1$"),
                      Line2D([],[],color=BLACK,lw=1.3,label="CSTR"),Line2D([],[],color=BLACK,lw=1.3,ls=(0,(4,2)),label="Plug flow")],
             loc="lower left",bbox_to_anchor=(.04,.04),labelspacing=.35,handlelength=1.9)
    edges=np.arange(-50,122.5,2.5)
    cases=(("coupled","Correlated",.553,.362,(0,5,10)),("greedy_D","Sequential $D$",.384,.140,(0,10,20)),
           ("weighted_Ds",TARGET,.215,.140,(0,15,30)))
    for k,(arm,label,bottom,height,ticks) in enumerate(cases):
        ax=fig.add_axes([.500,bottom,.488,height])
        s=d[(d.design==arm)&(d.method=="FL_BY")]
        f=d[(d.design==arm)&(d.method=="full")]
        assert len(s)==len(f)==ds.REPS and (s.error>-50).all() and (s.error>120).sum()<=4 and f.error.between(-50,120).all()
        base=np.zeros(len(edges)-1)
        for g,c,_ in GROUPS:
            h=np.histogram(s.error[s.group==g],edges)[0]*100/ds.REPS
            ax.bar(edges[:-1],h,2.5,bottom=base,align="edge",color=c,linewidth=0,zorder=2)
            base+=h
        h=np.histogram(f.error,edges)[0]*100/ds.REPS
        ax.stairs(h,edges,color=INK,lw=.95,zorder=3)
        ax.set_ylim(0,1.12*max(base.max(),h.max()))
        ax.set_yticks(ticks)
        ax.axvline(0,c=GRAY,lw=.7,ls=(0,(4,2.8)),zorder=1)
        ax.set_xlim(-50,120)
        ax.set_xticks([-50,-25,0,25,50,75,100])
        if k<2: ax.set_xticklabels([])
        top=1-.055/height
        ax.text(.60,top,"("+"bcd"[k]+")",weight="bold",size=9.7,ha="left",va="center",transform=ax.transAxes)
        ax.annotate(label,xy=(.60,top),xycoords="axes fraction",xytext=(16,0),textcoords="offset points",ha="left",va="center",fontsize=9.2)
    ax.set_xlabel("Signed error in catalyst mass at 80% conversion (%)")
    fig.text(.443,.565,"Simulations (%)",rotation=90,ha="center",va="center",size=9.5)
    from matplotlib.patches import Patch
    fig.legend(handles=[*[Patch(color=c,label=name) for _,c,name in GROUPS[:3]],Line2D([],[],color=INK,lw=.95,label="Fit of all four terms")],loc="center",bbox_to_anchor=(.60,.035),ncols=4,columnspacing=1.5,handlelength=1.2,handletextpad=.5)
    save(fig,"Figure_3","Error in catalyst mass from omitted adsorption terms")

def with_new_designs(d):
    """Add the 170 kPa and targeted designs to the summary of the dual-site equation."""
    fixed=pd.read_csv(R/"pressure_summary.csv").assign(design="fixed")
    t=pd.read_csv(R/"targeted_summary.csv")
    main=t.case.str.extract(r"^dual_site_([\d.]+)_([\d.]+)$").astype(float)
    t=t.assign(delta_C=main[0],sigma=main[1])[main[0].notna()]
    return pd.concat([d,fixed,t],ignore_index=True)

def designplot(d):
    d=with_new_designs(d)
    fig,axes=plt.subplots(2,3,figsize=(WIDTH,6.75),gridspec_kw={"height_ratios":[.90,1.10]})
    fig.subplots_adjust(left=.187,right=.988,bottom=.116,top=.943,hspace=.40,wspace=.15)
    pos=np.arange(len(SEVEN_ARMS))
    bounds=pd.read_csv(R/"design_figure_intervals.csv")
    assert len(bounds)==84 and (bounds.sigma==.1).all()
    for j,(delta,sub) in enumerate(((0,"0"),(.25,"0.25"),(1,"1"))):
        part=d[(d.delta_C==delta)&(d.sigma==.1)]
        for i,metric in enumerate(("selected_C","median_pct80")):
            ax=axes[i,j]
            letter="abcdef"[3*i+j]
            panel(ax,letter,rf"$\delta_\mathrm{{C}}={sub}$",dy=1.061)
            ax.set_ylim(len(pos)-.47,-.53)
            ax.set_yticks(pos,SEVEN_LABELS if j==0 else [""]*len(pos))
            ax.tick_params(axis="y",length=0,pad=5,labelsize=8.5)
            for h in pos[1:]-.5:
                ax.axhline(h,c=LIGHT,lw=.55,zorder=0)
            if i==0:
                ax.set_xlim(-4.5,104.5)
                ax.set_xticks([0,25,50,75,100])
            else:
                error_axis(ax,1.05,56,[2,5,10,20,40])
            methods=PREFIX if i==0 else FITS
            offsets=(-.27,0,.27) if i==0 else (-.326,-.109,.109,.326)
            for offset,m in zip(offsets,methods):
                a=part[part.method==m].set_index("design").loc[list(SEVEN_ARMS)]
                assert (a.n==ds.REPS).all()
                b=bounds[(bounds.delta_C==delta)&(bounds.method==m)].set_index("design").loc[list(SEVEN_ARMS)]
                np.testing.assert_allclose(a[metric],b[metric])
                prefix,scale=(("selection",100.),("median",1.))[i]
                x=a[metric].to_numpy()*scale
                lo=b[prefix+"_low"].to_numpy()*scale
                hi=b[prefix+"_high"].to_numpy()*scale
                err=bars(x,lo,hi)
                assert (lo>ax.get_xlim()[0]).all() and (hi<ax.get_xlim()[1]).all()
                ax.errorbar(x,pos+offset,xerr=err,**mark(METHODS[m],3.78),
                            ls="none",elinewidth=.85,capsize=1.63,zorder=3)
    fig.text(.587,.553,"Product term selected (% of simulations)",ha="center",size=9.5)
    fig.text(.587,.061,"Median absolute percentage error in catalyst mass (%)",ha="center",size=9.5)
    compact_key(fig,FITS,.021)
    save(fig,"Figure_4","Term selection and error in catalyst mass for seven experimental designs")

def with_targeted_cases(c):
    return pd.concat([c,pd.read_csv(R/"targeted_summary.csv").rename(
        columns={"median_low80":"median_low","median_high80":"median_high"})],ignore_index=True)

def caseplot(c):
    """Three cases that differ from Figure 4 in the rate law, correlation or adsorption."""
    c=with_targeted_cases(c)
    arms=(*ARMS,"weighted_Ds","weighted_Ds_170")
    labels=(*ARMLABEL,TARGET,"170 kPa, targeted")
    fig,axes=plt.subplots(1,3,figsize=(WIDTH,3.50))
    fig.subplots_adjust(left=.187,right=.988,bottom=.226,top=.896,wspace=.15)
    pos=np.arange(len(arms))
    panels=(("single_site_0.25","Single-site equation","median_pct80"),
            ("correlation_0.50",r"$\rho=0.50$","median_pct80"),
            ("no_adsorption","No adsorption","any_false"))
    for i,(ax,(case,title,metric)) in enumerate(zip(axes,panels)):
        panel(ax,"abc"[i],title,dy=1.075)
        ax.set_ylim(len(pos)-.47,-.53)
        ax.set_yticks(pos,labels if i==0 else [""]*len(pos))
        ax.tick_params(axis="y",length=0,pad=5,labelsize=8.5)
        for h in pos[1:]-.5:
            ax.axhline(h,c=LIGHT,lw=.55,zorder=0)
        if metric=="median_pct80":
            error_axis(ax,1.5,27,[2,5,10,20])
        else:
            ax.set_xlim(-1.8,42)
            ax.set_xticks([0,10,20,30,40])
        methods=FITS if i<2 else PREFIX
        offsets=(-.326,-.109,.109,.326) if i<2 else (-.27,0,.27)
        for offset,m in zip(offsets,methods):
            a=c[(c.case==case)&(c.method==m)].set_index("design").loc[list(arms)]
            assert (a.n==ds.REPS).all()
            if metric=="median_pct80":
                x,lo,hi=(a[v].to_numpy() for v in (metric,"median_low","median_high"))
            else:
                x=100*a[metric].to_numpy()
                ends=[wilson(v*ds.REPS,ds.REPS) for v in a[metric]]
                lo,hi=100*np.array(ends).T
            assert (lo>ax.get_xlim()[0]).all() and (hi<ax.get_xlim()[1]).all()
            ax.errorbar(x,pos+offset,xerr=bars(x,lo,hi),**mark(METHODS[m],3.78),
                        ls="none",elinewidth=.85,capsize=1.63,zorder=3)
    left=(axes[0].get_position().x0+axes[1].get_position().x1)/2
    box=axes[2].get_position()
    fig.text(left,.120,"Median absolute percentage error in catalyst mass (%)",ha="center",size=9.5)
    fig.text((box.x0+box.x1)/2,.120,"Any term selected (%)",ha="center",size=9.5)
    compact_key(fig,FITS,.040)
    save(fig,"Figure_5","Effect of experimental design for three further simulation cases")

def planplot():
    source=pd.read_csv(R/"planning.csv")
    fig,ax=plt.subplots(1,2,figsize=(WIDTH,2.88),gridspec_kw={"width_ratios":[1.33,1]})
    fig.subplots_adjust(left=.093,right=.991,top=.864,bottom=.284,wspace=.20)
    for k,lab in enumerate(("Fitted water adsorption constant","Eight times the original sample size")):
        a=ax[k]
        panel(a,"ab"[k],lab,dy=1.103)
        a.set_ylim(.29,1.045)
        prop_labels(a,[.4,.6,.8,1.])
        target(a,.80)
    ax[0].set_ylabel("Power for the water term")
    ax[0].set_xticks([100,150,200,250,300])
    ax[0].set_xlim(92,319)
    ax[0].set_xlabel("Total number of runs")
    ax[1].set_xticks([0,1,2],["Half","Fitted","Double"])
    ax[1].set_xlim(-.42,2.42)
    ax[1].set_xlabel("Assumed water adsorption constant")
    for j,(temp,style) in enumerate(TEMPS.items()):
        a=source[source.temperature_C==temp]
        for k,b in enumerate([a[a.effect_multiplier==1].sort_values("total_runs"),
                              a[a.multiple==8].sort_values("effect_multiplier")]):
            assert len(b)==(6,3)[k]
            x=b.total_runs.to_numpy() if k==0 else np.arange(3)+(j-1)*.145
            y=b.power.to_numpy()
            err=np.stack([y-b.mc95_low.to_numpy(),np.maximum(0,b.mc95_high.to_numpy()-y)])
            assert (y-err[0]>.29).all() and (y+err[1]<1.045).all()
            if k==0:
                ax[k].plot(x,y,color=style[1],ls=("-","--","-.")[j],lw=1.05,zorder=1.2)
            ax[k].errorbar(x,y,yerr=err,**mark(style,4.1),ls="none",
                         lw=1.05,elinewidth=.87,capsize=1.9,zorder=4-j)
    legend(fig,[key(v,4.55,("-","--","-.")[j]) for j,v in enumerate(TEMPS.values())],.049,gap=2.6,handle=2.2)
    save(fig,"Figure_S2","Power to detect water adsorption at different sample sizes and adsorption constants")

def powerplot():
    """Exact archived settings, separated by sample-size group. No jitter."""
    import term_checks as tc
    q=tc.atlas()
    params=pd.read_csv(R/"run_count_fits.csv")
    curve_color="#982E07"
    fig,ax=plt.subplots(1,2,figsize=(WIDTH,2.88))
    fig.subplots_adjust(left=.091,right=.991,top=.863,bottom=.286,wspace=.19)
    for j,(a,row_) in enumerate(zip(ax,params.itertuples())):
        frame=q[q.n>=row_.n_min]
        assert len(frame)==row_.cells
        a.set_xscale("log")
        a.set_xlim(.69,2625)
        a.set_ylim(-.04,1.04)
        a.set_xticks([1,10,100,1000],["1","10","100","1000"])
        a.xaxis.set_minor_locator(ticker.LogLocator(base=10,subs=[2,5]))
        a.xaxis.set_minor_formatter(ticker.NullFormatter())
        prop_labels(a,np.arange(0,1.01,.2))
        if not j:
            a.set_ylabel("Power for the B term")
        panel(a,"ab"[j],("All sizes, 12–192 runs","Restricted fit, 24–192 runs")[j],dy=1.093)
        a.plot([a.get_xlim()[0],row_.z80,row_.z80],[.8,.8,a.get_ylim()[0]],
               lw=.85,c=GRAY,ls=(0,(4,2.8)),zorder=1)
        for small,marker,color,fc,ms in ((False,"o",BLUE,BLUE,2.4),(True,"^",BLACK,"white",3.1)):
            part=frame[(frame.n<24)==small]
            if len(part):
                a.plot(part.z,part.power,ls="none",c=color,marker=marker,ms=ms,
                       mec=color,mew=.62,mfc=fc,zorder=2+int(small))
        z=np.geomspace(.86,2090,500)
        fit=tc.logistic(np.log(z),row_.a,row_.b)
        # A thin white edge separates the curve from dense symbols in grayscale.
        a.plot(z,fit,color="white",lw=1.99,zorder=3.5)
        a.plot(z,fit,color=curve_color,lw=1.32,zorder=4)
        a.text(row_.z80*1.42,.19,rf"$\psi_{{80}}={row_.z80:.1f}$",fontsize=9,va="center")
    fig.text(.535,.141,r"Scaled adsorption strength,  $\psi=\delta_\mathrm{B}\sqrt{n}/\sigma$",
             size=9.5,ha="center")
    legend(fig,[Line2D([],[],ls="none",color=BLACK,marker="^",mec=BLACK,mfc="white",
                       ms=4.45,mew=.88,label="12 or 16 runs"),
                Line2D([],[],ls="none",marker="o",ms=3.55,color=BLUE,label="24–192 runs"),
                Line2D([],[],lw=1.32,color=curve_color,label="Logistic fit")],.043,gap=2.0,handle=1.75)
    save(fig,"Figure_S1","Run count and the fitted 80% power threshold in randomized designs")

def tables(d,c):
    def fdr4(value):
        # Resolve decimal halfway cases consistently in the two FDR tables.
        return str(Decimal(str(value)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
    cal=pd.read_csv(R/"calibration_audit.csv")
    # Add the t reference for the same statistic after the permutation tests.
    t=pd.read_csv(R/"robust_t_audit.csv").query("method=='HC3 t (BY)'")
    cal=pd.concat([cal[:4],t,cal[4:]],ignore_index=True)
    names=["Marginal BY","Marginal BH","Conditional BY","Conditional BH",r"HC3 $t$ + BY",
           "AIC","AICc","BIC",r"Wald $t$","Lasso","Forward selection"]
    assert cal.method.tolist()==["FDR marginal (BY)","FDR marginal (BH)","FDR conditional (BY)",
                                  "FDR conditional (BH)","HC3 t (BY)","AIC","AICc","BIC","Wald t-test",
                                  "Lasso-CV","No gate (forward)"]
    assert (cal.settings==320).all()
    clear=pd.read_csv(R/"calibration_exceedance.csv").set_index("method")
    np.testing.assert_array_equal(clear.above[cal.method],cal.over_10pct)
    primary=[row([n,fdr4(r.main_peak),fdr4(r.product_peak),fdr4(r.null_max),
                  r.over_10pct,clear.clear[r.method]]) for n,r in zip(names,cal.itertuples())]
    tails=pd.read_csv(R/"sensitivity/direction_settings.csv")
    assert len(tails)==320 and not tails.duplicated(["scenario","design","n","sigma"]).any()
    worst=tails.groupby("scenario")[["two_FDP","upper_FDP"]].max()
    ordered=worst.loc[["main","product_inhibition","global_null"]]
    np.testing.assert_allclose(ordered.two_FDP,[cal.loc[2,k] for k in ("main_peak","product_peak","null_max")])
    primary.insert(3,row(["Upper-tail BY",*map(fdr4,ordered.upper_FDP),
                          *clear.loc["Upper-tail BY",["above","clear"]]]))
    rows("Calibration",primary)
    parts=[]
    designs=with_new_designs(d)
    direction=pd.read_csv(R/"sizing_direction.csv").set_index(["case","design","method"])
    for k,(a,al) in enumerate((("coupled","Correlated"),("greedy_D",r"Sequential $D$"),
                               ("weighted_Ds",r"Targeted at $p_{\rm C}$"),("fixed","170 kPa"),
                               ("weighted_Ds_170","170 kPa, targeted"))):
        if k: parts.append(r"\addlinespace[3pt]")
        weak=designs[(designs.delta_C==.25)&(designs.sigma==.1)&(designs.design==a)].set_index("method")
        for j,m in enumerate(FITS):
            ss=weak.loc[m]
            selection=(["---"]*3 if m=="full" else
                       [fdr4(ss.FDP),f"{ss.selected_C:.3f}",f"{ss.exact:.3f}"])
            parts.append(row([al if j==0 else "",("Test","BIC","AIC","All")[j],*selection,
                              f"{ss.median_pct50:.1f}",f"{ss.median_pct80:.1f}",
                              f"{direction.loc[('dual_site_0.25_0.1',a,m),'p90_pct80']:.1f}",
                              f"{100*direction.loc[('dual_site_0.25_0.1',a,m),'too_small']:.0f}"]))
    rows("Design",parts)
    meth=pd.read_csv(R/"methanol_sensitivity.csv")
    parts=[]
    for t in (230,240,250,260):
        z=meth[meth.temperature_C==t].set_index(["specification","term"])
        assert z.n.nunique()==1
        vals=[z.loc[("original_5","CO2"),m] for m in ["by_T","by_across_T"]]
        vals+=[z.loc[c,"by_across_T"] for c in [("expanded_6","CO2"),("expanded_6","H2O_over_H2"),
                                                ("published_basis_3","H2O_over_H2")]]
        parts.append(row([t,z.n.iloc[0]]+[f"{v:.4f}" for v in vals]))
    rows("Methanol",parts)
    b=pd.read_csv(R/"methanol_block_summary.csv")
    parts=[]
    for t,ss in b.groupby("temperature_C"):
        assert ss.n.nunique()==ss.blocks.nunique()==1
        z=ss.set_index(["library","model"])
        vals=[z.loc[(l,m),"rmse_log"] for l in ("original_5","expanded_6","published_basis_3")
              for m in ("selected","full")]
        parts.append(row([t,ss.n.iloc[0],ss.blocks.iloc[0]]+[f"{v:.3f}" for v in vals]))
    rows("Blocks",parts)
    parts=[]
    for k,a in enumerate(ARMS):
        if k: parts.append(r"\addlinespace[3pt]")
        weak=d[(d.delta_C==.25)&(d.design==a)].set_index(["sigma","method"])
        for j,m in enumerate(["FL_BY","HC3_t_BY","marginal_BY","BIC","AIC","full","known"]):
            ml=["Conditional BY",r"HC3 $t$ + BY","Marginal BY","BIC","AIC","All four terms","A, B and C only"][j]
            vals=[]
            for s in (.05,.1):
                q=weak.loc[(s,m)]
                vals+=["---" if m in ("full","known") else f"{q.selected_C:.3f}",
                       f"{q.median_pct80:.1f}",f"{q.p90_pct80:.1f}"]
            parts.append(row([ARMLABEL[k] if j==0 else "",ml]+vals))
    rows("Further",parts)
    # Criteria for choosing the additional runs.
    t=pd.read_csv(R/"targeted_summary.csv")
    earlier=pd.concat([d.assign(case=[f"dual_site_{x:g}_{s:g}" for x,s in zip(d.delta_C,d.sigma)]),c],
                      ignore_index=True)
    every=pd.concat([earlier[earlier.design=="greedy_D"],t]).set_index(["case","design","method"])
    parts=[]
    for k,(case,name) in enumerate((
            ("dual_site_0.25_0.1",r"Dual-site, $\delta_{\rm C}=0.25$, $\sigma=0.10$"),
            ("dual_site_0.25_0.05",r"Dual-site, $\delta_{\rm C}=0.25$, $\sigma=0.05$"),
            ("dual_site_0_0.1",r"Dual-site, $\delta_{\rm C}=0$, $\sigma=0.10$"),
            ("no_adsorption",r"Dual-site, no adsorption, $\sigma=0.10$"),
            ("single_site_0.25",r"Single-site, $\delta_{\rm C}=0.25$, $\sigma=0.10$"))):
        if k: parts.append(r"\addlinespace[2pt]")
        parts.append(r"\multicolumn{8}{@{}l}{\emph{"+name+r"}}\\")
        for a,al in (("greedy_D","$D$, unweighted"),("weighted_D","$D$, weighted"),
                     ("Ds","$D_s$, unweighted"),("weighted_Ds","$D_s$, weighted"),
                     ("weighted_Ds_170","$D_s$, weighted, 170 kPa")):
            q=[every.loc[(case,a,m)] for m in ("FL_BY","BIC","full")]
            parts.append(row([al]+[f"{v.selected_C:.3f}" for v in q[:2]]+[fdr4(v.FDP) for v in q[:2]]+
                             [f"{v.median_pct80:.1f}" for v in q]))
    rows("Targeted",parts)
    # Every case at a standard deviation of 0.10 except weak inhibition, which is in Table S9.
    weak=r"$\delta_{\rm C}=0.25$"
    blocks=[(r"Dual-site, $\rho=0.95$, $\delta_{\rm C}=0$",0.),
            (r"Dual-site, $\rho=0.95$, $\delta_{\rm C}=1$",1.),
            (r"Dual-site, $\rho=0.80$, "+weak,"correlation_0.80"),
            (r"Dual-site, $\rho=0.50$, "+weak,"correlation_0.50"),
            (r"Dual-site, $\rho=0.95$, no adsorption","no_adsorption"),
            (r"Single-site, $\rho=0.95$, $\delta_{\rm C}=0$","single_site_0"),
            (r"Single-site, $\rho=0.95$, "+weak,"single_site_0.25"),
            (r"Single-site, $\rho=0.95$, $\delta_{\rm C}=1$","single_site_1")]
    first=with_new_designs(d).query("sigma==.1").set_index(["delta_C","design","method"])
    further=with_targeted_cases(c).set_index(["case","design","method"])
    assert (further.n==ds.REPS).all()
    parts=[]
    for k,(name,key) in enumerate(blocks):
        if k: parts.append(r"\addlinespace[2pt]")
        parts.append(r"\multicolumn{11}{@{}l}{\emph{"+name+r"}}\\")
        grid=first if isinstance(key,float) else further
        for a,al in (*zip(ARMS,ARMLABEL),("weighted_Ds",r"Targeted at $p_{\rm C}$"),
                     ("weighted_Ds_170","170 kPa, targeted")):
            q=[grid.loc[(key,a,m)] for m in PREFIX]
            whole=grid.loc[(key,a,"full")]
            parts.append(row([al]+[f"{v.selected_C:.3f}" for v in q]+[fdr4(v.FDP) for v in q]+
                             [f"{v.median_pct80:.1f}" for v in q+[whole]]))
    rows("Cases",parts)
    cases={
        "weak_correlated":("Weak",2,"Correlated"),
        "weak_sequential":("Weak",2,r"Sequential $D$"),
        "weak_fixed":("Weak",2,"170 kPa"),
        "single_sequential":("Weak",1,r"Sequential $D$"),
        "absent_sequential":("A, B only",2,r"Sequential $D$"),
        "null_sequential":("None",2,r"Sequential $D$"),
    }
    tails=pd.read_csv(R/"sensitivity/tail_design.csv").set_index("case")
    noise=pd.read_csv(R/"sensitivity/rate_error_summary.csv").set_index(["case","floor"])
    assert len(tails)==6 and len(noise)==12 and (tails.n==10000).all() and (noise.attempts==10000).all()
    parts=[]
    for key,case in cases.items():
        ss=tails.loc[key]
        parts.append(row([*case,f"{ss.two_C:.4f}",f"{ss.upper_C:.4f}",
                          fdr4(ss.two_FDP),fdr4(ss.upper_FDP),
                          f"{ss.two_median80:.2f}",f"{ss.upper_median80:.2f}"]))
    rows("Tails",parts)
    parts=[]
    for i,(key,case) in enumerate(cases.items()):
        if i: parts.append(r"\addlinespace[3pt]")
        for level in (.01,.05):
            ss=noise.loc[key,level]
            parts.append(row([*(case if level==.01 else ("","","")),
                              int(100*level),f"{ss.invalid:,.0f}",f"{ss.nonpositive:,.0f}",
                              f"{ss.base_C:.4f}",f"{ss.mixed_C:.4f}",
                              fdr4(ss.base_FDP),fdr4(ss.mixed_FDP)]))
    rows("Noise",parts)
    # Designs under the additive error, with weights that ignore or include it.
    t=pd.read_csv(R/"sensitivity/targeted_noise.csv").set_index(["level","design"])
    assert (t.attempts==ds.REPS).all()
    parts=[]
    for k,level in enumerate((.01,.05)):
        if k: parts.append(r"\addlinespace[3pt]")
        for a,al in (("greedy_D",r"$D$, unweighted"),("weighted_D",r"$D$, weighted by $1/\widehat H^2$"),
                     ("weighted_D_error","$D$, weighted by the full variance"),
                     ("weighted_Ds",r"$D_s$, weighted by $1/\widehat H^2$"),
                     ("weighted_Ds_error","$D_s$, weighted by the full variance")):
            v=t.loc[(level,a)]
            parts.append(row([int(100*level) if a=="greedy_D" else "",al,f"{v.attempts-v.usable:,.0f}",
                              f"{v.selected_C:.3f}",fdr4(v.FDP),f"{v.test80:.1f}",f"{v.full80:.1f}"]))
    rows("TargetedNoise",parts)
    # Runs at the outlet composition and a negative correlation.
    t=pd.read_csv(R/"operating_point.csv").set_index(["study","design","method"])
    assert (t.n==ds.REPS).all()
    parts=[]
    for k,(study,name,arms) in enumerate((
            ("dual_site",r"Dual-site, $\rho=0.95$",(("greedy_D",r"Sequential $D$"),("outlet","Outlet composition"))),
            ("single_site",r"Single-site, $\rho=0.95$",(("greedy_D",r"Sequential $D$"),("outlet","Outlet composition"))),
            ("negative",r"Dual-site, $\rho=-0.95$",tuple(zip(ARMS,ARMLABEL))))):
        if k: parts.append(r"\addlinespace[2pt]")
        parts.append(r"\multicolumn{11}{@{}l}{\emph{"+name+r"}}\\")
        for a,al in arms:
            v={m:t.loc[(study,a,m)] for m in ("FL_BY","BIC","full")}
            parts.append(row([al]+[f"{v[m].selected_C:.3f}" for m in ("FL_BY","BIC")]+
                             [f"{x.median_pct50:.1f}" for x in v.values()]+[f"{x.median_pct80:.1f}" for x in v.values()]+
                             [f"{v[m].p90_pct80:.1f}" for m in ("FL_BY","full")]))
    rows("Outlet",parts)

def generate():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(R/"design_summary.csv")
    c=pd.read_csv(R/"scenario_summary.csv")
    assert len(d)==len(c)==168 and (d.n==ds.REPS).all() and (c.n==ds.REPS).all()
    calplot()
    spaceplot()
    errorplot()
    designplot(d)
    caseplot(c)
    planplot()
    powerplot()
    tables(d,c)
    print("Wrote five article figures, two supplementary figures and eleven editable table bodies to",OUT)

def main():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as directory:
        original_fonts = fm.fontManager.ttflist.copy()
        try:
            register_fonts(directory)
            generate()
        finally:
            fm.fontManager.ttflist[:] = original_fonts
            fm.fontManager._findfont_cached.cache_clear()

if __name__=="__main__":
    main()
