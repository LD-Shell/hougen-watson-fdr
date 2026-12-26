"""Generate the figures and editable table inputs from analytical results.

All panels are vector drawings. Use HW_FIGURES to redirect output. Figure 2
uses the median percentage errors from Table 2 with paired bootstrap intervals.
Figure 3 shows three of the further cases in scenarios.py. The supplement compares
two refits of the archived power study and gives the power calculations for
methanol synthesis. The graphical abstract contrasts correlated and sequential
D-optimal runs under weak inhibition with false selections when no species adsorbs.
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
    # Close the frame on every panel, including the graphical abstract.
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
FIVE_ARMS = (*ARMS,"fixed")
FIVE_LABELS = (*ARMLABEL,"170 kPa")
METHODS = {
    # symbol, colour, face colour, legend label
    "FL_BY":("s",RED,RED,"Conditional HC3 + BY"),
    "marginal_BY":("o",BLUE,"white","Marginal + BY"),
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

def with_fixed(d):
    fixed=pd.read_csv(R/"pressure_summary.csv").assign(design="fixed")
    return pd.concat([d,fixed],ignore_index=True)

def designplot(d):
    d=with_fixed(d)
    fig,axes=plt.subplots(2,3,figsize=(WIDTH,5.62),gridspec_kw={"height_ratios":[.90,1.10]})
    fig.subplots_adjust(left=.162,right=.988,bottom=.139,top=.931,hspace=.475,wspace=.17)
    pos=np.arange(len(FIVE_ARMS))
    bounds=pd.read_csv(R/"design_figure_intervals.csv")
    assert len(bounds)==60 and (bounds.sigma==.1).all()
    for j,(delta,sub) in enumerate(((0,"0"),(.25,"0.25"),(1,"1"))):
        part=d[(d.delta_C==delta)&(d.sigma==.1)]
        for i,metric in enumerate(("selected_C","median_pct80")):
            ax=axes[i,j]
            letter="abcdef"[3*i+j]
            panel(ax,letter,rf"$\delta_\mathrm{{C}}={sub}$",dy=1.061)
            ax.set_ylim(len(pos)-.47,-.53)
            ax.set_yticks(pos,FIVE_LABELS if j==0 else [""]*len(pos))
            ax.tick_params(axis="y",length=0,pad=5,labelsize=8.5)
            for h in pos[1:]-.5:
                ax.axhline(h,c=LIGHT,lw=.55,zorder=0)
            if i==0:
                ax.set_xlim(-4.5,104.5)
                ax.set_xticks([0,25,50,75,100])
            else:
                ax.set_xlim(-2,47)
                ax.set_xticks([0,10,20,30,40])
            methods=PREFIX if i==0 else FITS
            offsets=(-.27,0,.27) if i==0 else (-.326,-.109,.109,.326)
            for offset,m in zip(offsets,methods):
                a=part[part.method==m].set_index("design").loc[list(FIVE_ARMS)]
                assert (a.n==ds.REPS).all()
                b=bounds[(bounds.delta_C==delta)&(bounds.method==m)].set_index("design").loc[list(FIVE_ARMS)]
                np.testing.assert_allclose(a[metric],b[metric])
                prefix,scale=(("selection",100.),("median",1.))[i]
                x=a[metric].to_numpy()*scale
                lo=b[prefix+"_low"].to_numpy()*scale
                hi=b[prefix+"_high"].to_numpy()*scale
                err=bars(x,lo,hi)
                assert (lo>ax.get_xlim()[0]).all() and (hi<ax.get_xlim()[1]).all()
                ax.errorbar(x,pos+offset,xerr=err,**mark(METHODS[m],3.78),
                            ls="none",elinewidth=.85,capsize=1.63,zorder=3)
    fig.text(.575,.575,"Product term selected (% of simulations)",ha="center",size=9.5)
    fig.text(.575,.074,"Median absolute percentage error in catalyst mass (%)",ha="center",size=9.5)
    compact_key(fig,FITS,.026)
    save(fig,"Figure_2","Term selection and error in catalyst mass for five experimental designs")

def caseplot(c):
    """Three cases that differ from Figure 2 in the rate law, correlation or adsorption."""
    fig,axes=plt.subplots(1,3,figsize=(WIDTH,2.83))
    fig.subplots_adjust(left=.162,right=.988,bottom=.28,top=.871,wspace=.17)
    pos=np.arange(4)
    panels=(("single_site_0.25","Single-site equation","median_pct80"),
            ("correlation_0.50",r"$\rho=0.50$","median_pct80"),
            ("no_adsorption","No adsorption","any_false"))
    for i,(ax,(case,title,metric)) in enumerate(zip(axes,panels)):
        panel(ax,"abc"[i],title,dy=1.075)
        ax.set_ylim(3.53,-.53)
        ax.set_yticks(pos,ARMLABEL if i==0 else [""]*4)
        ax.tick_params(axis="y",length=0,pad=5,labelsize=8.5)
        for h in (.5,1.5,2.5):
            ax.axhline(h,c=LIGHT,lw=.55,zorder=0)
        if metric=="median_pct80":
            ax.set_xlim(-1,23.5)
            ax.set_xticks([0,5,10,15,20])
        else:
            ax.set_xlim(-1.8,42)
            ax.set_xticks([0,10,20,30,40])
        methods=FITS if i<2 else PREFIX
        offsets=(-.326,-.109,.109,.326) if i<2 else (-.27,0,.27)
        for offset,m in zip(offsets,methods):
            a=c[(c.case==case)&(c.method==m)].set_index("design").loc[list(ARMS)]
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
    fig.text(left,.150,"Median absolute percentage error in catalyst mass (%)",ha="center",size=9.5)
    fig.text((box.x0+box.x1)/2,.150,"Any term selected (%)",ha="center",size=9.5)
    compact_key(fig,FITS,.047)
    save(fig,"Figure_3","Effect of experimental design for three further simulation cases")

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
        a.text(row_.z80*1.42,.19,rf"$z_{{80}}={row_.z80:.1f}$",fontsize=9,va="center")
    fig.text(.535,.141,r"Scaled adsorption strength,  $z=\delta_\mathrm{B}\sqrt{n}/\sigma$",
             size=9.5,ha="center")
    legend(fig,[Line2D([],[],ls="none",color=BLACK,marker="^",mec=BLACK,mfc="white",
                       ms=4.45,mew=.88,label="12 or 16 runs"),
                Line2D([],[],ls="none",marker="o",ms=3.55,color=BLUE,label="24–192 runs"),
                Line2D([],[],lw=1.32,color=curve_color,label="Logistic fit")],.043,gap=2.0,handle=1.75)
    save(fig,"Figure_S1","Run count and the fitted 80% power threshold in randomized designs")

def ga(d,c):
    """Experimental design and adsorption term selection, at 130 x 52 mm.

    Left. Runs 13--24 of replicate 0 under weak inhibition for the correlated
    and the sequential D-optimal designs, and the range over the three selection
    methods of the median error in catalyst mass. Right. Share of simulations with
    a false adsorption term when no species adsorbs, for the D-optimal design.
    """
    delta,sigma,keys=.25,.10,("coupled","greedy_D")
    part=d[(d.delta_C==delta)&(d.sigma==sigma)&d.method.isin(PREFIX)]
    assert (part.n==ds.REPS).all() and len(part)==12
    errors=[part[part.design==k].median_pct80.to_numpy() for k in keys]
    none=c[(c.case=="no_adsorption")&(c.design=="greedy_D")].set_index("method").loc[list(PREFIX)]
    assert (none.n==ds.REPS).all() and len(none)==len(PREFIX)
    assert all(len(row)==len(PREFIX) for row in errors)
    false=100*none.any_false.to_numpy()

    seed=ds.cell_seed(ds.SEEDLABEL,delta,sigma,0)
    arms=ds.allocate(np.random.default_rng(seed))
    np.testing.assert_array_equal(arms["coupled"][:ds.N],arms["greedy_D"][:ds.N])
    blocks=[100*arms[k][ds.N:,[0,2]] for k in keys]  # bar to kPa
    outlet=100*ds.targets()[1,[0,2]]
    np.testing.assert_allclose(outlet,[20,80])
    corners,count=np.unique(blocks[1].round(6),axis=0,return_counts=True)
    assert len(corners)==4 and np.isin(corners,[10,100]).all() and count.sum()==ds.N

    # Coordinates are in points from the upper left corner. The page is 13 cm wide.
    width,height=130/25.4*72,52/25.4*72
    fig=plt.figure(figsize=(width/72,height/72))
    ink,muted,rule="#142B40","#3F5063","#B9C6CD"
    def loc(x,y):
        return x/width,1-y/height
    def text(x,y,label,size,color=ink,bold=True,ha="center",va="baseline",**kw):
        fig.text(*loc(x,y),label,size=size,color=color,ha=ha,va=va,weight="bold" if bold else "normal",**kw)

    # Left: simulated pressures of reactant A and product C. Preserve the
    # exact coordinates of each simulated pressure pair, including repeats.
    from matplotlib.patches import FancyArrowPatch
    rust, accent = "#B44812", "#006399"
    def line(x, y, x1, y1, lw=.65):
        fig.add_artist(Line2D(*zip(loc(x,y),loc(x1,y1)),lw=lw,color=rule,
                              solid_capstyle="butt",transform=fig.transFigure))
    line(211, 6, 211, height-6)
    text(106,13.5,"Weak product inhibition  •  12 new runs",10.1)
    text(290,13.5,"No adsorption",10.65)
    text(290,28.5,r"$D$-optimal design",9.1,muted)
    side=68
    bottom=101
    centers=(60,159)
    for i,cx in enumerate(centers):
        text(cx,28.5,(r"Correlated $p_\mathrm{A}$ and $p_\mathrm{C}$",r"$D$-optimal design")[i],9.05,(muted,accent)[i])
        ax=fig.add_axes([*loc(cx-side/2,bottom),side/width,side/height])
        ax.set(xlim=(-6,116),ylim=(-6,116),xticks=[10,100],yticks=[10,100])
        ax.tick_params(length=2.3,labelsize=7.9,pad=1.6)
        if i==0:
            ax.plot(*blocks[i].T,marker="o",ms=4.55,ls="none",mfc=muted,mec="white",mew=.43,zorder=3)
        else:
            ax.plot(*corners.T,marker="o",ms=11.2,ls="none",mfc=accent,mec=accent,mew=.38,zorder=3)
            for (px,py),num in zip(corners,count):
                ax.text(px,py,str(num),fontsize=8.1,ha="center",va="center",color="white",weight="bold",zorder=4)
            ax.text(55,53,"Runs at each\npressure pair",ha="center",va="center",fontsize=7.9,color=muted,linespacing=1.05)
        ax.plot(*outlet,marker="*",ms=10.5,ls="none",mfc=rust,mec="white",mew=.5,zorder=5)
        if not i:
            ax.text(30.7,82.5,"Outlet",size=7.35,color=rust,ha="left",va="center")
        text(cx,111,r"$p_\mathrm{A}$ (kPa)",8.15,ink,False)
        text(cx,128.7,f"{errors[i].min():.1f}–{errors[i].max():.1f}%",13.45,(muted,accent)[i])
    fig.add_artist(FancyArrowPatch(loc(101,123.7),loc(119,123.7),arrowstyle="-|>",
                                  shrinkA=0,shrinkB=0,mutation_scale=9,lw=1.06,
                                  color=ink,transform=fig.transFigure))
    text(8.6,bottom-side/2,r"$p_\mathrm{C}$ (kPa)",8.2,ink,False,va="center",rotation=90)
    text(106,141.7,"Median absolute error in catalyst mass at 80% conversion",7.73,ink,False)

    # Right: all selections are false in a separate no-adsorption simulation.
    x0,w=266,96
    ax=fig.add_axes([*loc(x0,bottom),w/width,side/height])
    ax.set_xlim(0,52)
    ax.set_ylim(2.58,-.58)
    ax.set_yticks(range(3),["Permutation\n(HC3 + BY)","BIC","AIC"])
    ax.tick_params(axis="y",length=0,pad=3.5,labelsize=8.35)
    ax.set_xticks([0,20,40])
    ax.tick_params(axis="x",length=2.2,labelsize=7.9,pad=1.8)
    for j,(m,v) in enumerate(zip(PREFIX,false)):
        ax.barh(j,v,height=.56,color=accent if m=="FL_BY" else GRAY,lw=0,zorder=2)
        ax.text(v+1.6,j,f"{v:.1f}%",ha="left",va="center",size=10.1,weight="bold",color=ink)
    text(290,126,"At least one false selection (%)",8.55)
    text(290,139.9,"10,000 simulations per case",8.35,muted,False)
    save(fig,"Graphical_abstract","Experimental design and adsorption term selection for Hougen–Watson kinetics")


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
    primary=[row([n,fdr4(r.main_peak),fdr4(r.product_peak),fdr4(r.null_max),
                  r.over_10pct]) for n,r in zip(names,cal.itertuples())]
    tails=pd.read_csv(R/"sensitivity/direction_settings.csv")
    assert len(tails)==320 and not tails.duplicated(["scenario","design","n","sigma"]).any()
    worst=tails.groupby("scenario")[["two_FDP","upper_FDP"]].max()
    ordered=worst.loc[["main","product_inhibition","global_null"]]
    np.testing.assert_allclose(ordered.two_FDP,[cal.loc[2,k] for k in ("main_peak","product_peak","null_max")])
    primary.insert(3,row(["Upper-tail BY",*map(fdr4,ordered.upper_FDP),
                          int((tails.upper_FDP>.10+1e-12).sum())]))
    rows("Calibration",primary)
    parts=[]
    designs=with_fixed(d)
    for k,(a,al) in enumerate(zip(FIVE_ARMS,FIVE_LABELS)):
        if k: parts.append(r"\addlinespace[3pt]")
        weak=designs[(designs.delta_C==.25)&(designs.sigma==.1)&(designs.design==a)].set_index("method")
        for j,m in enumerate(FITS):
            ss=weak.loc[m]
            selection=(["---"]*3 if m=="full" else
                       [fdr4(ss.FDP),f"{ss.selected_C:.3f}",f"{ss.exact:.3f}"])
            parts.append(row([al if j==0 else "",("Test","BIC","AIC","All")[j],*selection,
                              f"{ss.abs_log50:.3f}",f"{ss.abs_log80:.3f}",
                              f"{ss.median_pct50:.1f}",f"{ss.median_pct80:.1f}"]))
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
            ml=["Conditional BY",r"HC3 $t$ + BY","Marginal BY","BIC","AIC","All terms","Known terms"][j]
            vals=[]
            for s in (.05,.1):
                q=weak.loc[(s,m)]
                vals+=["---" if m in ("full","known") else f"{q.selected_C:.3f}",
                       f"{q.abs_log80:.3f}",f"{q.median_pct80:.1f}"]
            parts.append(row([ARMLABEL[k] if j==0 else "",ml]+vals))
    rows("Further",parts)
    # Table S9 holds every case at a standard deviation of 0.10 except weak inhibition in Table S8.
    weak=r"$\delta_{\rm C}=0.25$"
    blocks=[(r"Dual-site, $\rho=0.95$, $\delta_{\rm C}=0$",0.),
            (r"Dual-site, $\rho=0.95$, $\delta_{\rm C}=1$",1.),
            (r"Dual-site, $\rho=0.80$, "+weak,"correlation_0.80"),
            (r"Dual-site, $\rho=0.50$, "+weak,"correlation_0.50"),
            (r"Dual-site, $\rho=0.95$, no adsorption","no_adsorption"),
            (r"Single-site, $\rho=0.95$, $\delta_{\rm C}=0$","single_site_0"),
            (r"Single-site, $\rho=0.95$, "+weak,"single_site_0.25"),
            (r"Single-site, $\rho=0.95$, $\delta_{\rm C}=1$","single_site_1")]
    first=d[d.sigma==.1].set_index(["delta_C","design","method"])
    further=c.set_index(["case","design","method"])
    assert (further.n==ds.REPS).all()
    parts=[]
    for k,(name,key) in enumerate(blocks):
        if k: parts.append(r"\addlinespace[2pt]")
        parts.append(r"\multicolumn{11}{@{}l}{\emph{"+name+r"}}\\")
        grid=first if isinstance(key,float) else further
        for a,al in zip(ARMS,ARMLABEL):
            q=[grid.loc[(key,a,m)] for m in PREFIX]
            every=grid.loc[(key,a,"full")]
            parts.append(row([al]+[f"{v.selected_C:.3f}" for v in q]+[fdr4(v.FDP) for v in q]+
                             [f"{v.median_pct80:.1f}" for v in q+[every]]))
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

def generate():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(R/"design_summary.csv")
    c=pd.read_csv(R/"scenario_summary.csv")
    assert len(d)==len(c)==168 and (d.n==ds.REPS).all() and (c.n==ds.REPS).all()
    calplot()
    designplot(d)
    caseplot(c)
    planplot()
    powerplot()
    ga(d,c)
    tables(d,c)
    print("Wrote three article figures, two supplementary figures, one graphical abstract and eight editable table bodies to",OUT)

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
