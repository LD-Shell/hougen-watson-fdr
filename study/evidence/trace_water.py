"""Check dependence of the measured screen on rows with trace water values.

The threshold separates an isolated cluster at ~0.0001 mol% from the next
value of 0.01 mol%. It is not a detection limit. The first perturbation
changes only p_water (no re-normalization), recalculates the driving force
and verifies unchanged equilibrium eligibility. Deleting the cluster also
changes the feed mix. Both comparisons are exploratory.
"""
from methanol import (load_dataset, B, OUT, BETA_MAIN, ISOTHERMS, SPECS, NAMES,
                      subset, np, by, families_at, FreedmanLaneSelector)
from block_validation import LIBRARIES, write
def run():
    data,_=load_dataset("methanol_seidel2018_cstr")
    trace=data.H2O_out_molpct < .001
    assert trace.sum()==33 and np.allclose(data.H2O_out_molpct[trace],.0001)
    assert (data.H2O_out_molpct[~trace]>=.0099).all()
    assert (data.CO2_in_molpct[trace]<.5).all()
    assert (data.beta_CO2[trace]<BETA_MAIN).all()
    zero=data.copy()
    zero.loc[trace,["H2O_out_molpct","P_H2O","beta_CO2"]]=0
    assert np.array_equal(data.beta_CO2 < BETA_MAIN,zero.beta_CO2 < BETA_MAIN)
    results=[]
    for how,df in [("set_trace_water_to_zero",zero),("omit_trace_water",data[~trace])]:
        for spec in LIBRARIES:
            group=[]
            idx=SPECS[spec]
            for t in ISOTHERMS:
                g,p,r=subset(df,t,BETA_MAIN)
                f=families_at(t)[0]
                y=f.transform(p,r)
                X=np.column_stack([f.terms(p),p["P_H2O"]/p["P_H2"]])[:,idx]
                Z=np.c_[np.ones(len(y)),X]
                assert np.linalg.matrix_rank(Z)==Z.shape[1] and len(y)>=len(idx)+3
                c=np.linalg.lstsq(Z,y,rcond=None)[0]
                sel=FreedmanLaneSelector(random_state=0,n_permutations=B).select(X,y)
                adj=by(sel.p_values)
                for j,k in enumerate(idx):
                    group.append(dict(change=how,library=spec,temperature_C=int(t),n=len(y),
                        term=NAMES[k],slope=c[j+1],p=sel.p_values[j],by_T=adj[j]))
            joint=by(np.array([r["p"] for r in group]))
            for q,record in zip(joint,group):
                record["by_across_T"]=q
            results.extend(group)
            print(how,spec,[(r["temperature_C"],r["term"],round(r["by_across_T"],5),
                                int(np.sign(r["slope"]))) for r in group if r["by_across_T"]<=.1],
                  flush=True)
    write("methanol_trace_water",results)
if __name__=="__main__":
    run()
