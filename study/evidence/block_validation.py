"""Composition sensitivity and exploratory validation by contiguous feed blocks.

Block labels are computed on the complete chronological series before filtering.
Each held-out response is excluded from both selection and estimation.
The libraries and validation design were chosen after viewing the original data.
"""
from methanol import (B, BETA_MAIN, ISOTHERMS, NAMES, OUT, SPECS, by, families_at,
                      load_dataset, np, subset, csv, FreedmanLaneSelector)
from exp_case_methanol_measured import feed_type
from hwscreen.estimate import fit_hw
from hwscreen.families import custom

LIBRARIES = ["original_5","expanded_6","published_basis_3"]
def write(name, rows):
    with (OUT/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def blocks(data):
    series=data.sort_values("tos_d",kind="stable").copy()
    series["feed_type"]=[feed_type(c,b) for c,b in zip(series.CO_in_molpct,series.CO2_in_molpct)]
    series["block"]=series.feed_type.ne(series.feed_type.shift()).cumsum()
    result=series.sort_index()
    assert result.block.nunique()==6
    return result

def with_ratio(p,f,idx):
    # evaluate the D and m of the original family, allowing an extra predictor.
    P={**p,"ratio":p["P_H2O"]/p["P_H2"]}
    forms={**f.term_forms,"ratio":"molecular"}
    names=[list(forms)[i] for i in idx]
    return P,custom("fixed basis",f.driving_force,f.exponent,
                    {s:forms[s] for s in names}, f.numerator_species)

def run():
    table,_=load_dataset("methanol_seidel2018_cstr")
    table=blocks(table)
    scores, summary, restricted=[],[],[]
    for name in LIBRARIES:
        idx=SPECS[name]
        testing=[]
        for t in ISOTHERMS:
            g,p,y=subset(table,t,BETA_MAIN)
            p,fam=with_ratio(p,families_at(t)[0],idx)
            target=fam.transform(p,y)
            terms=fam.terms(p)
            candidates=fam.species
            def screen(train):
                assert train.sum()>=len(candidates)+3
                X=terms[train]
                assert np.linalg.matrix_rank(np.c_[np.ones(len(X)),X])==len(candidates)+1
                return FreedmanLaneSelector(random_state=0,n_permutations=B).select(X,target[train])
            feed_mask=(g.CO2_in_molpct>=0.5).to_numpy()
            result=screen(feed_mask)
            feed_coef=np.linalg.lstsq(np.c_[np.ones(feed_mask.sum()),terms[feed_mask]],
                                     target[feed_mask],rcond=None)[0]
            for j,k in enumerate(idx):
                testing.append(dict(library=name,temperature_C=int(t),n=int(feed_mask.sum()),
                                    term=NAMES[k],p=result.p_values[j],by_T=result.q_values[j],
                                    slope=feed_coef[j+1]))
            # One out-of-fold prediction per retained row in each model variant.
            errors={"selected":[],"full":[]}
            for group in sorted(g.block.unique()):
                test=(g.block==group).to_numpy()
                train=~test
                sel=screen(train)
                pk={s:x[train] for s,x in p.items()}
                pt={s:x[test] for s,x in p.items()}
                supports={"selected":tuple(candidates[i] for i in sel.selected),"full":candidates}
                for method, support in supports.items():
                    fit=fit_hw(pk,y[train],fam,support)
                    assert fit.converged
                    logerr=np.log(y[test])-np.log(fit.predict(fam,pt))
                    errors[method].extend(logerr)
                    scores.append(dict(library=name,temperature_C=int(t),omitted_block=int(group),
                                       feed=g.loc[test,"feed_type"].iloc[0],n_train=int(train.sum()),
                                       n_test=int(test.sum()),model=method,
                                       terms="+".join(support),rss_log=np.sum(logerr**2),
                                       rmse_log=np.sqrt(np.mean(logerr**2))))
            for method,err in errors.items():
                assert len(err)==len(y)
                summary.append(dict(library=name,temperature_C=int(t),n=len(y),blocks=g.block.nunique(),
                                    model=method,rmse_log=np.sqrt(np.mean(np.square(err))),
                                    median_abs_log=np.median(np.abs(err))))
                print(name,t,method,round(summary[-1]["rmse_log"],3),flush=True)
        for row, adj in zip(testing,by(np.asarray([x["p"] for x in testing]))):
            row["by_across_T"]=adj
        restricted.extend(testing)
    OUT.mkdir(parents=True,exist_ok=True)
    write("methanol_CO2_fed",restricted)
    write("methanol_blocks",scores)
    write("methanol_block_summary",summary)

if __name__=="__main__":
    run()
