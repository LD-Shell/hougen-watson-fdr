"""Data preparation, figures and table formatting for Analysis.ipynb.

All paths are relative to the study files. The original evidence is read only.
The external inputs can be restored as described in REPRODUCE.md.
"""

import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AUTHOR = "Olanrewaju M. Daramola"
HERE = Path(__file__).resolve().parent
TEMP = tempfile.TemporaryDirectory(prefix="hougen-watson-")
OUT = HERE / "analysis_output"


def study_files():
    """Run scripts in a temporary copy and leave the published inputs intact."""
    evidence = Path("study/evidence")
    base = next(
        (
            p
            for p in (HERE, HERE.parent)
            if (p / evidence / "design.py").is_file() and (p / "results/calibration.json").is_file()
        ),
        None,
    )
    if base is None:
        raise FileNotFoundError("Keep analysis_support.py in the repository root.")
    scripts = Path(TEMP.name) / "analysis"
    shutil.copytree(
        base / evidence,
        scripts,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".*", "__pycache__", "*.pyc"),
    )
    OUT.mkdir(exist_ok=True)
    os.environ.update(
        HW_BASE=str(base),
        HW_SCRIPTS=str(scripts),
        HW_FIGURES=str(OUT),
        HW_PREVIEWS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    # Use the kernel interpreter for Python scripts invoked with %%bash.
    bindir = str(Path(sys.executable).parent)
    if os.environ.get("PATH", "").split(os.pathsep)[0] != bindir:
        os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
    for folder in (base, base / "experiments", scripts):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    return base, scripts / "results", OUT


def experimental_data(root):
    """Read each available source table after verifying the registered checksums."""
    from hwscreen.io import load_dataset, provenance, sha256

    sources = {
        "Pentane": "carr1960_isomerization",
        "Methanol": "methanol_seidel2018_cstr",
        "Textbook": "fogler_p10_16b",
    }
    data = {}
    for title, key in sources.items():
        source = provenance(key)["processed_file"]
        path = root / source["path"]
        if path.is_file():
            if sha256(path) != source["sha256"]:
                raise ValueError(f"The {title} table differs from its provenance record.")
            data[title] = load_dataset(key)[0]
    return data


def csv_records(path, columns, select):
    """Keep the specified rows and columns from a large simulation file."""
    chunks = pd.read_csv(path, usecols=columns, keep_default_na=False, chunksize=100_000)
    return pd.concat([part.loc[select(part)] for part in chunks], ignore_index=True)


def show(frame, digits=3, export=None):
    """Round for the screen only. Preserve full precision in exported CSVs."""
    from IPython.display import display

    if export:
        frame.to_csv(OUT / (export + ".csv"))
    places = Decimal(1).scaleb(-digits)

    def fmt(v):
        return str(Decimal(str(round(v, 12))).quantize(places, rounding=ROUND_HALF_UP))

    options = dict(float_format=fmt, na_rep="—")
    # Put each row label in the column header rather than on its own line.
    header = {
        "n_min": "Minimum n",
        "method": "Method",
        "design": "Design",
        "run": "Run",
        "case": "Design",
        "scenario": "Adsorbing species",
        "n": "Runs",
    }
    markup = frame.rename_axis(columns=None).to_html(index_names=False, border=0, **options)
    for field in frame.index.names:
        label = header.get(field, field or "")
        markup = markup.replace("<th></th>", f'<th scope="col">{escape(label)}</th>', 1)
    head, body = markup.split("<tbody>", 1)
    markup = (
        head.replace("<th>", '<th scope="col">')
        + "<tbody>"
        + body.replace("<th>", '<th scope="row">')
    )
    display({"text/html": markup, "text/plain": frame.to_string(**options)}, raw=True)


CAPTIONS = {
    "EDA_pentane": ("Pentane", "The 24 observed rates against each partial pressure."),
    "EDA_correlations": (
        "Methanol",
        "Within-temperature pressure correlations. Blue indicates positive correlation and red negative correlation.",
    ),
    "EDA_methanol": (
        "Methanol",
        "Run counts and the median and interquartile range of the retained production rates.",
    ),
    "EDA_run_order": (
        "Methanol",
        "Six feed blocks and the change in rate for each of the 14 repeat pairs.",
    ),
    "EDA_designs": (
        "Simulated experiment",
        "Seven choices for the next 12 runs. The star marks the outlet at 80% conversion.",
    ),
    "Figure_1": ("Figure 1", "False discoveries and power as the number of runs increases."),
    "Figure_S1": ("Figure S1", "Fitted power curves for two ranges of sample size."),
    "Figure_2": (
        "Figure 2",
        "Detection of the product term and catalyst mass error at three adsorption strengths.",
    ),
    "Figure_3": (
        "Figure 3",
        "Effect of the site exponent, pressure correlation and absence of product adsorption.",
    ),
    "Figure_S2": (
        "Figure S2",
        "Power to detect the water term under different assumptions about adsorption strength.",
    ),
}


def image(name, width=810):
    from IPython.display import HTML, Image, display

    label, text = CAPTIONS[name]
    display(Image(filename=str(OUT / (name + ".png")), width=width, alt=text))
    display(HTML(f'<small class="plot-note"><b>{label}.</b> {text}</small>'))


def save_plot(fig, name):
    """Save the notebook's exploratory plots in the same two formats as the paper figures."""
    margins = dict(bbox_inches="tight", pad_inches=0.10)
    metadata = {"Author": AUTHOR, "Title": CAPTIONS[name][1]}
    fig.savefig(OUT / (name + ".pdf"),
                metadata={**metadata, "CreationDate": None, "ModDate": None}, **margins)
    fig.savefig(OUT / (name + ".png"), dpi=180, facecolor="white", metadata=metadata, **margins)
    plt.close(fig)
    image(name)


def quality(df, controls, response):
    sizes = df.groupby(controls, dropna=False).size()
    assert df.run.is_unique
    return {
        "Runs": len(df),
        "Settings": len(sizes),
        "Repeat pairs": int((sizes * (sizes - 1) // 2).sum()),
        "Missing": int(df.isna().sum().sum()),
        "Infinite": int(np.isinf(df).sum().sum()),
        "Exact copies": int(df.drop(columns="run").duplicated().sum()),
        "Rate ≤ 0": int((df[response] <= 0).sum()),
    }


def describe(df):
    q = df.describe().T.drop(columns="count")
    q.columns = ["Mean", "SD", "Min", "Q1", "Median", "Q3", "Max"]
    q.insert(0, "Distinct", df.nunique())
    return q


def ranges(name, df):
    if name == "Methanol":
        x = df[["P_bar", "P_H2", "P_CO", "P_CO2", "P_H2O", "P_MeOH"]] * 100
        x.columns = ["Total (kPa)", "H₂ (kPa)", "CO (kPa)", "CO₂ (kPa)", "H₂O (kPa)", "MeOH (kPa)"]
        x["Time (d)"], x["b"] = df.tos_d, df.beta_CO2
        x["rW (µmol s⁻¹)"] = df.rW_MeOH_mol_min * 1e6 / 60
    else:
        x = df[["P_H2", "P_M"]] * 101.325  # atm to kPa
        x.columns = ["H₂ (kPa)", "Methylcyclohexane (kPa)"]
        x["Rate (mol s⁻¹ kg⁻¹)"] = df.rate
    return describe(x).round(8).to_dict(orient="index")


def by_temperature(df):
    from exp_case_methanol_measured import feed_type

    rows = []
    for t, g in df.groupby("T_C"):
        keep = g[g.beta_CO2 < 0.8]
        feeds = [feed_type(co, co2) for co, co2 in zip(keep.CO_in_molpct, keep.CO2_in_molpct)]
        rows.append(
            {
                "°C": int(t),
                "All": len(g),
                **{f"b < {b:.2f}": int((g.beta_CO2 < b).sum()) for b in (0.5, 0.8, 0.9)},
                "b ≥ 1": int((g.beta_CO2 >= 1).sum()),
                "CO": feeds.count("CO only"),
                "CO₂": feeds.count("CO2 only"),
                "Mixed": feeds.count("CO + CO2"),
            }
        )
    return rows


def leverage(x):
    z = np.column_stack([np.ones(len(x)), x])
    assert np.linalg.matrix_rank(z) == z.shape[1]
    return np.square(np.linalg.qr(z)[0]).sum(axis=1).max()


def coverage(df):
    rows = []
    for t, g in df[df.beta_CO2 < 0.8].groupby("T_C"):
        x = np.c_[np.sqrt(g.P_H2), g.P_H2O, g.P_CO, g.P_CO2, g.P_MeOH]
        rate = g.rW_MeOH_mol_min * 1e6 / 60
        rows.append(
            {
                "°C": int(t),
                "n": len(g),
                "Q1": rate.quantile(0.25),
                "Median": rate.median(),
                "Q3": rate.quantile(0.75),
                "r(H₂O, CO₂)": g.P_H2O.corr(g.P_CO2),
                "Max h (5)": leverage(x),
                "Max h (6)": leverage(np.c_[x, g.P_H2O / g.P_H2]),
                "Trace H₂O": int((g.H2O_out_molpct < 0.001).sum()),
            }
        )
    return pd.DataFrame(rows).round(8).to_dict("records")


def experimental_summary(data, results):
    """Compute statistics from available tables and retain summaries for external data."""
    saved = json.loads((results / "experimental_summary.json").read_text())
    variables = {
        "Pentane": (["P_H2", "P_nC5", "P_iC5"], "rate"),
        "Methanol": (
            ["T_C", "P_bar", "phiV_mL_min", "CO2_in_molpct", "CO_in_molpct", "H2_in_molpct"],
            "rW_MeOH_mol_min",
        ),
        "Textbook": (["P_H2", "P_M"], "rate"),
    }
    summary = {"checks": {}, "ranges": {}}
    for name in variables:
        summary["checks"][name] = (
            quality(data[name], *variables[name]) if name in data else saved["checks"][name]
        )
        if name != "Pentane":
            stats = ranges(name, data[name]) if name in data else saved["ranges"][name]
            summary["ranges"][name] = stats

    if "Methanol" in data:
        df = data["Methanol"]
        summary["temperature"] = by_temperature(df)
        summary["coverage"] = coverage(df)
        pressures = ["P_H2", "P_H2O", "P_CO", "P_CO2", "P_MeOH"]
        summary["correlations"] = {
            str(t): g[pressures].corr().round(8).to_numpy().tolist()
            for t, g in df[df.beta_CO2 < 0.8].groupby("T_C")
        }
    else:
        for key in ("temperature", "coverage", "correlations"):
            summary[key] = saved[key]
    (OUT / "experimental_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    return summary


def repeated_runs(data, original, results):
    """Form pairs at matched feeds and temperatures, in time order."""
    if "Methanol" in data:
        from exp_case_methanol_measured import feed_sequence
        from repeat_pairs import measured

        blocks = feed_sequence(data["Methanol"])
        pairs = measured()
    else:
        report = json.loads((original / "case_methanol_measured.json").read_text())
        blocks = report["feed_sequence"]
        pairs = pd.read_csv(results / "sensitivity/repeat_pairs.csv")
    return pd.DataFrame(blocks), pairs


def methanol_tests(data, results):
    """Obtain the 100 unadjusted tests, repeating the fits if measurements are present."""
    if "Methanol" in data:
        from methanol import calculate

        with redirect_stdout(StringIO()):
            return pd.DataFrame(calculate())
    return pd.read_csv(results / "methanol_sensitivity.csv", float_precision="round_trip")


def textbook_tests(data, original):
    """Return the two raw p-values per rate law and the saved leave-one-out errors."""
    from exp_case_fogler import FAMILIES
    from hwscreen.screen import species_screen

    archive = json.loads((original / "case_fogler.json").read_text())
    errors = {r["family"]: r["cv_rmse_log"] for r in archive["report"]["ranking"]}
    rows = []
    for family in FAMILIES:
        if "Textbook" in data:
            df = data["Textbook"]
            p = {j: df[j].to_numpy() for j in ["P_M", "P_H2"]}
            test = species_screen(p, df.rate.to_numpy(), family, gate="conditional").to_dict()
        else:
            test = archive["species_screens"][family.name + " | conditional"]
        rows.append(
            {
                "M": test["p_values"]["P_M"],
                "H₂": test["p_values"]["P_H2"],
                "Log RMSE": errors[family.name],
            }
        )
    index = pd.Index(
        ["p(M), m = 1", "p(M)p(H₂), m = 2", "p(M)p(H₂), m = 1"], name="Driving force and exponent"
    )
    return pd.DataFrame(rows, index=index)


def supplementary_studies(original, results):
    """Collect full-precision inputs for Supplementary Tables S1–S10.

    Values come from the same scenarios, seeds and methods as the supplement.
    The per-setting records retain the sample sizes and standard deviations.
    """

    def study(name):
        return json.loads((original / f"{name}.json").read_text())

    # S1 reports ranges over run counts and log-rate error levels.
    nulls = []
    for cell in study("null_pvalues")["cells"]:
        row = {k: cell[k] for k in ["design", "n", "sigma", "reps"]}
        for term, values in cell["summary"].items():
            row[term] = values["share_le_0.05"]
        nulls.append(row)
    terms = pd.DataFrame(nulls)
    rates = terms.filter(like="|").columns
    extrema = terms.groupby("design")[rates].agg(["min", "max"])
    extrema.columns = [" ".join(c) for c in extrema.columns]
    tables = {"S1": extrema.reset_index()}
    terms.to_csv(OUT / "unadjusted_tests.csv", index=False)

    # S2 and S3 use a common definition of a false discovery across corrections.
    sensitivity = pd.DataFrame(study("sensitivity")["cells"])
    for number, part in [("S2", "holm"), ("S3", "eiv")]:
        group = sensitivity[sensitivity.part == part]
        fields = ["scenario", "design", "n", "sigma_r", "sigma_p", "correction", "n_reps"]
        tables[number] = group[fields + ["FDP", "any_false", "power"]].rename(
            columns={"FDP": "FDR", "any_false": "FWER"}
        )

    # S4 compares exact recovery of the terms in two simulated kinetic examples.
    examples = pd.DataFrame(study("case_adok_more")["cells"])
    rules = ["FDR conditional (BY)", "FDR marginal (BY)", "AIC", "BIC", "Wald t-test", "Lasso-CV"]
    exact = examples.pivot(index=["case", "design", "n", "sigma"], columns="method", values="exact")
    tables["S4"] = exact[rules].reset_index()

    robust = study("robustness_checks")
    tests = pd.DataFrame(robust["stat_baselines"])
    tables["S5"] = tests[
        ["scenario", "design", "n", "sigma", "method", "n_reps", "FDP", "power"]
    ].rename(columns={"FDP": "FDR"})
    tables["S6"] = pd.DataFrame(robust["family_fdr"])
    intervals = pd.json_normalize(robust["post_selection_ci"])
    tables["S7"] = intervals[
        [
            "regime",
            "n",
            "sigma",
            "delta_B",
            "reps",
            "select_rate_B",
            "cov_known.P_B",
            "cov_post_B_when_selected",
            "rel_bias_known_B",
            "rel_bias_post_B_when_selected",
        ]
    ].rename(columns={"cov_known.P_B": "cov_known_B"})

    # S8 to S10 distinguish methods which choose terms from fixed sets of terms.
    design = pd.read_csv(results / "design_summary.csv", float_precision="round_trip")
    weak = design.loc[
        design.delta_C == 0.25,
        ["design", "method", "sigma", "n", "selected_C", "median_pct80", "p90_pct80"],
    ].copy()
    weak.loc[weak.method.isin(["full", "known"]), "selected_C"] = np.nan
    tables["S9"] = weak
    dual = design[(design.sigma == 0.10) & design.delta_C.isin([0.0, 1.0])].copy()
    dual["case"] = dual.delta_C.map({0.0: "dual_site_0", 1.0: "dual_site_1"})
    other = pd.read_csv(results / "scenario_summary.csv", float_precision="round_trip")
    targeted = pd.read_csv(results / "targeted_summary.csv", float_precision="round_trip")
    cols = ["case", "design", "method", "n", "selected_C", "FDP", "median_pct80"]

    def selection_table(frame):
        subset = frame.loc[frame.method.isin(["FL_BY", "BIC", "AIC", "full"]), cols].copy()
        subset.loc[subset.method == "full", ["selected_C", "FDP"]] = np.nan
        return subset.rename(columns={"FDP": "FDR"})

    # The sequential D-optimal design is the reference for the other criteria.
    reference = design[design.design == "greedy_D"].copy()
    reference["case"] = [
        f"dual_site_{d:g}_{s:g}" for d, s in zip(reference.delta_C, reference.sigma)
    ]
    reference = pd.concat([reference, other[other.design == "greedy_D"]], ignore_index=True)
    tables["S8"] = selection_table(pd.concat([reference, targeted], ignore_index=True))
    aimed = targeted[targeted.design.isin(["weighted_Ds", "weighted_Ds_170"])]
    aimed = aimed.replace({"case": {"dual_site_0_0.1": "dual_site_0", "dual_site_1_0.1": "dual_site_1"}})
    aimed = aimed[aimed.case.isin(["dual_site_0", "dual_site_1", *other.case.unique()])]
    tables["S10"] = selection_table(pd.concat([dual, other, aimed], ignore_index=True))
    for number, frame in tables.items():
        frame.to_csv(OUT / f"table_{number}.csv", index=False)

    # Numerical comparisons described in Supplementary Sections S3 and S4.3.
    fit = pd.json_normalize(study("transform_noise")["cells"])
    fit["rmse_ratio_KA"] = (
        fit["metrics.linearised.P_A.rel_rmse"] / fit["metrics.nls_log.P_A.rel_rmse"]
    )
    fit.to_csv(OUT / "parameter_estimation.csv", index=False)
    tables["estimation"] = fit
    tables["starts"] = study("nls_starts_check")
    simulated = pd.DataFrame(study("case_methanol")["cells"])
    methanol = simulated[simulated.method == "FDR conditional (BY)"]
    methanol.to_csv(OUT / "simulated_methanol.csv", index=False)
    tables["simulated_methanol"] = methanol
    return tables


blue, rust, green, ink = "#0068A7", "#BD450F", "#007753", "#122C40"
PLOT_STYLE = {
    "axes.linewidth": 0.95,
    "axes.edgecolor": ink,
    "font.size": 10,
    "axes.labelcolor": ink,
    "text.color": ink,
    "pdf.fonttype": 42,
    **{f"axes.spines.{edge}": True for edge in ("top", "bottom", "left", "right")},
}


def pentane_plot(p5):
    """Plot the measured rate against each reactant and product pressure."""
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), sharey=True, layout="constrained")
        for ax, col in zip(axes, p5.columns[:3]):
            ax.scatter(
                p5[col], p5["Rate (h⁻¹)"], color=blue, edgecolor="white", s=42, linewidth=0.6
            )
            ax.set(xlabel=col, ylim=(0, 12.5))
        axes[0].set_ylabel("Isomerization rate (h⁻¹)")
        save_plot(fig, "EDA_pentane")


def isotherm_plot(cut, by_t):
    """Show the effect of the cutoff on run counts and the retained rate quartiles."""
    with plt.rc_context(PLOT_STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.0), layout="constrained")
        temp = cut.index.astype(str)
        a.bar(temp, cut["b < 0.80"], color=blue, label="Retained")
        a.bar(
            temp,
            cut.All - cut["b < 0.80"],
            bottom=cut["b < 0.80"],
            color="#DAE1E6",
            edgecolor="#87969E",
            linewidth=0.6,
            label="Excluded",
        )
        a.set(xlabel="Temperature (°C)", ylabel="Experiments", ylim=(0, 47))
        a.legend(frameon=False, ncols=2, loc="upper center")
        mid = by_t.Median
        b.errorbar(
            by_t.index,
            mid,
            yerr=[mid - by_t.Q1, by_t.Q3 - mid],
            color=green,
            fmt="o",
            capsize=5,
            lw=1.7,
        )
        b.set(
            xticks=by_t.index,
            xlim=(225, 265),
            xlabel="Temperature (°C)",
            ylabel="Production rate (µmol s⁻¹)",
        )
        b.set_ylim(bottom=0)
        save_plot(fig, "EDA_methanol")


def correlation_plot(corr, by_t):
    """Use the same correlation scale for all isotherms."""
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(11, 3.7), layout="constrained")
        gas_names = ["H₂", "H₂O", "CO", "CO₂", "MeOH"]
        for ax, t in zip(axes, by_t.index):
            coefficients = np.array(corr[str(t)])
            np.testing.assert_allclose(coefficients[1, 3], by_t.at[t, "r(H₂O, CO₂)"])
            ax.pcolormesh(
                np.arange(6) - 0.5, np.arange(6) - 0.5, coefficients, vmin=-1, vmax=1, cmap="RdBu"
            )
            ax.set(ylim=(4.5, -0.5), aspect="equal")
            for (i, j), v in np.ndenumerate(coefficients):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}" if i != j else "1",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(v) > 0.56 else "#13171B",
                )
            ax.set_xticks(range(5), gas_names, rotation=45, ha="right")
            ax.set_yticks(range(5), gas_names if ax is axes[0] else [])
            ax.set_title(f"{t} °C   ·   n = {by_t.at[t, 'n']}", fontsize=11)
        save_plot(fig, "EDA_correlations")


def sequence_plot(blocks, pairs):
    """Plot the feed blocks and changes in rate at repeated feed conditions."""
    with plt.rc_context(PLOT_STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.0), layout="constrained")
        for block in blocks.itertuples():
            left, right = block.time_on_stream_d
            a.barh(
                block.feed.replace("CO2", "CO₂"), right - left, left=left, height=0.42, color=blue
            )
            a.text(
                (left + right) / 2,
                block.feed.replace("CO2", "CO₂"),
                str(block.n_runs),
                ha="center",
                va="center",
                color="white",
                weight="bold",
                fontsize=8,
            )
        a.set(xlabel="Time on stream (days)", xlim=(-0.4, 26.5), ylim=(-0.55, 2.55))
        b.axhline(0, lw=0.9, ls="--", color=ink)
        for group, marker, label, color in [
            (True, "s", "CO only, 240–260 °C", rust),
            (False, "o", "Other feeds or 230 °C", blue),
        ]:
            sel = pairs.hot_CO == group
            b.scatter(
                pairs.days_apart[sel],
                pairs.change_pct[sel],
                color=color,
                marker=marker,
                label=label,
                s=34,
            )
        b.set(xlabel="Time between repeats (days)", ylabel="Rate change (%)", ylim=(-7, 2))
        b.legend(loc="lower left", frameon=False, fontsize=8.5)
        save_plot(fig, "EDA_run_order")


def design_plot(arms, labels, outlet):
    """Mark the common first 12 runs, the next 12 and the outlet at 80% conversion."""
    with plt.rc_context(PLOT_STYLE):
        first = arms["coupled"][:12]
        fig, axes = plt.subplots(
            2, 4, figsize=(9.6, 5.1), sharex=True, sharey=True, layout="constrained"
        )
        for ax in axes.flat[len(labels):]:
            ax.set_axis_off()
        for ax, (arm, label) in zip(axes.flat, labels.items()):
            xy, counts_xy = np.unique(100 * arms[arm][12:, [0, 2]], axis=0, return_counts=True)
            ax.scatter(first[:, 0] * 100, first[:, 2] * 100, c=blue, s=19, linewidths=0)
            ax.scatter(
                *xy.T,
                marker="s",
                s=48 * counts_xy,
                facecolors="none",
                edgecolors=green,
                linewidths=1.3,
            )
            ax.scatter(*outlet[[0, 2]], marker="*", c=rust, s=115, zorder=5)
            ax.set(
                xlim=(-3, 113),
                ylim=(-3, 113),
                xticks=[10, 55, 100],
                yticks=[10, 55, 100],
                xlabel="A (kPa)",
                title=label,
            )
            ax.set_aspect("equal")
        for ax in axes[:, 0]:
            ax.set_ylabel("C (kPa)")
        axes[0, 3].tick_params(labelbottom=True)
        save_plot(fig, "EDA_designs")
