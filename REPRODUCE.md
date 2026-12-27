# Reproducing the results

This repository contains the underlying methods, calibration results, analysis scripts and figure generators. All new examples of reactor sizing use simulated rates. The manuscript, its editable source files, figures and supplementary PDF are supplied separately.

## Computational supplement

Open [Analysis.html](Analysis.html) offline to read the results and expand the code for each calculation. The executed [Analysis.ipynb](Analysis.ipynb) follows a single sequence from the experimental measurements and pressure designs to term selection, reactor sizing and the kinetic examples.

To execute the notebook, clone the repository and run these commands in Bash from its root. The reference environment uses CPython 3.12.3 on Linux.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock jupyterlab==4.7.0 ipykernel==7.4.0
.venv/bin/python -m jupyterlab Analysis.ipynb
```

Choose **Restart Kernel and Run All**. No cell changes are needed. After installation the analysis runs offline. Keep `analysis_support.py` beside the notebook. It reads the study files, prepares the exploratory summaries and plots, and directs the Python scripts to a temporary working copy. The `%%bash` cells use the kernel’s Python environment. Repeated runs replace the generated CSVs, figures and LaTeX table bodies in `analysis_output/`.

The notebook generates one paired experiment, refits the pentane regressions and power curves, and calculates comparisons from recorded selections, permutation counts, fitted mass ratios and held-out errors. The sections below describe how to repeat the larger simulations.

The repository includes the pentane measurements. For methanol and the textbook exercise, it includes aggregate statistics in `study/evidence/results/experimental_summary.json` and the numerical study results. To recompute the descriptive statistics and conditional tests for either external source, restore that table as described in Section 2 before running the notebook. The original cross-validation scores and larger simulated power studies are read from the archived results.

### Numerical outputs

The notebook displays the comparisons discussed in the paper and writes unrounded values to `analysis_output/`. The file names follow the manuscript numbering. The supplementary CSVs retain individual settings where the paper groups or rounds them.

| Files | Contents |
| --- | --- |
| `table_1.csv` and `table_2.csv` | Maximum empirical FDR and the 28 combinations of design and method for weak inhibition |
| `table_S1.csv` to `table_S5.csv` | Unadjusted test frequencies, multiplicity corrections, pressure errors, simulated kinetic examples and alternative reference distributions |
| `table_S6.csv` and `table_S7.csv` | Choice of rate equation and interval coverage after term selection |
| `table_S8.csv` to `table_S10.csv` | Criteria for the additional runs, design comparisons at two levels of rate error and results for the additional kinetic cases |
| `table_S11.csv` to `table_S16.csv` | Adjusted methanol tests, prediction errors by feed block, direction of the test, sensitivity of the test and the designs to additive rate error, and runs at the outlet composition |
| `EDA_*.pdf` and `Figure_*.pdf` | Exploratory plots and article figures, with PNG copies for display |

The original simulations report proportions as fractions. Columns headed with a percent sign use percentages. `FDP` denotes the false discovery proportion for one experiment and its mean in an aggregate table. `FL_BY` is the two-sided conditional permutation test with HC3 and BY. `full` and `known` refer to the fixed sets of all terms and the true terms. Empty selection entries in the summary tables indicate that a fixed set was fitted.

## 1. Redraw the figures and tables

Use Python 3.12.3 and the pinned versions in `requirements.lock`. The reference environment is Linux x86-64. Run commands from the root of a fresh clone. Source code in the root is added to the Python import path by the scripts.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python study/evidence/run_study.py --render
```

An alternative setup using uv is in `ENVIRONMENT.md`. After setup the command runs offline.

Article Figures 1–5, supplementary Figures S1 and S2 and eleven table bodies are written to `study/paper/`. The `HW_FIGURES` environment variable can redirect these outputs. The plots are generated directly from the archived analytical outputs. The same four unmodified Liberation Sans faces ship with the plotting script in `study/evidence/fonts/`, together with the SIL Open Font License. Use the separate PDF for each plot. The type is embedded and no bitmap conversion is needed. Figure 6 is a flowchart drawn in draw.io.

### Work through one experiment

From the repository root after environment setup, run the following.

```bash
.venv/bin/python study/evidence/worked_example.py
```

This short example uses the first paired simulation (replicate 0). It reproduces the additional pressure ranges in kPa, the adjusted two-sided *p*-value for C, the terms retained by each method and the ratio of fitted to true mass at both conversions. The full equation retains all four terms. Use `--replicate 37` to inspect a different campaign. Individual runs of this example illustrate the calculation. Table 2 reports the results over 10,000 campaigns.

### Second fit of the catalyst mass

`mass_checks.py` produces the comparison in Supplementary Section S6.6. It repeats the 16 subset fits for each of 510,000 data sets with a second parameterization and compares the AIC and BIC choices and the two mass ratios. The targeted designs and the runs at the outlet composition are outside these counts. The saved record is `study/evidence/checks/fit_audit.json`. Use `--pairs 50` for a small sample or `--output new.json` to save a new copy.

```bash
.venv/bin/python study/evidence/mass_checks.py
```

## 2. Restore inputs for analyses of the measured or textbook data

The repository omits both the raw and processed tables for two external inputs. Use the original source files available to you. The local restoration script checks recorded SHA-256 values, stages the conversion in a temporary directory and does not overwrite conflicting input files. No downloading is performed. Each input can be restored separately.

- **Methanol.** Obtain `Data_Methanol_Kinetics.csv` from [Slotboom (2020), Mendeley Data, version 1](https://doi.org/10.17632/fxwg9nbz2z.1). Use the unmodified CSV from that version, without opening and saving it in a spreadsheet program. Reactor 1 comprises the 140 runs of [Seidel et al.](https://doi.org/10.1016/j.ces.2017.09.043). Preparation filters the reactor code, derives outlet pressures, production rates and approach to equilibrium, and preserves the feed order. The repository record lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and notes third-party content. Source details are in `data/provenance/methanol_seidel2018_cstr.json`.
- **Dehydrogenation exercise.** From a copy of H. S. Fogler, *Elements of Chemical Reaction Engineering*, 5th edition (2016), p. 489, Table P10-16B, prepare a comma-separated file in printed run order. Use twelve rows and three numeric columns in order, hydrogen pressure in atm, methylcyclohexane pressure in atm and toluene formation rate in mol per second per kg of catalyst. A one-line header is optional. Use decimal points. Do not substitute data from the Sinfelt article. The comparison is a textbook exercise.
- **Pentane.** The repository retains the NRAIA 0.9-8 data and source package, supporting independent copies, attribution, notices and the derived analysis table. See `data/provenance/carr1960_isomerization.json` and the package DESCRIPTION files.

```bash
.venv/bin/python study/evidence/restore_inputs.py --methanol /path/to/Data_Methanol_Kinetics.csv
.venv/bin/python study/evidence/restore_inputs.py --fogler /path/to/transcription.csv
```

## 3. Rerun the studies

Use a disposable clone for the following commands because they regenerate results. Runtimes depend on hardware and load. The design study and the six further cases took about 24 processor hours in total on a busy workstation, or about 8 hours with three workers.

```bash
# Recompute the four original design branches, fixed-pressure and targeted designs and other cases.
.venv/bin/python study/evidence/run_study.py --new design --workers 3 --render
# Recompute tail choice, the null repeats and additive rate errors from the archived seeds.
.venv/bin/python study/evidence/run_study.py --new sensitivity --workers 3 --render
# Recompute new measured analyses, pairs of repeats and power calculations. Requires methanol.
.venv/bin/python study/evidence/run_study.py --new measured --workers 3 --render
```

The calibration, power and case studies in `experiments/` run one script at a time, for example `.venv/bin/python experiments/exp_calibration.py --workers 3`. The methanol and textbook cases need the restored inputs.

The sensitivity command can run without external observations or any new fitting of the primary design comparisons. `study/evidence/SENSITIVITY.md` describes the additional checks, including when each comparison was chosen.

The fixed-pressure sensitivity analysis is included with the design runs. It uses the same variable-pressure first block and fixes only the last 12 runs at 170 kPa. Its script also checks the algebraic ambiguity when total pressure is fixed throughout.

## 4. Locate a result

Original results are under `results/`. The other CSV and JSON files below are in `study/evidence/results/`. Scripts are in the parent directory. Supplementary Sections S5 and S6 describe the paired design, the further cases and the comparison of reference distributions. `design.py` is kept as it was run because its hash is stored with the results. The design notes it mentions are not included. The new work was developed after inspecting the original study and was not preregistered. The random-corner, fixed-pressure and targeted designs and the runs at the outlet composition are exploratory extensions of the four-design comparison.

| Location | Data and regeneration |
| --- | --- |
| Article §3 and Figure 1 | `results/calibration.json`, `results/calibration_records.jsonl.gz` and `check_calibration.py`. The 320 settings include 160 main, 80 global-null and 80 product-inhibition settings. |
| Article Table 1 and supplement §S5 | `calibration_audit.csv` holds maxima by scenario and counts above 0.10. `exceedance.py` counts the settings whose pointwise 95% interval lies above 0.10 in `calibration_exceedance.csv`. `robust_t.py` supplies the row for Student's t distribution in `robust_t_audit.csv`, the values for each setting in `robust_t_settings.csv` and all selections in `robust_t_records.csv.gz`. `null_repeat.py` supplies the 5,000 independent null runs in `null_repeat.csv.gz`. |
| Article §3.3 and Figure S1 | The 360 independently randomized settings in `results/design_atlas.json` are a separate simulation study. `term_checks.py` reproduces the 80% crossing in `results/atlas_collapse.json` and refits the curve after excluding 12 and 16 runs. See `run_count_fits.csv` for the two fits. The restricted analysis is exploratory. |
| Article §4.1 and Figure 2 | `figures_tables.py` regenerates the pressures of replicate 0 of the case in `worked_example.py`. |
| Article §§4.2–4.3 and Figure 3 | `figures_tables.py` integrates the rate equations for panel (a) and takes the signed errors from `design_records.csv.gz` and `targeted_records.csv.gz`. |
| Article §§4.3–4.4, Figure 4, Table 2 and Table S9 | `design.py` saves all decisions in `design_records.csv.gz`. `summarize_design.py` creates `design_summary.csv`, `paired_differences.csv` and `design_geometry.csv`. `corner_check.py` adds the random corner control. `pressure_check.py` adds the 170 kPa design. `sizing_direction.py` writes the fraction of simulations with too small a catalyst mass and the 90th percentile of the absolute error to `sizing_direction.csv` and separates them by the selected terms in `sizing_direction_terms.csv`. `median_uncertainty.py` supplies 63 selection intervals and 84 median error intervals in `design_figure_intervals.csv` and the numerical contrasts in `median_uncertainty.csv`. |
| Article §§4.1, 4.3 and 4.5, Tables S8 and S10 and supplement §S6.2 | `targeted.py` saves the four targeted designs in `targeted_records.csv.gz`, their summaries in `targeted_summary.csv`, paired differences from the sequential D-optimal design in `targeted_differences.csv`, the mean number of runs at each pressure combination in `targeted_runs.csv` and the settings in `targeted_config.json`. |
| Article §§4.3 and 4.5 and Table S16 | `operating_point.py` repeats weak inhibition with 12 runs at the outlet composition and with a correlation of −0.95. It writes `operating_point_records.csv.gz` and `operating_point.csv`. |
| Article §4.6 and Table S15 | `targeted_noise.py` writes `sensitivity/targeted_noise_records.csv.gz` and `targeted_noise.csv`. |
| Article §§4.5 and 6.1, Figure 5, Table S10 and supplement §S6.5 | `scenarios.py` saves all decisions for the six further cases in `scenario_records.csv.gz`, their summaries in `scenario_summary.csv` and the settings in `scenario_config.json`. Table S10 also takes the dual-site results without and with strong inhibition from `design_summary.csv` and the targeted designs from `targeted_summary.csv`. The column `terms` gives the selected set for each simulation. |
| Article §§2.3 and 4.3 and supplement §S6 | `pressure_check.py` checks the equivalence of two rate laws at constant pressure. The matched follow-up results are in `pressure_records.csv.gz`, `pressure_summary.csv` and `pressure_vs_coupled.csv`. Contrasts use the fixed-pressure follow-up minus continued coupling. |
| Article §5.1 and supplement §S4.1 | `pentane_intercepts.py` writes the intercepts and their HC3 intervals to `pentane_intercepts.csv`. |
| Article §5.1 and supplement §S4.1 | `term_checks.py` repeats the three conditional screens on 24 pentane runs and computes full and selected unconstrained linearized regressions. `pentane_terms.csv` retains the original units for each transformation. Interpret coefficient signs within each model. |
| Article §5 and Table S11 | `results/case_carr.json`, `results/case_methanol_measured.json` and `methanol_sensitivity.csv`. `methanol.py` uses the same raw tests for local and cross-temperature BY adjustments. |
| Supplement §S7.3 and Figure S2 | `planning.py` writes `planning.csv`. Each point is a separate simulated campaign size. Points at each effect multiplier share draws at the same temperature and size. |
| Sections S2–S5 and Tables S1–S7 | Original scripts in `experiments/` and original JSON files for null p-values, sensitivity, transformation noise, optimization starts, families, robustness, textbook and other rate-law benchmarks. |
| Section S7 and Table S12 | `block_validation.py` writes per-block, pooled prediction and CO₂-fed results. `trace_water.py` checks the trace-value group. The basis changes, time, feed, trace-value and holdout analyses are exploratory. |
| Article §3.2, Table 1 and supplement §S8.1 | `direction.py` writes `sensitivity/direction_records.csv.gz` and `direction_settings.csv`. `tail_repeat.py` checks the maxima in three independent batches of 5,000 null experiments. The summaries and counts are in `sensitivity/tail_repeat.csv` and `tail_repeat_records.csv.gz`. The 24-run repeat batch is shared with `null_repeat.py`. |
| Article §5.2 and supplement §S7.2 | `repeat_pairs.py` writes `sensitivity/repeat_pairs.csv` with the earlier and later run numbers, elapsed time, percentage change and the two inclusion indicators. The recorded time determines order. |
| Article §4.5, supplement §S8 and Tables S13 and S14 | `rate_error.py` produces `sensitivity/rate_error_records.csv.gz`, `tail_design.csv` and `rate_error_summary.csv`. The two tables compare methods within the same replicates. |

### Interpreting the paired records

Each replicate of the main design study includes four follow-up designs and seven rules. A separate file contains the 170 kPa follow-up at the higher noise level. Join on product strength (`delta_C`), log-rate standard deviation (`sigma`) and `rep` before comparing branches. The labels `repeat`, `coupled`, `independent` and `greedy_D` denote exact replication, continued coupling, independent variation of C alone and the sequential determinant rule. `FL_BY` is the conditional HC3 permutation test with BY. `known` uses the true support and `full` fits all four terms. Both estimate constants.

Figure 4 uses the percentage of campaigns selecting C with pointwise Wilson intervals and median absolute percentage error at 80% conversion with pointwise percentile bootstrap intervals. Within each product strength, the bootstrap samples complete campaigns 20,000 times and uses the same replicate indices for all 28 combinations of design and fit. For each draw, the code counts multiplicities of replicate indices and locates the two middle order statistics using the columns sorted once in advance. The full fit has no selection interval. The last two rows of `median_uncertainty.csv` compare the effect of changing the design with that of changing the rule inside each paired resample, first with the design changed before the rule and then in the opposite order.

Read empty term strings as the empty set. `FDP` is the per-campaign false discovery proportion, whose group mean estimates FDR. `power` counts the fraction of true terms found. `selected_C` indicates whether C was selected, whether or not other terms were selected. `ratio50` and `ratio80` are predicted mass divided by true mass at the indicated percentage conversion. A mean absolute log ratio is a different summary from a median absolute percentage error. Paired contrasts are the first design and rule minus the second. Uncertainty intervals describe simulation precision only.

In `scenario_records.csv.gz` the column `case` replaces `delta_C` and `sigma`. Power is undefined and left empty when no species adsorbs.

In the sensitivity files `two` and `upper` denote separate BY selections. `two_A` through `upper_D` are integer permutation numerators, including the observed statistic. Divide by 2,001. `aliased` lists terms set to one on the probability scale. `negative` records negative signed statistics before any constraints. Read empty strings as the empty set. If any rate is nonpositive, `-` and `-1` mark unavailable decisions and numerators. The experiment is counted in the failure rate. The selection comparisons use only matched valid experiments for each `floor` (the additive standard deviation divided by the true rate at 50% conversion). The two mass ratios are reported only for multiplicative errors. They are fitted mass divided by true mass at 80% conversion. Differences for the tail study are upper minus two-sided. Differences for the mixed errors are mixed minus baseline.

## 5. Provenance

The original `hwscreen` code is identified as MIT in the project metadata. Data and dependencies retain their own terms. The dependency [beamfeat 0.9.0](https://doi.org/10.5281/zenodo.25182578) is pinned by version. See `data/DATASETS.md`, `data/provenance/` and the package files for source and transformation details. Regeneration can change compressed headers, timings, timestamps or platform metadata even when the scientific values agree.
