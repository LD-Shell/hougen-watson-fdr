# Tail choice and an additive component of rate error

These are exploratory checks added after the main design comparison. The questions and settings below were specified before running the comparisons. They were not preregistered. The original hypotheses, simulation settings and result files are retained.

## Change the tail only

Repeat the conditional HC3 residual permutation calculation on all 128,000 data sets from the original 320 settings. Use the same seeds, pressure functions, reduced models, 2,000 permutations, 0.10 target and Benjamini–Yekutieli adjustment. In one analysis compare absolute studentized statistics. In the other compare signed statistics in the upper tail. Both use the null coefficient of zero. The comparison assesses detection of positive coefficients for this data-generating model. It does not establish a finite-sample result for the composite null of a nonpositive slope under model misspecification.

Check the regenerated two-sided selections against every archived conditional BY selection. Save raw Monte Carlo numerators for the two alternatives and the sign of each fitted slope. Report empirical false discovery rates and power for every setting, including any exceptions to the nominal target. The two families of adjusted tests are compared separately. Their union has no claimed error guarantee.

## Weak inhibition and additional runs

Use the original 10,000 replicates and 12 initial plus 12 additional runs with log rate error standard deviation 0.10. Examine six combinations.

- Dual-site equation with weak product inhibition, with either continued correlation, sequential D-optimal runs, or additional runs at 170 kPa.
- Single-site equation with weak inhibition and sequential D-optimal runs.
- Dual-site equation with only A and B adsorbing, with sequential D-optimal runs.
- Dual-site equation with no adsorption, with sequential D-optimal runs.

For multiplicative noise alone compare the two tails, including selection of C, empirical FDR, and the median absolute percentage error of the predicted catalyst mass at 80% conversion. Use the same log-rate loss and nonnegative adsorption constants. Verify the two-sided baseline using the corresponding version 2 records.

## Add an absolute measurement error

Use the same six combinations and the same pressure settings, log errors and permutation indices. Add independent Gaussian errors of standard deviation 1% or 5% of the true rate at 50% conversion. In this reactor calculation all four partial pressures at 50% conversion are 42.5 kPa. Use a common standard normal draw at the two floor levels and across matched arms within a generating equation. The absolute standard deviation is constant across the runs in a data set. These illustrative levels are not estimates of instrument noise in the published experiments.

Report the number of nonpositive rates and the number of unusable data sets. A data set with any nonpositive rate cannot be transformed or fitted by this procedure. Do not clip, resample or selectively drop individual observations. Compare the two-sided test to the original multiplicative case on exactly the same usable replicates for each comparison. Quantify the frequency of selecting C when it adsorbs and when it does not, and report empirical FDR. Keep the conditional results separate from the failure probability. Neither the assumed conditional mean of the linearization nor its FDR result is presumed to hold under mixed noise.

## Repeat the settings with the largest estimated FDR

This additional check was specified after obtaining the upper-tail estimates on the original grid. The maximum for the upper-tail test occurred in two settings, a 96-run factorial and 48 runs at correlation 0.80. Both had no adsorption and log rate standard deviation 0.05. Repeat each setting with 5,000 independent data sets using new seed labels. Reuse the existing independent 5,000 repeats of the original maximum for the two-sided test (24 runs varying one factor at a time). Compute both tests for each repeat, verify the archived two-sided counts in the last case and report pointwise Wilson intervals. These calculations characterize three individual settings selected after examining the results. They do not provide simultaneous bounds for the entire grid.

## Targeted designs with an additive error

Repeat weak inhibition in the dual-site equation with the sequential D-optimal design and the two weighted designs of `targeted.py`, which ignore the additive error. Add two designs whose weights include the additive variance. Take both standard deviations as known and predict the rates from the first 12 runs. Use the same pressures, log errors, additive errors and permutation indices as in the previous section. Count experiments with a nonpositive rate as unusable and summarize the others.
