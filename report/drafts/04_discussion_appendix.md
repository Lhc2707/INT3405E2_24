## 6 Discussion and limitations

A controller can change an internal estimate without changing the evaluated outcome. In the MLP experiment, the corrected temperature enters a lead-time calculation. A continuous change in lead time can leave the next five-minute switching decision unchanged. This is one possible explanation for the identical rewards. Establishing the pathway would require command traces around the switching threshold. A comparable test of the graph mechanism would hold scheduling and calibration fixed while switching only the heat-flow correction on and off. [evidence: M04, A06, A07]

The scenario distribution has a direct effect on policy selection. In Table 1, omitting 8/Fairbanks 8 changes a 0.196% increase into a 0.128% reduction. Table 2 depends on one Phoenix episode, and Table 3 depends on Denver. For a portfolio with different weather frequencies, even the direction of the aggregate change is uncertain. The omission checks diagnose sensitivity. All reported full-panel estimates retain every scenario. [evidence: A03, A05, A06]

The available evidence does not isolate the gain from CMA-ES relative to an untuned GraphExact controller under the same evaluation run. The archive contains a separate GraphExact benchmark and a Cloud comparison against later variants [5]. Matching scenario names alone cannot rule out differences in simulator initialization. Reuse of validation pairs, overlap between panels, and one trajectory per condition also limit inference. The reported differences describe this simulation archive. They provide neither uncertainty estimates across seeds nor evidence of savings in occupied buildings. [evidence: C06, A01, A03, M05]

## Acknowledgments

We thank nmindui for the public heat-balance controller, the competition organizers for the Starter Kit and Google for sbsim. The project team developed the controller extensions, calibration code and local evaluations. AI assistance supported the evidence audit, manuscript drafting and formatting. [evidence: B01, B02, S01, M01, M02, M03, A01]

## Appendix A. Artifact identity and implementation

The archived implementation [5] is pinned to `fe2f8c35`. Its `kaggle_submission_v8_cloud.ipynb` matches all four code cells of the selected notebook. The separate `kaggle_submission_v8.ipynb` contains V8-Local. Table 4 compares values reconstructed from the embedded vectors. Each vector matches all 20 coordinates of its archived checkpoint. Neither the V8.5 extension nor the internally described 18-dimensional contextual V9 [10] is the selected controller. In the local experiment archive [6], the label `v8` in the GraphExact comparison denotes notebook ver 8, which calls the V7 class. [evidence: A02, A06, F01, F03]

**Table 4.** Selected calibration values decoded from the two V8 payloads [5]. Values are rounded to five decimals. Rates and multipliers are dimensionless. [evidence: F03, M03, M04]

| Parameter | V8-Cloud | V8-Local |
|:---|---:|---:|
| Disturbance update rate | 0.61066 | 0.59127 |
| Interior conductance per metre (W/(m K)) | 7.95061 | 7.99189 |
| Exterior conductance per metre (W/(m K)) | 3.95600 | 3.51725 |
| Heating margin (K) | 0.02473 | 0.01499 |
| Cooling margin (K) | 0.04043 | 0.02922 |
| JIT lead multiplier | 0.85910 | 0.88728 |
| Design pump pressure (bar) | 4.42605 | 3.71972 |

The Cloud and Local checkpoints, `best_v8_params_kaggle.npz` and `best_v8_params.npz`, both record generation 10. Their stored validation means are 0.01187085 and 0.01187567 penalty units per step, respectively. The original launch commands, exact validation horizons and generation histories are unavailable. These fields identify snapshots only. The Cloud checkpoint's stored mean also differs slightly from the separate ten-day screen's Cloud value of 0.01187049. We keep the records distinct. [evidence: F03, A04, M05]

## Appendix B. Evaluation and reproduction

**Search defaults.** The trainer [5] uses 7/Fairbanks 7, 1/Denver 7, 7/Phoenix 3 and 8/Atlanta 1 for optimization. Buildings 1, 7 and 8 recur in Table 3 with different weather identifiers. The default seed is 2026, the initial step size is 0.35 and the budget is 60 generations. Each generation evaluates six mirrored pairs on slices of 1,440, 1,584 or 1,728 steps. Starts rotate among early, middle and late parts of the available month. The zero vector supplies reference penalties. The trainer checks the search mean every five generations. [evidence: M03, M05]

For fractional changes $h_i=(J_i-J_i^0)/J_i^0$ from positive reference penalties $J_i^0$, write $h=(J-J^0)/J^0$, $\bar h$ for the mean of $h_i$, $[x]_+=\max(0,x)$ and $n_g$ for the number of guarded steps. The default objective minimized by the trainer [5] is [evidence: M05]

$$
L=\tfrac12(\bar h+h)+2.5\sum_i[h_i-0.002]_+
+0.0005\sum_k[|\zeta_k|-1.5]_+^2+10n_g.
$$

A new validation mean vector must improve the stored loss by more than $10^{-7}$ with zero guarded steps to replace the checkpoint. The loss includes penalties and therefore has a different interpretation from $J$. [evidence: M05, F03]

**Local records.** The archived evaluation scripts [6] are pinned to `e8e0aad1`. The V6 screen used seed 42 to choose windows. The gain-only policy uses a 24-hour outdoor temperature filter with a threshold of $-16$ °C and a 4 K hysteresis band. The local evaluators use an occupancy normalization constant of 125. Exact run-time software versions and full simulation seed manifests are unavailable. Timestamp and count alignment cannot establish identical zone-level occupancy. [evidence: A01, A05, A06, A07]

For Tables 1 and 2, the comparison directories are `v8_vs_v6_combined` and `v6_parameter_screen`. The first reuses controls from `v6_combined_climate_ab`. The second stores both arms under `holdout`. The MLP study uses `v6_mlp_fairbanks` and saved controls from `notebook_v6_vs_v3` and `v6_recovery_ab`. For Table 3, group the rows of `v8_5_full8640_8640.json` by configuration and average `kaggle_per_step` across matching scenario keys. The field name refers to the metric formula. These values come from local simulation. [evidence: A01, A03, A05, A06, A07]

The project archive includes a read-only verification script, `report_harness/audit.py`, with an inventory of file hashes and an episode-level export. Running the full check requires the original local result directories, the supplied notebooks, the internal summary and both Git snapshots. The local result directories are excluded from Git. Readers with the exported episode totals can reproduce the means, while daily concentration and exact trajectory equality require the step files. [evidence: A01, A02, A05, A07]


### Discussion insertion for Figure 1

Figure 1 shows why the Phoenix case matters. During day 17 alone the V6 bundle gained 1.843 reward units out of a net 2.757 for the episode. The curve identifies the interval worth investigating. The aggregate measurements cannot attribute that jump to one of the four parameters. [evidence: A05, A10]

**Figure 1.** Cumulative reward difference for the V6 bundle minus gain only on 7/Phoenix 3. Each day contains 288 consecutive steps from the episode start. Positive values favor the bundle. [evidence: A10]
