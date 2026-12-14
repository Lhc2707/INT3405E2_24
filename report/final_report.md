# Heat-balance dispatch across climates in the Smart Buildings Competition

**Le Hai Cuong** (24021397)  
University of Engineering and Technology, VNU  
**Le Nguyen Viet Anh** (24021365)  
University of Engineering and Technology, VNU

**INT3405E2_24 · Final Report**

## Abstract

We study how errors in thermal inference and equipment scheduling affect comfort, cost, and carbon emissions in simulated buildings. Our selected policy, **CMA-ES-Calibrated Geometry-Aware Heat-Balance Control**, combines heat-balance dispatch with a wall graph that corrects occupancy signals for changes in conducted heat, using 20 offline-calibrated parameters held fixed during inference. Across four local 30-day scenarios, a package of water, scheduling, and dispatch revisions reduced the mean penalty per step by 0.687% relative to an earlier supervisory controller. In a separate five-day comparison, a residual network lowered 30-minute mean absolute temperature error from 0.02275 to 0.00323 K, yet reduced the closed-loop control penalty by only 0.070%. On eight local 30-day scenarios, the selected controller averaged 0.01115323 per step; a pump and timing extension lowered that mean by 0.0323%, though excluding Denver reversed the sign. The submitted controller achieved 0.00931 on the Kaggle leaderboard. While these local panels support design decisions under specific conditions, they do not establish a verified ranking on unseen buildings.

## 1 Introduction

A rise in room temperature can reflect a new occupant, heat conducted through a partition, or the delayed effect of an earlier heating command, and each cause calls for a different response. A controller that mistakes heat from a neighboring zone for occupancy may continue conditioning an empty room, whereas a premature shutdown can expose remaining occupants to discomfort. The Smart Buildings Competition requires a heating, ventilation, and air conditioning (HVAC) policy to balance these trade-offs across diverse building layouts, equipment limits, and climates.

We retained the white-box structure of nmindui's public heat-balance controller, which combines a thermal observer, occupancy sensing, and a search over equipment settings. We investigated four questions: (1) where a supervisory adaptation lost reward, (2) when improved temperature forecasts actually altered switching decisions, (3) which heating and cooling schedules transferred across climates, and (4) how sensitive a geometry-aware controller was to parameter calibration and scenario composition. We addressed these questions by decomposing component losses, testing dispatch and start-time revisions, adding a wall-graph correction to occupancy detection, and jointly calibrating the observer and controller. Throughout, we rely on matched local comparisons, including negative results where an intermediate diagnostic improved while overall reward deteriorated.

## 2 Related work

Goldfeder et al. [\[1\]](#ref-1) introduce a simulator benchmark for HVAC control across varied building configurations, and the competition Starter Kit builds on Google's Smart Buildings Simulator (sbsim) using its official reward and scoring functions. Our controller architecture builds directly on nmindui's public notebook.

Drgona et al. [\[2\]](#ref-2) embed physical structure inside a recurrent model of multi-zone thermal dynamics; in contrast, our supervised experiments retained an explicit heat balance and fitted feedforward corrections to its residuals. Goel et al. [\[3\]](#ref-3) review classical recursive least squares (RLS) with uniform forgetting before proposing a directional variant, providing context for our classical fixed-forgetting RLS baseline. We also prototyped proximal policy optimization (PPO) [\[4\]](#ref-4) with a shared air handling unit (AHU) policy that pools unit representations symmetrically following Deep Sets [\[5\]](#ref-5). Finally, CMA-ES [\[6\]](#ref-6) offered a derivative-free alternative that optimizes fixed controller coefficients directly from complete rollout scores; the mirrored sampling scheme, regression penalties, and validation schedule are our implementation choices.

## 3 Problem and experimental setup

### 3.1 Objective and aggregation

The competition weights normalized productivity shortfall, energy cost, and carbon emissions by 0.6, 0.2, and 0.2, respectively. Writing these nonnegative penalties as $p_{i,t}, c_{i,t}, e_{i,t}$ for scenario $i$ at step $t$, the step reward is $r_{i,t}=-(0.6p_{i,t}+0.2c_{i,t}+0.2e_{i,t})$. Over $T_i$ evaluated steps and scenario set $S$, we define:
$$
R_i=\sum_{t=1}^{T_i}r_{i,t},\qquad J_i=|R_i/T_i|,\qquad J=\frac{1}{|S|}\sum_{i\in S}J_i.
$$
Higher total reward $R_i$ and lower mean penalty per step $J$ are better. We report $\Delta J=J_{\mathrm{candidate}}-J_{\mathrm{reference}}$ and $100\Delta J/J_{\mathrm{reference}}$ for positive references, so negative values indicate improvement. Each scenario carries equal weight with one recorded episode per configuration. Because a percentage computed from means can differ from the mean of scenario-level percentages, we report the former unless stated otherwise and round only for display. Dollar figures denote summed episode bills, and weighted comfort denotes the summed productivity penalty in reward units.

### 3.2 Evaluation protocols

Each scenario pairs a building with a weather series (e.g., 1/Atlanta 2 denotes `building_train_1/atlanta_2`) at five-minute control steps. Monthly local comparisons score all 8,640 steps from the episode start; where full trajectories were saved, we verified matching timestamps and building occupancy counts at every step and recomputed rewards, whereas for summary-only runs we verified matching scenarios, horizons, and shared controls (see Appendix B for panel definitions). Open-loop tests compare temperature forecasts on shared trajectories, while closed-loop tests allow each policy to alter subsequent states. Alongside monthly runs, we use three shorter protocols: a 1,440-step closed-loop test, a 1,440-step parameter screen following 288 warm-up steps, and a 2,880-step AHU scheduling sweep. Validation scores, gateway previews, and Kaggle leaderboard results are reported separately.

## 4 Research tracks

### 4.1 Heat-balance dispatch and diagnostics

**White-box baseline.** nmindui's controller estimates each zone's air temperature, slow thermal mass, and residual heat load from delayed observations and stored commands. It pairs building-level occupant counts with an assumed 70 W heat signature per person to infer departures, relaxing a zone's targets once departure credits reach capacity. Because each AHU serves multiple variable air volume (VAV) terminals, a single pressure or supply-temperature choice affects all connected zones, and reheat demand at one terminal can set the shared pump pressure. The baseline solver compares turning the AHU off (the idle plan) against a grid of pressure, supply-temperature, and recirculation settings, derives damper and coil demand, and sizes common pump pressure from the largest zone request.

**Where the supervisory controller lost reward.** We first tested a building-level supervisory network (12 inputs, 16 hidden units) that adjusted cooling and heating offsets, electricity weight, and margin scale every 30 minutes, and decomposed its losses across four 30-day scenarios (Table 1). The final column shows an overlapping time-based view, assigning off-hour steps to the morning preconditioning window whenever scheduled opening falls within the lead-time limit, even if equipment remains off.

**Table 1.** Supervisory controller on the diagnostic panel (8,640 steps per scenario). Components and total are positive weighted episode penalties in reward units (lower is better); Morning is the share of total penalty in the preconditioning window. Rounding can affect row sums.

| **Scenario** | **Comfort** | **Electricity** | **Gas** | **Carbon** | **Total** | **Morning (%)** |
| --- | --- | --- | --- | --- | --- | --- |
| 1/Atlanta 2 | 0.117 | 7.360 | 3.311 | 11.795 | 22.584 | 13.2 |
| 2/Denver 8 | 0.173 | 2.731 | 7.019 | 20.782 | 30.706 | 32.4 |
| 8/Fairbanks 8 | 1.315 | 5.395 | 42.070 | 128.145 | 176.924 | 33.5 |
| 4/Phoenix 8 | 0.039 | 4.542 | 1.091 | 4.091 | 9.763 | 15.5 |

In 8/Fairbanks 8, carbon contributed 128.145 of 176.924 penalty units (72.4%), with gas accounting for 126.896 of those units, while the morning window represented 59.324 units (33.5%) across all components. The boiler spent 979 steps in a high-temperature boost state representing 103.203 gas-and-carbon penalty units. This exposure includes heating needed to meet demand. Conversely, in 4/Phoenix 8, electricity alone accounted for 46.5% of the total penalty.

**From diagnosis to intervention.** These concentrated gas losses motivated replacing the supervisory controller's fixed two-hour 350 K boiler boost with a demand-driven water target computed from supply temperature, coil load, and available pressure, rising immediately with demand and decaying more slowly. Together with time-dependent energy valuation, revised occupancy logic, adaptive starts, and selective outdoor-air cooling, this formed our demand-reset package, which we evaluated as a whole against the reused Table 1 baselines. We also tested a pulse-width modulation (PWM) variant that alternated an active pulse with a coasting step against continuous demand-reset operation.

### 4.2 Residual thermal learning

**Predicting temperature before start-up.** On the early heat-balance controller, we trained a multilayer perceptron (MLP; hidden widths 24 and 12) to predict unconditioned temperature forecast errors, capping corrections at $\pm 1$ K. As an online alternative, we tested classical RLS (forgetting factor 0.998, blended over 144 updates) to adapt zone response, envelope exchange, background load, and occupancy terms. Both models followed identical physics trajectories for open-loop evaluation (Table 2), retaining off-mode windows within 3.25 hours of comfort start, and ran closed-loop with their own actions for control comparisons. Because a forecast correction only affects scheduling when the updated lead time crosses the remaining time to occupancy, we logged both forecast checks and threshold crossings.

**Table 2.** Open-loop MAE (K) on the short panel (1,440 steps per scenario, lower is better). Reference is the early heat balance; sample counts are pooled zone forecasts with equal weight per forecast.

| **Horizon (min)** | **Samples** | **Heat balance** | **RLS** | **Residual MLP** |
| --- | --- | --- | --- | --- |
| 15 | 13,398 | 0.01187 | 0.25813 | 0.00363 |
| 30 | 11,985 | 0.02275 | 0.31091 | 0.00323 |
| 60 | 8,883 | 0.04654 | 0.31491 | 0.00850 |

**Separating three residual targets.** A separate hybrid variant added predicted heat in watts (trained on residual heat per floor area) directly to the dispatch load. Later, we retrained a one-step temperature-correction MLP (14 inputs, hidden widths 32 and 16) on the adaptive physics controller, selecting epoch 26 of 30 on 2,430 Denver validation samples after training on 6,699 samples from separate building–weather pairs. This heating MLP adjusted only the preconditioning lead time when a prior action existed, the remaining time before occupancy was positive and within 30 minutes of the maximum lead, predicted heating shortfall exceeded 0.05 K, and cooling violation stayed below 0.05 K. Data collection used outdoor temperatures $\le 5\,^{\circ}\mathrm{C}$ whereas deployment required $\le 0\,^{\circ}\mathrm{C}$, scaling corrections by 0.70 and clipping to $\pm 0.35$ K. Unlike the earlier crossing counter, this run logged numerical lead changes above $10^{-6}$ hours.

**Residual reinforcement learning.** We also implemented a PPO prototype with a shared AHU encoder, local heads combining each unit's embedding with the building mean to adjust heating/cooling margins, off preference, and comfort weight, and a global head (mean/max pooling plus building features) adjusting boiler, preconditioning, and pump setpoints under a clipped objective. However, our saved actor checkpoint contains zero weights and biases in both output heads, matching the submission notebook identically; consequently, this prototype verifies the zero-residual wrapper rather than establishing a learned RL return.

### 4.3 Climate-aware HVAC scheduling

Building on the adaptive physics controller (which uses building-wide preconditioning and shared pump optimization), we compared its default start rule against two policies allowed to start heating up to ten minutes earlier: a fixed rule that advanced whenever eligible, and a risk-gated rule that advanced only if waiting one or two steps produced a predicted shortfall $\ge 0.20$ K that immediate heating reduced by at least 0.05 K. We also tested reranking cooling commands with a four-step forecast, and combined both into a joint schedule.

In parallel, we separated cold and mild periods via an exponentially smoothed outdoor temperature and tested two mild-weather adjustments: reducing the temperature-noise margin multiplier from 0.75 to 0.40, and setting the mild-weather gain adaptation rate to 0.02. Using this gain-only variant as a baseline, we ran a four-parameter screen varying each setting individually and evaluated the selected combination on four held-out pairs.

### 4.4 Geometry-aware control and CMA-ES calibration

**Deployment path.** Figure 1 illustrates the inference loop of our selected controller, where offline CMA-ES supplies 20 fixed coefficients while measurements, thermal states, and occupancy beliefs evolve online. At initialization, the controller maps zones and VAV terminals to AHUs and reads equipment limits; at each five-minute step, it ingests zone temperatures, outdoor conditions, schedules, water state, and building occupancy counts, returning discrete equipment commands and normalized continuous setpoints (supply temperature, static pressure, recirculation, dampers, reheat valves, water temperature, and differential pressure) clipped to native bounds.

![Controller data flow from observations to equipment and feedback](controller.svg)

**Figure 1.** Inference loop in the selected controller. Offline CMA-ES supplies fixed coefficients, while each five-minute update processes new observations, updates targets, and coordinates air and water delivery.

**Delay compensation.** The inherited resistance-capacitance observer tracks fast air temperature, slower thermal mass, and residual load per zone, augmented with envelope and operating-mode adjustments. Once two action records exist, the observer evaluates the older command against the new reading, clipping the temperature innovation to $\pm 3$ K before load adaptation or occupancy inference. It then updates the load estimate and propagates the delayed reading forward using the newest stored command, preventing the observer from attributing the full measured change to the most recent action.

**Heat transfer through walls.** To decouple inter-zone heat transfer from occupancy changes, the graph observer extracts connected interiors from `zone_map` and counts shared and exterior wall faces at an assumed 0.20 m spacing (defaulting to zero lengths if the map is missing or inconsistent). Multiplying these lengths by separate interior and exterior conductances per metre yields $G_{zj}$ and $G_{zo}$ in W/K. Letting $d_z$ denote the increment between the two stored room readings immediately preceding the current update, $d_{o,z}$ the increment from the previous to the current outdoor input, $\epsilon_z$ the clipped innovation (K), and $s_z$ the sensitivity (K/W), the corrected occupancy signal in watts is:
$$
q_z = \frac{\epsilon_z}{\max(s_z,10^{-9})}
- \sum_j G_{zj}(d_j-d_z) - G_{zo}(d_{o,z}-d_z).
$$
When a neighboring zone warms faster than zone $z$, the positive heat-flow increment reduces the residual attributed to an arrival. This correction feeds only the occupancy detector, leaving the raw innovation intact for load estimation. When the building count changes, the detector orients $q_z$ by the sign of the change, scales by 70 W/person, removes common variation, and updates a Bayesian zone-count distribution reconciled to the building total (falling back to the uncorrected signal if graph history is unavailable). Under our strict departure rule, an extra departure credit requires a stable operating mode, no credit from the baseline test, limited dispersion, and a feasible integer allocation matching the full observed decrease; zones are released only via the baseline departure-release rule or sufficient accumulated credit, never by vacancy probability alone.

### 4.5 Dispatch and preconditioning

**Start time and comfort targets.** Before occupancy, the policy estimates the steps needed to reach heating and cooling limits, converts the larger estimate to hours, and scales it by a fixed just-in-time (JIT) multiplier and an adaptive lead scale (which increases after large arrival violations and decreases after clean starts). Targets ramp smoothly toward the occupied band using live limits, separate heating and cooling margins, noise estimates, and verified departures, with precooling enabled under favorable outdoor conditions.

**Evaluating idle and active AHU plans.** For each AHU, the controller first predicts free-floating zone temperatures under zero forced air:
$$
T_z^{\mathrm{off}}=\frac{T_z+g_z(Q_z+b_z M_z+u_z O_z)}{1+g_z(b_z+u_z)},
$$
where $T_z$, $M_z$, and $O_z$ are air, mass, and outdoor temperatures, $Q_z$ is estimated load (W), $b_z$ and $u_z$ are mass and envelope conductances (W/K), and $g_z$ is step gain (K/W). For a predicted excursion of $m$ K beyond the target band, the solver applies $m$ up to 5 K and $5+0.2(m-5)^2$ above 5 K before multiplying by the zone's comfort weight, using this piecewise penalty for both idle and active plans. Outside active hours, selective night ventilation can replace the idle plan; during active hours, a zero-cost idle plan terminates search early unless precooling is beneficial.

For active dispatch, the controller estimates return temperature from prior flows and evaluates a coarse grid of 10 static pressures, 11 supply temperatures, and 8 recirculation fractions clipped to equipment limits (fixing supply temperature at its upper bound in heating-only mode), then refines the best point with up to five values per free axis. A restricted search reverts to mixed mode if the predicted violation on the opposite side of the comfort band (e.g., overheating in heating-only mode) becomes excessive. The active cost sums electricity-weighted fan, chiller, and pump demand, coil heat, and weighted comfort loss, minus a conditional credit for stored cooling. Although an AHU normally stays off when $C_{\mathrm{off}}$ is no higher than the active cost, during occupancy the solver overrides shutdown if the largest active-zone violation exceeds the calibrated threshold, the active plan cuts it by more than 0.08 K, and its cost stays below $1.35\max(C_{\mathrm{off}},1)$.

**Closing the water loop.** When shared pump optimization is active, the controller searches candidate pressures only if mean outdoor temperature is at least 265 K, demand-based pressure $p_{\max}$ exceeds 4.8 bar, and at least two zones request reheat; otherwise it uses $p_{\max}$. At each pressure $p$, it computes feasible valve fractions $v_z$ and delivered reheat, modeling pump power as proportional to $p^{3/2}\sum_z v_z$. The boiler target tracks coil demand and available tank energy (allowing end-of-day heat harvesting), and delivered quantities are stored for the next observer step.

Our selected configuration enables graph correction, Bayesian occupancy with strict departure checks, precooling, common pump optimization, and building-wide JIT scheduling, while disabling per-AHU start times, the empty-AHU gate, convex preheating, optional tank glide, legacy occupancy gating, residual networks, and the PPO actor. On dispatch failure, the policy reuses the last valid action or a safe default.

### 4.6 Offline parameter search

Distinct from an earlier five-parameter pilot on the early physics controller, our final geometry-aware policy uses a full-covariance CMA-ES search over 20 parameters. Each latent coordinate $\zeta_k$ maps smoothly to a physical parameter with reference $a_k$ and bounds $\ell_k, u_k$:
$$
\theta_k = a_k + \tanh(\zeta_k)
\begin{cases}
u_k-a_k & \zeta_k\ge 0,\\
a_k-\ell_k & \zeta_k<0,
\end{cases}
$$
so $\zeta=0$ recovers the exact reference even under asymmetric bounds. The trainer samples mirrored perturbations around the current mean, ranks simulated rollouts under an objective combining per-scenario relative changes, aggregate penalty change, regression penalties, coordinate regularization, and fallback penalties, and updates the mean, covariance, and step size [\[6\]](#ref-6). At inference, the embedded vector is decoded once (Appendix A lists all 20 coordinates; Appendix B details trainer settings).

## 5 Results

### 5.1 From component losses to monthly reward

Table 3 summarizes all monthly local comparisons. Against the supervisory controller, the demand-reset package reduced the mean penalty by 0.687% and lowered gas use in 8/Fairbanks 8 from 39,110 to 38,921 kWh (we do not compare boost-step counts directly because the two evaluators tagged boosts differently). PWM pulsing reduced simultaneous cooling and reheating in all four scenarios, cutting overlap from 872 to 631 steps and weighted comfort loss by 0.04756 units. Electricity, gas, and carbon penalties rose by 0.01096, 0.00791, and 0.03954, moving total reward from −238.3290 to −238.3399. Lower overlap thus proved an unreliable proxy for total reward.

**Table 3.** Monthly local comparisons (8,640 steps per policy and pair). Each row gives mean penalty per step $J$ and relative change from reference (lower is better). Reset denotes the demand-reset package; Selected CMA-ES denotes the submitted geometry-aware controller. Appendix B specifies each panel.

| **Candidate** | **Reference** | **Panel** | **Ref. $J$** | **Cand. $J$** | **Change (%)** |
| --- | --- | --- | --- | --- | --- |
| Demand reset | Supervisor | Diagnostic | 0.00694377 | 0.00689609 | −0.6866 |
| Pulsed dispatch | Reset | Diagnostic | 0.00689609 | 0.00689641 | +0.0046 |
| Load residual | Early physics | Load | 0.00836261 | 0.00834504 | −0.2100 |
| Airflow revision | Early physics | Hot | 0.00724851 | 0.00724935 | +0.0116 |
| Pilot calibration | Early physics | Pilot | 0.01164237 | 0.01164321 | +0.0073 |
| Fixed early heat | Adaptive | Cold | 0.03097913 | 0.03104312 | +0.2066 |
| Risk-based heat | Adaptive | Cold | 0.03097913 | 0.03096756 | −0.0373 |
| Narrow margin | Adaptive | Seasonal | 0.00960634 | 0.00962610 | +0.2057 |
| Gain adjustment | Adaptive | Seasonal | 0.00960634 | 0.00959160 | −0.1534 |
| Cooling lookahead | Adaptive | Mixed | 0.00858824 | 0.00858425 | −0.0465 |
| Joint schedule | Adaptive | Mixed | 0.00858824 | 0.00858213 | −0.0711 |
| Wall inference | Joint schedule | Mixed | 0.00858213 | 0.00859894 | +0.1959 |
| Four settings | Gain only | Transfer | 0.01389278 | 0.01381380 | −0.5685 |
| Pump and timing | Selected CMA-ES | Calibration | 0.01115323 | 0.01114963 | −0.0323 |

### 5.2 Predictive accuracy and switching decisions

At a 30-minute horizon, the early residual MLP cut open-loop MAE by 86% relative to the heat balance (Table 2), and the closed-loop penalty on the same three five-day scenarios fell from 0.01713292 to 0.01712086 (0.070%). In the scheduling diagnostics, 5 of 52 checks crossed a start threshold, all in Fairbanks. By contrast, RLS increased the penalty to 0.01943125, with its largest regression also in Fairbanks. The separate load-residual model reduced monthly penalty by 0.210% across five pairs, though it altered dispatch heat loads directly rather than start timing.

On the Denver validation set, the retrained heating MLP reduced one-step RMSE from 0.08958 K to 0.05998 K (0.06346 K with blend and clipping limits applied, without the colder deployment gate). Across the two monthly Fairbanks episodes, however, even though the estimated heating lead changed on 717 of 858 checks in 1/Fairbanks 1 and 498 of 858 in 8/Fairbanks 8, all 17,280 paired step rewards were identical ($J=0.03097913$).

### 5.3 Negative results and design decisions

Table 4 summarizes why we rejected several interventions despite favorable intermediate metrics (detailed diagnostics appear in Appendix C). In 8/Fairbanks 8, advancing heating by default raised weighted comfort loss by 1.319 units, whereas risk-gated starts reduced it by 0.106 units, triggering on 15 of 29 eligible checks in 1/Fairbanks 1 and 21 of 23 in 8/Fairbanks 8. Narrowing the mild-weather noise buffer saved USD 4.09 in electricity across four scenarios but added 0.800 weighted comfort units. On the mixed panel, risk-based heating (−0.0246%) and cooling lookahead (−0.0465%) combined to lower $J$ by 0.0711%, yet on the Kaggle leaderboard the adaptive reference scored 0.00938 versus 0.00939 for the joint schedule, reversing the local ordering.

**Table 4.** Summary of rejected or conditional interventions against their controls (steps per scenario; negative percentages favor the candidate). The PPO row reports maximum absolute difference in normalized continuous actions.

| **Hypothesis** | **Reference** | **Panel, steps** | **Result** | **Interpretation and decision** |
| --- | --- | --- | --- | --- |
| Fit coefficients by RLS | Early physics | Short, 1,440 | +13.415% | Penalty rose in all three cases; retain the physics update. |
| Correct forecasts by MLP | Early physics | Short, 1,440 | −0.070% | Only five checks crossed the threshold; test switching separately. |
| Retrain the heating MLP | Adaptive | Cold, 8,640 | 0% | All step rewards tied; leave the correction out. |
| Add PPO residuals | Zero actor vs adaptive core | Denver and Singapore, 72 each | 0 | Parity verifies the wrapper; nonzero actor trial required. |
| Pulse and coast (PWM) | Demand reset | Diagnostic, 8,640 | +0.0046% | Less overlap left higher net loss; keep continuous dispatch. |
| Schedule each air handler | Adaptive core | Timing, 2,880 | −0.215% | Two cold cases disagreed; retain building-wide timing. |
| Recompute return air and cap flow | Early physics | Hot, 8,640 | +0.0116% | Delivered flow never hit the cap; test higher loads first. |
| Tune five settings by CMA-ES | Early physics | Pilot, 8,640 | +0.0073% | Comfort loss rose; keep pilot separate from final search. |
| Advance heating by default | Adaptive | Cold, 8,640 | +0.207% | Gas cost and comfort loss rose; test a risk gate. |
| Reduce the noise margin | Adaptive | Seasonal, 8,640 | +0.206% | Comfort loss rose despite cheaper electricity; retain margin. |
| Combine heat and cooling rules | Adaptive | Mixed, 8,640 | −0.071% | Kaggle and local scores moved in opposite directions. |
| Combine four screened changes | Gain only | Transfer, 8,640 | −0.568% | Phoenix determined the sign; keep as a sensitivity test. |

### 5.4 Sensitivity to the climate mix

The uncalibrated wall-inference controller improved four of five months relative to the joint schedule, cutting electricity and gas bills by USD 6.30 and USD 2.38, but its 0.560% regression in 8/Fairbanks 8 (adding 1.381 weighted comfort units) outweighed those gains; excluding Fairbanks turns the +0.196% mean increase into a −0.128% decrease. Because the two policies also differ in scheduling, this contrast does not isolate the wall correction alone.

In the four-parameter screen, we selected a disturbance rate of 0.70, a lead multiplier of 1.20, an electricity multiplier of 1.15, and a comfort-weight multiplier of 0.80 (altering internal decisions while leaving evaluator weights unchanged). On the four Transfer pairs, this bundle lowered the mean penalty by 0.00007898 per step (0.568%), cutting electricity bills by USD 44.47 while raising gas bills by USD 2.23; weighted comfort and energy penalties fell by 1.890 and 0.844 units, while weighted carbon rose by 0.005. In Fairbanks (6,098 steps classified as cold), weighted comfort penalty rose from 7.033 to 7.746 despite lower electricity spend. Crucially, as Figure 2 shows, a single 288-step block (day 17) in 7/Phoenix 3 contributed 1.843 of the episode's 2.757 reward-unit gain (66.84%), and omitting Phoenix reversed the aggregate result to a +0.0065% increase.

![Cumulative reward difference on the Phoenix scenario](phoenix.svg)

**Figure 2.** Cumulative reward difference for the four-setting bundle minus the gain-only baseline on 7/Phoenix 3 (288 consecutive steps per day; positive values favor the bundle).

### 5.5 Performance of the calibrated controller

In our full-month evaluation on the eight Calibration pairs (Table 10), we compared the selected CMA-ES controller against an extension adding a second shared-pump optimization pass and per-AHU JIT scheduling for buildings with at least eight AHUs. The extension improved only two scenarios (1/Atlanta 2 and 2/Denver 8); the gain on 2/Denver 8 drove the −0.0323% overall drop (mean scenario percentage −0.1839%), whereas excluding Denver reversed the change to +0.0338%. Adding convex preheating yielded identical per-scenario penalties across all eight cases.

**Gateway and leaderboard.** On the Kaggle gateway preview (8,641 steps on 1/Atlanta 2), the submitted CMA-ES controller recorded $R_i=-22.20701$. The same controller (Selected column in Table 5) achieved 0.00931 on the Kaggle leaderboard.

## 6 Discussion and limitations

In the retrained MLP experiment, changes in predicted lead time were observed alongside identical monthly rewards. The five-minute switching boundary offers a plausible explanation, which could be tested using actuator traces around the threshold. Similarly, isolating the wall-graph mechanism would require holding scheduling and calibration fixed while toggling only the heat-flow correction.

Our monthly comparisons also highlight high sensitivity to individual scenarios: a single high-penalty month or event can dominate equal-weighted means, as seen with Phoenix in the four-setting bundle and Denver in the pump-and-timing extension. We retain every scenario in our headline estimates and report leave-one-out checks strictly as sensitivity diagnostics. Finally, our saved runs do not isolate the gain of CMA-ES against an untuned wall-inference baseline within a single matched run, and validation-pair reuse, panel overlap, and single trajectories per condition preclude statistical uncertainty intervals or claims of real-world savings.

## 7 Conclusion

**CMA-ES-Calibrated Geometry-Aware Heat-Balance Control** combines wall-graph heat-flow correction with online thermal adaptation and 20 offline-calibrated parameters. Our experiments demonstrate why evaluating the full closed loop is essential: the early residual MLP substantially reduced open-loop forecast error and crossed the start threshold in five checks, and reducing simultaneous cooling and reheating coincided with a slight net penalty increase. The demand-reset package lowered penalty by 0.687% across four local months, and our selected CMA-ES controller reached 0.00931 on the Kaggle leaderboard. A matched comparison between the calibrated vectors and their zero-vector reference across unseen buildings and repeated seeds remains the clearest next step to isolate the value of calibration.

## References

<a id="ref-1"></a>[1] Judah Goldfeder, Victoria Dean, Zixin Jiang, Xuezheng Wang, Bing Dong, Hod Lipson and John Sipple. [The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability](https://arxiv.org/abs/2410.03756). arXiv:2410.03756, 2024.

<a id="ref-2"></a>[2] Jan Drgona, Aaron R. Tuor, Vikas Chandan and Draguna L. Vrabie. [Physics-constrained Deep Learning of Multi-zone Building Thermal Dynamics](https://arxiv.org/abs/2011.05987). arXiv:2011.05987, 2020.

<a id="ref-3"></a>[3] Ankit Goel, Adam L. Bruce and Dennis S. Bernstein. [Recursive Least Squares with Variable-Direction Forgetting – Compensating for the loss of persistency](https://arxiv.org/abs/2003.03523). arXiv:2003.03523, 2020.

<a id="ref-4"></a>[4] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv:1707.06347, 2017.

<a id="ref-5"></a>[5] Manzil Zaheer, Satwik Kottur, Siamak Ravanbakhsh, Barnabas Poczos, Ruslan Salakhutdinov and Alexander Smola. [Deep Sets](https://arxiv.org/abs/1703.06114). arXiv:1703.06114, 2017.

<a id="ref-6"></a>[6] Nikolaus Hansen. [The CMA Evolution Strategy: A Tutorial](https://arxiv.org/abs/1604.00772). arXiv:1604.00772, 2016, revised 2023.

## Appendix A. Controller configuration and parameter provenance

**Table 5.** Fixed inference parameters from the notebook specifications and checkpoint vectors. Anchor denotes zero latent input; Selected denotes the submitted CMA-ES configuration and Alternate denotes the other archived fit of the same strategy. Unit 1 denotes a dimensionless quantity, temperatures use K, and start offset uses five-minute steps.

| **Group** | **Coordinate** | **Unit** | **Anchor** | **Selected** | **Alternate** |
| --- | --- | --- | --- | --- | --- |
| Observer | `MASS_RATE` | 1 | 0.022 | 0.02444 | 0.02663 |
| Observer | `DISTURBANCE_RATE` | 1 | 0.500 | 0.61066 | 0.59127 |
| Observer | `UA_NIGHT_RATE` | 1 | 0.015 | 0.01034 | 0.00851 |
| Observer | `G_INT_W_PER_MK` | W/(m K) | 7.500 | 7.95061 | 7.99189 |
| Observer | `G_EXT_W_PER_MK` | W/(m K) | 4.350 | 3.95600 | 3.51725 |
| Comfort | `BASE_MARGIN_HEAT` | K | 0.015 | 0.02473 | 0.01499 |
| Comfort | `BASE_MARGIN_COOL` | K | 0.015 | 0.04043 | 0.02922 |
| Comfort | `MARGIN_SIGMA` | 1 | 0.750 | 1.23891 | 1.30139 |
| Comfort | `OCC_W_SCALE_COLD` | 1 | 1.000 | 0.91774 | 0.98777 |
| Comfort | `OCC_W_SCALE_HOT` | 1 | 1.000 | 1.12031 | 1.14274 |
| Comfort | `OFF_NEGLECT_REAL_VIOL_K` | K | 0.220 | 0.21669 | 0.20792 |
| Occupancy | `OCC_MAX_SPREAD` | 1 | 0.300 | 0.34888 | 0.27876 |
| Occupancy | `OCC_ONE_LOW` | 1 | 0.620 | 0.62450 | 0.64789 |
| Occupancy | `ZERO_OA_MICRO_K` | K | 0.180 | 0.10247 | 0.08959 |
| Occupancy | `PRECOOL_BONUS_SCALE` | 1 | 1.000 | 1.06425 | 1.50814 |
| Plant | `JIT_LEAD_SCALE` | 1 | 1.000 | 0.85910 | 0.88728 |
| Plant | `PRECOND_STEPS_OFFSET` | steps | 2.500 | 2.16629 | 2.03613 |
| Plant | `PRECOND_W_SCALE` | 1 | 1.000 | 1.04501 | 0.97395 |
| Plant | `DESIGN_PUMP_BAR` | bar | 4.500 | 4.42605 | 3.71972 |
| Plant | `HOT_WATER_MIN` | K | 314.000 | 311.99190 | 312.72529 |

The observer coordinates govern thermal memory, load updates, and wall coupling; comfort coefficients set margins, occupied weights, and idle-override thresholds; occupancy and precooling settings govern departure release and advance cooling; and plant settings control start timing, pump pressure, and minimum water temperature. The inherited 70 W/person signature and 0.20 m wall-face spacing were held fixed.

Both saved checkpoints record generation 10 with validation means of 0.01187085 (Selected) and 0.01187567 (Alternate) penalty units per step. Each submission notebook embeds only its latent vector, while generation and validation metadata reside in the corresponding checkpoint files. A separate ten-day screen (Appendix C) recorded 0.01187049 for the selected configuration.

## Appendix B. Evaluation and reproduction

**Diagnostics and timing.** The Diagnostic panel uses the four pairs in Table 1; the demand-reset successor to the supervisory controller serves as the continuous control for pulsed dispatch, with both comparisons reusing summary records. The Timing panel uses 2/Denver 8, 8/Fairbanks 8, 8/Phoenix 4, and 1/Fairbanks 1 for ten days (2,880 steps) each.

**Residual prediction.** The Short panel uses five days (1,440 steps) each on 1/Fairbanks 1, 1/Singapore 8, and 8/Denver 6, with the early forecast network trained on 2/Fairbanks 2, 4/Singapore 3, and 5/Denver 3. The later heating network used two $\tanh$ layers, AdamW, Huber loss, and seed 42, trained on seven days (2,016 steps) per pair from 2/Fairbanks 2 and 7/Atlanta 8 and validated on 4/Denver 2; its monthly Cold evaluation used 1/Fairbanks 1 and 8/Fairbanks 8 against the unchanged adaptive physics controller.

**Early physics and tuning.** Hot comprises 8/Phoenix 4 and 8/Singapore 7; Pilot adds 8/Fairbanks 8; Load adds 8/Atlanta 1 and 8/Denver 6 to Pilot (all compared against early physics). The five-parameter pilot ran 12 trials with `pycma` 4.6.0 (seed 42) on 864-step windows for 1/Fairbanks 1, 1/Phoenix 5, and 7/Singapore 6, evaluated on the distinct Pilot pairs.

**Scheduling and parameter selection.** Seasonal adds 8/Atlanta 1 to Pilot, and Mixed adds 4/Denver 2 to Seasonal. The gain-only baseline applies to mild conditions using a 24-hour outdoor filter, a $-16\,^{\circ}\mathrm{C}$ threshold, and 4 K hysteresis. The screen compared this control and eight single-parameter changes on Seasonal (36 runs of 288 warm-up + 1,440 scored steps), with seed 42 selecting 2023 start dates of 11 February (Atlanta), 7 June (Phoenix), 15 October (Singapore), and 23 November (Fairbanks) at 06:00. We retained the direction with the lowest negative mean percentage if it improved at least two cases. Transfer comprises 1/Fairbanks 1, 2/Atlanta 3, 7/Phoenix 3, and 7/Singapore 6 (held out from this screen).

**Search configuration.** Our CMA-ES trainer optimizes on 7/Fairbanks 7, 1/Denver 7, 7/Phoenix 3, and 8/Atlanta 1 (buildings 1, 7, and 8 recur in Calibration with different weather series). The CLI defaults to 60 generations, whereas the Kaggle launcher requests 120 generations with a 10.6-hour cutoff, four workers, seed 2026, initial step size 0.35, and 12 candidates in six mirrored pairs over rotating 1,440-, 1,584-, or 1,728-step slices. Every five generations, it validates the search mean on eight 2,880-step Calibration scenarios against the zero vector.

For fractional changes $h_i=(J_i-J_i^0)/J_i^0$ from positive references $J_i^0$, with $h=(J-J^0)/J^0$, $\bar h$ the mean of $h_i$, $[x]_+=\max(0,x)$, and $n_g$ guarded steps, the trainer minimizes:
$$
L=\tfrac12(\bar h+h)+2.5\sum_i[h_i-0.002]_+
+0.0005\sum_k[|\zeta_k|-1.5]_+^2+10n_g.
$$
A validation mean replaces the saved checkpoint only if it reduces $L$ by more than $10^{-7}$ with $n_g=0$. Calibration comprises 1/Atlanta 2, 1/Fairbanks 1, 2/Denver 8, 4/Phoenix 8, 5/Singapore 4, 7/Atlanta 8, 8/Fairbanks 8, and 8/Phoenix 4. The monthly evaluator uses the same pairs with occupancy normalization 125 and per-scenario convection/occupancy seeds. Complete simulator seed manifests and full optimization histories were not retained, and matching timestamps and building counts cannot guarantee identical zone-level occupancy.

## Appendix C. Additional results and ablations

**Equipment overlap.** Table 6 counts each affected step once even when multiple AHUs cool and reheat simultaneously. The diagnostic overlap loss fell from 5.949 to 3.651 reward units; adding it to the reward decomposition would double-count part of the same energy use.

**Table 6.** Continuous demand reset (A) versus pulsed operation (B), 8,640 steps each. Lower overlap counts and estimated overlap losses are preferable; higher episode reward $R_i$ is better.

| **Scenario** | **Steps A** | **Steps B** | **Loss A** | **Loss B** | **$R_i$ A** | **$R_i$ B** |
| --- | --- | --- | --- | --- | --- | --- |
| 1/Atlanta 2 | 111 | 78 | 0.673 | 0.529 | −22.2341 | −22.2583 |
| 2/Denver 8 | 481 | 387 | 2.274 | 1.754 | −30.4374 | −30.4877 |
| 8/Fairbanks 8 | 53 | 17 | 2.822 | 1.206 | −175.9338 | −175.7964 |
| 4/Phoenix 8 | 227 | 149 | 0.181 | 0.162 | −9.7236 | −9.7975 |

**Forecast checks.** Table 7 separates the original controller from applying the new lead calculation with an uncorrected physical forecast, which alone raised $J$ by 0.0846%. Only Fairbanks recorded start-decision crossings between the corrected and uncorrected lead tests.

**Table 7.** Five-day control penalty $J_i$ per step (lower is better). Lead only uses the physics forecast; Crossings count start-decision changes among MLP checks.

| **Scenario** | **Physics** | **RLS** | **Lead only** | **MLP** | **Crossings** |
| --- | --- | --- | --- | --- | --- |
| 1/Fairbanks 1 | 0.03987034 | 0.04638425 | 0.03991384 | 0.03983418 | 5/22 |
| 1/Singapore 8 | 0.00734482 | 0.00741974 | 0.00734482 | 0.00734482 | 0/15 |
| 8/Denver 6 | 0.00418359 | 0.00448975 | 0.00418359 | 0.00418359 | 0/15 |

**PPO engineering tests.** Over 72 iterations each in 2/Denver 8 and 5/Singapore 4, the zero actor matched the physics core with zero difference in continuous actions, and synthetic weights showed a maximum Torch-versus-NumPy discrepancy of $1.49\times10^{-7}$. A separate Denver timing run (8 warm-up + 288 copied-observation iterations with synthetic weights, hardware unspecified) averaged 1.3394 ms/iteration. These checks verify numerical parity and test-specific overhead rather than policy return or deployment latency.

**Timing and airflow.** Allowing each AHU to start preconditioning independently produced ten-day sweep changes of −0.466% in 2/Denver 8, +0.172% in 8/Fairbanks 8, +0.000% in 8/Phoenix 4, and −0.389% in 1/Fairbanks 1 relative to building-wide timing (exact sweep settings unavailable). The airflow revision recomputed return air per plan and imposed a 20 m$^3$/s AHU cap, though neither hot-climate trajectory reached the cap.

**Climate trade-offs.** Table 8 compares scheduling and margin revisions against the adaptive policy, while Table 9 reports the wall-inference and four-setting comparisons against their respective baselines.

**Table 8.** Monthly results against adaptive physics (8,640 steps per variant). Fixed and Risk advance heating, Margin narrows the comfort buffer, and Joint combines risk-based heating with cooling lookahead. Lower $J_i$ and negative changes are better; The electricity, gas, and comfort columns report candidate minus reference. Electricity and gas are in USD and comfort is in weighted reward units.

| **Variant** | **Pair** | **Ref. $J_i$** | **Cand. $J_i$** | **%** | **Elec.** | **Gas** | **Comfort** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed | 1/Fairbanks 1 | 0.04177654 | 0.04175975 | −0.040 | −3.00 | +4.03 | −0.608 |
| Fixed | 8/Fairbanks 8 | 0.02018171 | 0.02032649 | +0.717 | −0.24 | −0.42 | +1.319 |
| Risk | 1/Fairbanks 1 | 0.04177654 | 0.04175362 | −0.055 | −2.86 | +3.68 | −0.603 |
| Risk | 8/Fairbanks 8 | 0.02018171 | 0.02018150 | −0.001 | −2.13 | +0.89 | −0.106 |
| Margin | 8/Atlanta 1 | 0.00390285 | 0.00390248 | −0.009 | −0.25 | −0.51 | +0.087 |
| Margin | 8/Fairbanks 8 | 0.02018171 | 0.02021093 | +0.145 | −1.08 | +0.90 | +0.147 |
| Margin | 8/Phoenix 4 | 0.00915816 | 0.00919876 | +0.443 | −2.45 | 0.00 | +0.468 |
| Margin | 8/Singapore 7 | 0.00518264 | 0.00519222 | +0.185 | −0.30 | 0.00 | +0.098 |
| Joint | 4/Denver 2 | 0.00451583 | 0.00450482 | −0.244 | −0.35 | −1.14 | −0.008 |
| Joint | 8/Atlanta 1 | 0.00390285 | 0.00390351 | +0.017 | −0.03 | +0.04 | −0.002 |
| Joint | 8/Fairbanks 8 | 0.02018171 | 0.02018150 | −0.001 | −2.13 | +0.89 | −0.106 |
| Joint | 8/Phoenix 4 | 0.00915816 | 0.00914358 | −0.159 | −0.22 | 0.00 | −0.115 |
| Joint | 8/Singapore 7 | 0.00518264 | 0.00517726 | −0.104 | −0.16 | 0.00 | −0.038 |

**Table 9.** Monthly results over 8,640 steps. Wall compares wall inference against the joint schedule; Bundle compares four settings against gain only. Units and the candidate-minus-reference convention follow Table 8.

| **Variant** | **Pair** | **Ref. $J_i$** | **Cand. $J_i$** | **%** | **Elec.** | **Gas** | **Comfort** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wall | 4/Denver 2 | 0.00450482 | 0.00450458 | −0.005 | −0.33 | −0.74 | +0.077 |
| Wall | 8/Atlanta 1 | 0.00390351 | 0.00389567 | −0.201 | −0.38 | −0.33 | +0.002 |
| Wall | 8/Fairbanks 8 | 0.02018150 | 0.02029455 | +0.560 | +2.21 | −1.31 | +1.143 |
| Wall | 8/Phoenix 4 | 0.00914358 | 0.00912713 | −0.180 | −4.75 | 0.00 | +0.074 |
| Wall | 8/Singapore 7 | 0.00517726 | 0.00517278 | −0.087 | −3.05 | 0.00 | +0.085 |
| Bundle | 1/Fairbanks 1 | 0.04179024 | 0.04186351 | +0.175 | −17.32 | +2.22 | +0.714 |
| Bundle | 2/Atlanta 3 | 0.00267282 | 0.00264400 | −1.078 | −8.97 | +0.02 | −0.113 |
| Bundle | 7/Phoenix 3 | 0.00566831 | 0.00534918 | −5.630 | −14.61 | 0.00 | −2.254 |
| Bundle | 7/Singapore 6 | 0.00543975 | 0.00539852 | −0.758 | −3.57 | 0.00 | −0.237 |

**Short option screen.** On the eight Table 10 pairs over 2,880 steps (anchored on an ensemble vector at $J=0.01187936$), two-pass pump optimization recorded 0.01186460, whereas selective per-AHU JIT (0.01188849) and single-person release (0.01200885) increased the penalty.

**Table 10.** Monthly local penalty $J_i$ per step for the selected CMA-ES controller and the pump-and-timing extension (8,640 steps per policy; lower values and negative changes favor the extension).

| **Pair** | **Selected CMA-ES** | **Pump and timing** | **Change (%)** |
| --- | --- | --- | --- |
| 1/Atlanta 2 | 0.00256997 | 0.00256995 | −0.0009 |
| 1/Fairbanks 1 | 0.04179286 | 0.04180860 | +0.0377 |
| 2/Denver 8 | 0.00353974 | 0.00348200 | −1.6313 |
| 4/Phoenix 8 | 0.00112553 | 0.00112579 | +0.0228 |
| 5/Singapore 4 | 0.00525321 | 0.00525322 | +0.0002 |
| 7/Atlanta 8 | 0.00573016 | 0.00573057 | +0.0072 |
| 8/Fairbanks 8 | 0.02017898 | 0.02018643 | +0.0369 |
| 8/Phoenix 4 | 0.00903541 | 0.00904049 | +0.0563 |

**Additional monthly contrasts.** Table 11 separates the three revisions applied to the early physics controller from the three interventions on the adaptive controller. The pilot improved Fairbanks, but its Phoenix regression exceeded that gain in absolute penalty per step; the airflow change added USD 0.30 in electricity across the two hot scenarios.

**Table 11.** Monthly penalty and component changes (8,640 steps per variant). Load, Flow, and Pilot compare the heat residual, revised airflow, and five-parameter search against early physics; Gain, Risk, and Cooling compare gain adjustment, early heating, and cooling lookahead against adaptive physics. Units and the candidate-minus-reference convention follow Table 8, which also shows 8/Fairbanks 8 Risk.

| **Variant** | **Pair** | **Ref. $J_i$** | **Cand. $J_i$** | **%** | **Elec.** | **Gas** | **Comfort** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Load | 8/Atlanta 1 | 0.00395496 | 0.00396617 | +0.284 | +0.41 | +0.34 | +0.034 |
| Load | 8/Denver 6 | 0.00293097 | 0.00292970 | −0.043 | +0.39 | 0.00 | −0.031 |
| Load | 8/Fairbanks 8 | 0.02043009 | 0.02039697 | −0.162 | −0.62 | +0.47 | −0.338 |
| Load | 8/Phoenix 4 | 0.00933350 | 0.00926928 | −0.688 | −9.45 | 0.00 | −0.146 |
| Load | 8/Singapore 7 | 0.00516352 | 0.00516309 | −0.008 | +0.39 | 0.00 | −0.023 |
| Flow | 8/Phoenix 4 | 0.00933350 | 0.00933358 | +0.001 | +0.02 | 0.00 | 0.000 |
| Flow | 8/Singapore 7 | 0.00516352 | 0.00516512 | +0.031 | +0.28 | 0.00 | 0.000 |
| Pilot | 8/Fairbanks 8 | 0.02043009 | 0.02039943 | −0.150 | −7.43 | −1.04 | +0.265 |
| Pilot | 8/Phoenix 4 | 0.00933350 | 0.00936520 | +0.340 | +7.23 | 0.00 | −0.044 |
| Pilot | 8/Singapore 7 | 0.00516352 | 0.00516501 | +0.029 | +0.35 | 0.00 | 0.000 |
| Gain | 8/Atlanta 1 | 0.00390285 | 0.00387161 | −0.800 | +0.29 | −1.18 | −0.086 |
| Gain | 8/Phoenix 4 | 0.00915816 | 0.00915127 | −0.075 | +0.23 | 0.00 | −0.064 |
| Gain | 8/Singapore 7 | 0.00518264 | 0.00517549 | −0.138 | −0.87 | 0.00 | −0.024 |
| Gain | 8/Fairbanks 8 | 0.02018171 | 0.02016803 | −0.068 | +0.15 | −0.37 | −0.086 |
| Risk | 4/Denver 2 | 0.00451583 | 0.00450482 | −0.244 | −0.35 | −1.14 | −0.008 |
| Risk | 8/Fairbanks 8 | 0.02018171 | 0.02018150 | −0.001 | −2.13 | +0.89 | −0.106 |
| Risk | 8/Atlanta 1 | 0.00390285 | 0.00390350 | +0.017 | −0.03 | +0.04 | −0.002 |
| Risk | 8/Phoenix 4 | 0.00915816 | 0.00915816 | 0.000 | 0.00 | 0.00 | 0.000 |
| Risk | 8/Singapore 7 | 0.00518264 | 0.00518264 | 0.000 | 0.00 | 0.00 | 0.000 |
| Cooling | 4/Denver 2 | 0.00451583 | 0.00451583 | 0.000 | 0.00 | 0.00 | 0.000 |
| Cooling | 8/Fairbanks 8 | 0.02018171 | 0.02018171 | 0.000 | 0.00 | 0.00 | 0.000 |
| Cooling | 8/Atlanta 1 | 0.00390285 | 0.00390286 | 0.000 | 0.00 | 0.00 | 0.000 |
| Cooling | 8/Phoenix 4 | 0.00915816 | 0.00914358 | −0.159 | −0.22 | 0.00 | −0.115 |
| Cooling | 8/Singapore 7 | 0.00518264 | 0.00517726 | −0.104 | −0.16 | 0.00 | −0.038 |
