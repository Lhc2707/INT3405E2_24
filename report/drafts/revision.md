# Heat-balance dispatch across climates in the Smart Buildings Competition

**INT3405E2_24 · Final Report**

## Abstract

We study how errors in thermal inference and equipment scheduling affect comfort, cost and carbon emissions in simulated buildings. Our selected policy, **CMA-ES-Calibrated Geometry-Aware Heat-Balance Control**, combines heat-balance dispatch with a wall graph that corrects occupancy signals for changes in conducted heat. Its 20 parameters are fitted offline by covariance matrix adaptation evolution strategy (CMA-ES) and held fixed during inference. Across four local 30-day scenarios, a package of water, scheduling and dispatch changes reduced the mean penalty per step by 0.687% relative to an earlier supervisory controller. In a separate five-day comparison, a residual network reduced 30-minute mean absolute temperature error from 0.02275 to 0.00323 K while reducing the control penalty by only 0.070%. The selected cloud-calibrated configuration averaged 0.01115323 per step on eight local 30-day scenarios. A pump and timing extension lowered that mean by 0.0323%, but excluding Denver reversed the result. These panels support decisions about the tested controllers under specific conditions. They provide no verified ranking on unseen buildings. [evidence: T01, T03, T06, A03, F02]

## 1 Introduction

A rise in room temperature can reflect a new occupant, heat conducted through a partition, or the effect of an earlier heating command. These explanations call for different actions. A controller that mistakes heat from a neighboring zone for occupancy may keep conditioning an empty room. Conversely, an early shutdown can expose the remaining occupants to discomfort. The Smart Buildings Competition requires a heating, ventilation and air conditioning (HVAC) policy to make these decisions across buildings with different layouts, equipment and weather. [evidence: B01, B02, M04]

Our starting point was nmindui's public heat-balance controller. It already combined a thermal observer, occupancy sensing and a search over equipment settings. We retained this structure and investigated four questions. Where did a supervisory adaptation lose reward? When did better temperature predictions change control decisions? Which heating and cooling schedules transferred across climates? Finally, how sensitive was the choice of a geometry-aware controller to calibration and scenario selection? [evidence: B01, T01, T03, T05, A03]

We addressed these questions by decomposing the penalty, testing changes to dispatch and start times, and adding a wall-based correction to the occupancy detector. We then calibrated the observer and controller jointly. We use matched local comparisons to examine the proposed mechanisms, including cases where a diagnostic improved and the objective deteriorated. Appendix D identifies the code and measurement records behind each experiment. [evidence: T01, T02, T06, M05]

## 2 Related work

Goldfeder et al. [1] describe a simulator benchmark for HVAC control across varied building configurations. The competition organizers supplied the Starter Kit, built on Google's Smart Buildings Simulator (sbsim). We use the competition's own reward and scoring implementation. The public notebook by nmindui supplied the controller architecture. We trace the inherited code separately in Appendix D. [evidence: S02, B01, B02]

Drgona et al. [2] encode physical structure in a recurrent model of multi-zone thermal dynamics. Our supervised experiments retained an explicit heat balance and fitted feedforward corrections to its errors. Goel et al. [3] introduce classical recursive least squares (RLS) with uniform forgetting before developing a directional variant. We studied the classical update with a fixed forgetting factor. Both works provide background for interpreting the experiments. [evidence: S02, T03, T04]

The project also implemented proximal policy optimization (PPO) [4] with a shared policy for air handling units (AHUs). The prototype pools unit representations using symmetric operations, following the permutation-invariance principle of Deep Sets [5]. CMA-ES [6] offered a different way to learn from simulation. It optimizes the coefficients of a fixed controller using complete rollout scores. The mirrored sampling scheme, regression penalties and validation schedule are project implementation choices. [evidence: S02, T04, M05]

## 3 Problem and experimental setup

### 3.1 Objective and aggregation

The competition weights normalized productivity shortfall, energy cost and carbon emissions by 0.6, 0.2 and 0.2. Writing all three as nonnegative penalties $p_{i,t},c_{i,t},e_{i,t}$ for scenario $i$ at step $t$, reward is $r_{i,t}=-(0.6p_{i,t}+0.2c_{i,t}+0.2e_{i,t})$. For $T_i$ evaluated steps and scenario set $S$, we use the following definitions. [evidence: B02, A01]

$$
R_i=\sum_{t=1}^{T_i}r_{i,t},\qquad J_i=|R_i/T_i|,\qquad J=\frac{1}{|S|}\sum_{i\in S}J_i.
$$

Higher total reward $R_i$ and lower normalized penalty per step $J$ are better. We report $\Delta J=J_{\mathrm{candidate}}-J_{\mathrm{reference}}$ and $100\Delta J/J_{\mathrm{reference}}$ for positive references. A negative change indicates improvement. Each scenario receives equal weight in the score. We have one recorded episode per configuration and scenario. A percentage computed from means can differ from the mean of individual percentages because the latter normalizes each change by a different baseline. We round only for display. Dollar amounts are sums across episodes. Weighted comfort is the summed productivity penalty in reward units. [evidence: B02, A01, A03]

### 3.2 Evaluation protocols

Each scenario pairs a building with a weather series. We write 1/Atlanta 2 for `building_train_1/atlanta_2`. One control step lasts five minutes. A monthly local comparison scores all 8,640 steps from the start of the episode. For the paired local experiments with trajectories, we matched timestamps and building occupancy counts at every scored step and recomputed rewards. For summary-only experiments, we checked the recorded scenarios, horizons and shared controls. Appendix B defines the panels used below. [evidence: A01, A03, T01, T03, T05]

Open-loop tests compare temperature predictions on common trajectories. Closed-loop tests allow each policy to change subsequent observations. We distinguish three short protocols from monthly evaluation. The short closed-loop test scores 1,440 steps per policy. The parameter screen scores 1,440 steps after 288 warm-up steps. The AHU scheduling sweep uses 2,880 steps. Appendix B distinguishes the pilot search from the final trainer. We report validation, gateway output and team-reported leaderboard scores separately. [evidence: T02, T03, T05, A05, M05, F02]

## 4 Research tracks

### 4.1 Heat-balance dispatch and diagnostics

**White-box baseline.** The controller by nmindui estimates a zone's current air temperature, slowly varying thermal mass and residual heat load from delayed observations and stored commands. It combines a building count with an assumed 70 W heat signature per person to infer departures. Once departure credits reach a zone's capacity, it can relax that zone's targets. Each AHU serves several variable air volume (VAV) terminals. A pressure and supply-temperature choice therefore affects multiple zones, and reheat at one terminal can set the pressure required from the shared pump. The original solver compares an off plan with a grid of pressure, temperature and recirculation settings, derives damper and coil demand, then sizes common pressure from the largest request. [evidence: B01, T01]

**Where the supervisory controller lost reward.** The team added a building-level network with 12 inputs and 16 hidden units. Every 30 minutes it adjusted the cooling and heating offsets, electricity weight and margin scale. We decomposed the loss of this supervisory variant on four 30-day scenarios. Table 1 partitions the penalty by reward component. The final column gives an overlapping time-based view. The evaluator assigns steps outside comfort hours to the morning window when scheduled opening falls within the lead-time limit, including periods when equipment remains off. [evidence: C01, T01]

**Table 1.** Supervisory controller on the diagnostic panel, 8,640 steps per scenario. Components and total are positive weighted episode penalties in reward units, lower is better. Morning is the percentage of total penalty in the preconditioning window. Rounding can affect row sums. [evidence: T01]

| Scenario | Comfort | Electricity | Gas | Carbon | Total | Morning (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/Atlanta 2 | 0.117 | 7.360 | 3.311 | 11.795 | 22.584 | 13.2 |
| 2/Denver 8 | 0.173 | 2.731 | 7.019 | 20.782 | 30.706 | 32.4 |
| 8/Fairbanks 8 | 1.315 | 5.395 | 42.070 | 128.145 | 176.924 | 33.5 |
| 4/Phoenix 8 | 0.039 | 4.542 | 1.091 | 4.091 | 9.763 | 15.5 |

In 8/Fairbanks 8, carbon contributed 128.145 of 176.924 penalty units (72.4%). Gas accounted for 126.896 of those carbon units. The morning window contributed 59.324 units (33.5%) across all components. The boiler also spent 979 steps in a high-temperature boost state. Gas cost and associated carbon during those steps represented 103.203 penalty units. This exposure includes necessary heating, so it cannot be treated as recoverable waste. In 4/Phoenix 8, electricity cost alone accounted for 46.5% of the penalty. [evidence: T01]

**From diagnosis to intervention.** The concentration of gas-related losses motivated a change to the two-hour 350 K boost. The team replaced the fixed duration with a water target calculated from supply temperature, coil demand and available pressure. The target rises immediately with demand and declines more slowly. The same package introduced time-dependent energy valuation, revised occupancy logic, adaptive starts and selective outdoor-air cooling. The monthly comparison reused the four supervisory records in Table 1. We therefore estimate the effect of this package as a whole. A subsequent pulse-width modulation (PWM) test compared continuous operation against a pulse followed by a coasting step, using the demand-reset package as its control. [evidence: T01, T02, C02, C03]

### 4.2 Residual thermal learning

**Predicting temperature before start-up.** On the early heat-balance controller, we fitted a multilayer perceptron (MLP) with two hidden layers of 24 and 12 units to the error of an unconditioned temperature forecast. An alternative RLS model updated zone response, envelope exchange, background load and occupancy-related terms. It used a forgetting factor of 0.998 and blended in the fitted coefficients over 144 updates. For the forecast comparison, the RLS observer followed the same physics trajectories as the MLP. For the control comparison, each model ran with its own actions. [evidence: T03]

Table 2 reports mean absolute error (MAE) pooled across eligible zone forecasts. The evaluation retained windows with the zone off and at most 3.25 hours to comfort start. The network corrected the physical prediction by at most 1 K. Even a substantial error reduction can affect scheduling only when the updated lead crosses the time remaining to the scheduled start. We tested this mechanism by recording both forecast checks and crossings. [evidence: T03]

**Table 2.** Open-loop MAE in K on the short panel, lower is better. Each scenario contributed 1,440 control steps. The reference is the early heat balance. Sample counts are pooled zone forecasts, with equal weight per forecast. [evidence: T03]

| Horizon (min) | Samples | Heat balance | RLS | Residual MLP |
| :--- | ---: | ---: | ---: | ---: |
| 15 | 13,398 | 0.01187 | 0.25813 | 0.00363 |
| 30 | 11,985 | 0.02275 | 0.31091 | 0.00323 |
| 60 | 8,883 | 0.04654 | 0.31491 | 0.00850 |

**Separating three residual targets.** A separate hybrid experiment added predicted heat in watts to the dispatch load. Its training pipeline used residual heat per floor area. The later heating experiment instead retrained a one-step temperature correction using the adaptive physics controller. This latter MLP had 14 inputs, hidden widths of 32 and 16, and one output. We selected epoch 26 of 30 using 2,430 Denver validation samples. The 6,699 training samples came from separate building and weather pairs. [evidence: V00, T03, A07, A09]

The retrained heating model adjusted only the lead calculation. It required a previous action, a positive wait no longer than the maximum lead plus 30 minutes, a predicted heating shortfall above 0.05 K and no cooling violation above 0.05 K. Collection used mean outdoor temperature at or below 5 °C, whereas deployment required 0 °C or colder. The policy multiplied the correction by 0.70 and clipped it to $\pm0.35$ K. The recorded counter measures numerical lead changes larger than $10^{-6}$ hours. The early forecast experiment counted threshold crossings instead. [evidence: T03, T04, A09]

**Residual reinforcement learning.** A PPO prototype placed a shared encoder over AHU observations. Each local output head combined the unit embedding with the mean embedding. A global head used mean and maximum pooling with building features. Four local outputs adjusted heating and cooling margins, off preference and comfort weight. Three global outputs adjusted boiler, preconditioning and pump settings. The trainer used a clipped policy objective. The archived actor file contains zero weights and biases in both output heads. Its embedded counterpart matches every array. This snapshot can reproduce the neutral residual path. It cannot establish the return of a learned nonzero policy. Appendix C separates parity and timing tests from control results. [evidence: T04, A08, S02]

### 4.3 Climate-aware HVAC scheduling

The adaptive physics controller used building-wide preconditioning and a shared pump optimizer. We compared its normal start rule with two policies that could start heating up to ten minutes earlier. The fixed rule advanced whenever eligible. The risk rule compared immediate heating with waiting one or two steps. It advanced only if the predicted shortfall after waiting reached 0.20 K and immediate action reduced that shortfall by at least 0.05 K. A second experiment reranked cooling commands with a four-step forecast. The joint schedule combined the risk rule and the cooling forecast. [evidence: T05, V08, V09]

We also varied the observer gain and the comfort margin during mild weather. An exponentially smoothed outdoor temperature separated cold and mild periods. One arm reduced the multiplier on estimated temperature noise from 0.75 to 0.40, narrowing the buffer inside the comfort limits. Another used a gain adaptation rate of 0.02 in mild periods. This second setting became the gain-only control for a four-parameter screen. The screen varied each setting separately and tested the selected combination on four other pairs. [evidence: V11, A05, T05]

### 4.4 Geometry-aware control and CMA-ES calibration

**Deployment path.** Figure 1 follows the selected controller from building metadata and sensor readings to equipment commands. The cloud-calibrated vector supplies fixed coefficients. The measurements, thermal state and inferred occupancy change throughout the episode. [evidence: F01, F03, M04, T06]

![Controller data flow from observations to equipment and feedback](../controller.svg)

**Figure 1.** Inference in the selected controller. The upper branch supplies fixed coefficients. Each five-minute update processes new observations, adjusts zone targets and coordinates air and water delivery. The next observation closes the loop. [evidence: T06, M04, F03]

At initialization, the controller associates zones and variable air volume (VAV) terminals with AHUs and reads equipment limits. At each five-minute step, it receives zone temperatures, outdoor conditions, schedule signals, water state and a building-level count when available. It returns a discrete vector of equipment commands and a continuous vector of setpoints. The latter controls supply temperature, static pressure, recirculation, dampers, reheat valves, water temperature and differential pressure. It clips native commands to their bounds and maps them into the action specification's normalized range. [evidence: B02, M04]

**Delay compensation.** The inherited resistance-capacitance observer tracks a fast air temperature, a slower thermal mass and a residual heat load for each zone. The team retained the command history and added envelope and operating-mode adjustments. Once two action records are available, the observer evaluates the older command against the newly available reading. The temperature innovation is the measured temperature minus that prediction, clipped to $\pm 3$ K before either load adaptation or occupancy inference. The controller updates its load estimate and uses the newest stored command to propagate the delayed reading forward for dispatch. This ordering prevents the observer from assigning the entire measured change to the most recent command. [evidence: B01, M04, A09]

**Heat transfer through walls.** The graph observer estimates how a changing temperature gradient alters the heat entering a zone. It identifies connected interiors on `zone_map`, associates components with zone identifiers and counts shared and exterior wall faces at an assumed spacing of 0.20 m. A missing map or an inconsistent component count gives zero geometric lengths. The model multiplies the estimated shared length between zones $z$ and $j$ and the exterior length of $z$ by separate conductances per metre. The resulting $G_{zj}$ and $G_{zo}$ have units of W/K. [evidence: T06, M04]

Let $d_z$ be the increment between the two stored room readings immediately preceding the current update. Let $d_{o,z}$ be the increment from the previous to the current outdoor input for zone $z$. For temperature innovation $\epsilon_z$ in K and sensitivity $s_z$ in K/W, the controller computes the following corrected signal in watts. [evidence: M04, A09]

$$
q_z = \frac{\epsilon_z}{\max(s_z,10^{-9})}
- \sum_j G_{zj}(d_j-d_z) - G_{zo}(d_{o,z}-d_z).
$$

If a neighboring zone warms faster than zone $z$, the corresponding positive heat-flow change reduces the residual available to explain an arrival. The correction feeds the occupancy detector after the underlying observer update. It leaves the original thermal innovation available to the load estimator. Wall lengths and conductances remain model estimates. [evidence: M04]

When the building count changes, the detector orients the signal by the sign of the change, divides by the inherited 70 W per person and removes common variation. It uses the uncorrected signal if the graph history is unavailable. A Bayesian update maintains zone count distributions and reconciles their expected totals with the building count. Under the selected strict rule, an additional departure assignment requires stable operating mode, no departure credit from the inherited test, limited dispersion, and a feasible integer allocation that accounts for the entire observed decrease. During departure periods a zone can be released through the inherited mask or sufficient accumulated departure credit. A high estimated probability of vacancy alone is insufficient. [evidence: M02, M04]

### 4.5 Dispatch and preconditioning

**Start time and comfort targets.** Before occupancy, the policy estimates the steps needed to reach both heating and cooling limits. It converts the larger estimate to hours and applies a fixed just-in-time (JIT) multiplier and a separate, adaptive lead scale. At an observed arrival, a large remaining violation raises the scale for future starts. A small error after preconditioning permits a reduction. The policy ramps targets toward the occupied band as the start approaches. Live limits, separate heating and cooling margins, estimated noise and verified departures determine the zone targets. Favorable outdoor conditions can justify precooling. [evidence: M04, T06]

**Evaluating an idle AHU.** For each group, the controller predicts where each zone would drift with zero forced air. In the heat-balance step below, $T_z$ is current temperature, $M_z$ is thermal mass temperature, $O_z$ is outdoor temperature, $Q_z$ is estimated load in W, $b_z$ and $u_z$ are mass and envelope conductances in W/K, and $g_z$ is the step gain in K/W. [evidence: T06]

$$
T_z^{\mathrm{off}}=\frac{T_z+g_z(Q_z+b_z M_z+u_z O_z)}{1+g_z(b_z+u_z)}.
$$

The idle cost weights each predicted excursion beyond its target, with an additional quadratic term for excursions above 5 K. Outside an active interval, a selective night ventilation check can replace the idle plan. During an active interval, a zero-cost idle plan can end the search early if there is no precooling opportunity. [evidence: T06]

**Searching active plans.** The controller estimates return temperature from the previous flow distribution. In unrestricted mode, it considers a grid of ten static pressures, eleven supply temperatures and eight recirculation fractions before clipping to equipment limits. Heating-only operation fixes the supply setpoint at its upper bound. For each candidate, the solver estimates available airflow and computes damper positions, coil demand and the remaining zone shortfalls. It refines the best coarse point with up to five values per free axis. A restricted search can revert to mixed operation when the predicted opposite-side violation is excessive. [evidence: T06]

The active cost combines electricity-weighted fan, chiller and pump demand, coil heat and weighted comfort loss, with a conditional credit for stored cooling. If the idle cost is no higher, the unit normally stays off. During occupancy, the solver can override that choice when the largest active-zone violation exceeds the calibrated threshold, the active plan reduces it by more than 0.08 K and its cost is below $1.35\max(C_{\mathrm{off}},1)$, where $C_{\mathrm{off}}$ is the idle cost. These are internal dispatch costs. The simulator evaluates the resulting commands using its own reward. [evidence: T06, B02]

**Closing the water loop.** The shared optimizer evaluates candidate differential pressures across all AHUs. At each pressure $p$, it calculates feasible valve fractions $v_z$ and delivered reheat. Its pump power estimate scales with $p^{3/2}\sum_z v_z$. The selected pressure trades pump power and heat delivery against unmet comfort demand. The boiler target follows coil requirements and available tank energy. The controller can use stored heat near the end of the day. It records delivered quantities for the next observer update. [evidence: T06, M04]

The selected configuration enables graph correction, Bayesian occupancy estimation with strict departure checks, precooling and common pump optimization. It retains building-wide JIT scheduling. Separate AHU start times, the empty-AHU gate, convex preheating, the optional tank-glide routine and the earlier occupancy-gating switch are disabled. The controller runs without residual networks or the PPO actor. If dispatch fails, the policy reuses the last action or a default. [evidence: M02, M04, T04, T06]

### 4.6 Offline parameter search

The first CMA-ES pilot used five coefficients of the early physics controller. The selected geometry-aware controller uses a separate full-covariance search over 20 parameters. For coordinate $k$, latent value $\zeta_k$ maps to a physical parameter with reference $a_k$ and bounds $\ell_k,u_k$. [evidence: T05, M03, F03]

$$
\theta_k = a_k + \tanh(\zeta_k)
\begin{cases}
u_k-a_k & \zeta_k\ge 0,\\
a_k-\ell_k & \zeta_k<0.
\end{cases}
$$

The zero vector recovers the reference even with asymmetric bounds. The trainer samples mirrored perturbations about a common mean. It ranks simulated candidates, then updates the mean, covariance matrix and step size [6]. The objective balances relative changes per scenario with the change in aggregate penalty and adds penalties for excessive regressions, extreme coordinates and fallback steps. At initialization the selected controller decodes the embedded vector once. Appendix A lists all 20 coordinates. Appendix B gives the trainer defaults and explains the limits of the checkpoint metadata. [evidence: F03, M05, T06, S02]

## 5 Results

### 5.1 From component losses to monthly reward

Table 3 compares changes within each panel. The demand-reset package reduced the mean penalty by 0.687% against the supervisory policy. Gas use in 8/Fairbanks 8 fell from 39,110 to 38,921 kWh. Counting the change in steps tagged as boiler boosts would overstate what we can infer because the evaluators also differed in how they identified boosts. [evidence: T01]

**Table 3.** Monthly local comparisons at 8,640 steps per policy and pair. Each row gives mean penalty per step $J$ and relative change from the reference. Lower is better. Reset denotes the demand-reset package and Cloud fit denotes the cloud-calibrated controller. Appendix B specifies each panel. [evidence: T01, T02, T03, T05, A03, A05, A06]

| Candidate | Reference | Panel | Ref. $J$ | Cand. $J$ | Change (%) |
| :--- | :--- | :--- | ---: | ---: | ---: |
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
| Pump and timing | Cloud fit | Calibration | 0.01115323 | 0.01114963 | −0.0323 |

Pulsing reduced simultaneous cooling and reheating in all four scenarios (Table 6). The overlap count fell from 872 to 631 steps. Weighted comfort loss fell by 0.04756 units, while electricity, gas and carbon penalties rose by 0.01096, 0.00791 and 0.03954. Total reward moved from −238.3290 to −238.3399. Lower overlap therefore proved an unreliable guide to total reward. [evidence: T02]

### 5.2 Predictive accuracy and switching decisions

At 30 minutes the MLP reduced MAE by 86% relative to the heat balance (Table 2). On the same three short scenarios, the mean closed-loop penalty moved from 0.01713292 to 0.01712086. Only five of 52 checks crossed a start threshold, all in Fairbanks. RLS increased the penalty to 0.01943125. Its largest control regression also occurred in Fairbanks (Table 7). The separate load residual reduced the monthly penalty by 0.210% on five pairs. It changed the heat demand presented to the solver, so its outcome answers a different question from the forecast experiment. [evidence: T03]

On the Denver validation set, the retrained heating MLP reduced one-step root mean squared error (RMSE) from 0.08958 K to 0.05998 K. Applying only the blend and clipping limits to those same samples gave 0.06346 K. This estimate uses the model-selection set and does not impose the colder deployment threshold. Across the two Fairbanks episodes, the estimated heating lead changed on 717 of 858 checks in 1/Fairbanks 1 and 498 of 858 in 8/Fairbanks 8. Still, all 17,280 paired step rewards agreed, with $J=0.03097913$ for each policy. This equality concerns reward. The logs do not establish that every actuator command was identical. The forecast and control experiments also used different climates. [evidence: T04, A07]

### 5.3 Negative results and design decisions

Table 4 summarizes why the team retained some controls despite promising intermediate metrics. The decisions apply to the evidence available for the selected controller. The PPO row concerns implementation only. The remaining rows report closed-loop penalty changes. [evidence: T01, T02, T03, T04, T05, A05, A07]

**Table 4.** Tests of proposed changes against their respective controls. Steps are per scenario. Negative percentages favor the candidate. The PPO entry gives the maximum absolute difference in normalized continuous actions. Appendix C gives the underlying diagnostics. [evidence: T01, T02, T03, T04, T05, A05, A07]

| Hypothesis | Reference | Panel, steps | Result | Interpretation and decision |
| :--- | :--- | :--- | :--- | :--- |
| Fit coefficients by RLS | Early physics | Short, 1,440 | +13.415% | Penalty rose in all three cases. Retain the physics update. |
| Correct forecasts by MLP | Early physics | Short, 1,440 | −0.070% | Only five checks crossed the threshold. Test the switching rule separately. |
| Retrain the heating MLP | Adaptive | Cold, 8,640 | 0% | All step rewards tied. Leave the correction out. |
| Add PPO residuals | Zero actor vs adaptive core | Denver and Singapore, 72 each | 0 | Parity verifies the wrapper. Require a nonzero actor trial. |
| Pulse and coast (PWM) | Demand reset | Diagnostic, 8,640 | +0.0046% | Less overlap left higher net loss. Keep continuous dispatch. |
| Schedule each air handler | Physics core | Timing, 2,880 | −0.215% | The two cold cases disagreed. Retain building-wide timing. |
| Recompute return air and cap flow | Early physics | Hot, 8,640 | +0.0116% | Delivered flow never hit the cap. Test higher loads first. |
| Tune five settings by CMA-ES | Early physics | Pilot, 8,640 | +0.0073% | Comfort loss rose. Keep the pilot separate from the final search. |
| Advance heating by default | Adaptive | Cold, 8,640 | +0.207% | Gas cost and comfort loss rose. Test a risk gate. |
| Reduce the noise margin | Adaptive | Seasonal, 8,640 | +0.206% | Comfort loss rose despite cheaper electricity. Retain the margin. |
| Combine heat and cooling rules | Adaptive | Mixed, 8,640 | −0.071% | Reported competition scores moved oppositely. Withhold a transfer claim. |
| Combine four screened changes | Gain only | Transfer, 8,640 | −0.568% | Phoenix determined the sign. Keep as a sensitivity test. |

**Start timing.** In 8/Fairbanks 8, advancing eligible heating by default increased weighted comfort loss by 1.319 units. Risk-based starts reduced it by 0.106 (Table 8). The risk test advanced on 15 of 29 eligible checks in 1/Fairbanks 1 and 21 of 23 in 8/Fairbanks 8. These counts refer to decisions, which can recur during a morning. Narrowing the mild-weather buffer saved USD 4.09 in electricity across four scenarios but added 0.800 units of weighted comfort loss. [evidence: T05]

**Combining rules.** On the mixed panel, risk-based heating alone reduced $J$ by 0.0246% and cooling lookahead by 0.0465%. Together they reduced it by 0.0711%. The team reported Kaggle scores of 0.00938 for the adaptive reference and 0.00939 for the joint schedule, in the opposite direction. Neither score has a receipt identifying the scored version and split. The local result is the only matched comparison here. [evidence: T05, V09]

### 5.4 Sensitivity to the climate mix

The uncalibrated wall-inference controller improved four of five months against the joint schedule (Table 9). Its 0.560% regression in 8/Fairbanks 8 outweighed those gains. Electricity and gas costs fell by USD 6.30 and USD 2.38 in total, while weighted comfort loss rose by 1.381 units. Excluding that one case changes the mean penalty increase of 0.196% into a decrease of 0.128%. The controllers also differ in scheduling, so this contrast cannot identify the contribution of the wall correction alone. [evidence: A06]

The screen selected a disturbance update rate of 0.70, a lead-time multiplier of 1.20, an electricity cost multiplier of 1.15 and a comfort weight multiplier of 0.80. These settings affect internal decisions. The evaluator retains the same reward weights. Table 9 reports the joint effect. The mean fell by 0.00007898 per step (0.568%). The largest relative reduction occurred in Phoenix, where the seventeenth 288-step block accounted for 66.84% of the month's net reward gain. Omitting Phoenix changed the aggregate result to a 0.0065% increase. [evidence: A05]

Across these four episodes, electricity expenditure fell by USD 44.47 and gas expenditure rose by USD 2.23. Weighted comfort and energy penalties fell by 1.890 and 0.844 reward units, respectively, while the weighted carbon penalty rose by 0.005. In Fairbanks, the controller classified 6,098 steps as cold. During that month the weighted comfort penalty increased from 7.033 to 7.746 despite lower electricity expenditure. This trade-off is specific to the bundle and the observed month. [evidence: A05]

Figure 2 shows why the Phoenix case matters. On day 17 the four-setting bundle gained 1.843 reward units out of a net 2.757 for the episode. The jump identifies a specific interval to investigate, although the experiment cannot attribute it to one of the four parameters. [evidence: A05, A10]

![Cumulative reward gain in Phoenix, with the largest increase on day 17](../phoenix.svg)

**Figure 2.** Cumulative reward difference for the four-setting bundle minus gain only on 7/Phoenix 3. Each day contains 288 consecutive steps from the episode start. Positive values favor the bundle. [evidence: A10]

### 5.5 Performance of the selected controller

For the full-month evaluation, the pump and timing extension added a second shared-pump optimization pass and enabled separate JIT scheduling in buildings with at least eight AHUs. Both policies used the cloud-calibrated vector. As Table 10 shows, the extension lowered $J_i$ in two cases. The reduction on 2/Denver 8 was large enough to lower $J$ by 0.0323%. Without that case, the extension raised $J$ by 0.0338%. The mean of the eight scenario percentages was −0.1839%. The additional configuration with convex preheating in the archive matched the extension on all eight stored penalties. [evidence: A03]

**Gateway and leaderboard.** The cloud-calibrated notebook recorded $R_i=-22.20701$ on 1/Atlanta 2 over 8,641 gateway steps. This single preview has a different length from the local episodes. The team reports leaderboard scores of 0.00934 for the selected cloud-calibrated controller and 0.00931 for the locally calibrated controller. No submission receipt links either value to a scored notebook version and public or private split. We cannot verify their ordering. [evidence: F01, F02, A02, F03]

## 6 Discussion and limitations

In the retrained MLP experiment, the corrected temperature enters a lead-time calculation. A continuous change in lead time can leave the next five-minute switching decision unchanged. This is one possible explanation for the identical rewards. Establishing the pathway would require command traces around the switching threshold. A comparable test of the graph mechanism would hold scheduling and calibration fixed while switching only the heat-flow correction on and off. [evidence: A07, T04, A06]

The monthly comparisons expose a second source of uncertainty. A high-penalty month can dominate the difference between two means. The four-setting result depends heavily on Phoenix, and the pump and timing comparison depends on Denver. Omitting a case measures sensitivity to the scenario mix. We retain every case in the reported estimates. [evidence: A03, A05]

The available evidence does not isolate the gain from CMA-ES relative to an untuned wall-inference controller under the same evaluation run. The archive contains a separate wall-inference benchmark and a comparison of the cloud-calibrated configuration against later variants. Matching scenario names alone cannot rule out differences in simulator initialization. Reuse of validation pairs, overlap between panels, and one trajectory per condition also limit inference. The reported differences describe this simulation archive. They provide neither uncertainty estimates across seeds nor evidence of savings in occupied buildings. [evidence: A01, A03, A04, A06]

## 7 Conclusion

**CMA-ES-Calibrated Geometry-Aware Heat-Balance Control** uses estimated wall heat flow to interpret occupancy changes, adapts its thermal state online and holds its calibrated parameters fixed. The experiments show why we evaluated the complete control loop. A large reduction in forecast error changed few start decisions, and less simultaneous cooling and reheating coincided with a small increase in total penalty. The demand-reset package reduced the penalty by 0.687% on four local months. The pump and timing extension reduced it by 0.0323% on eight months relative to the selected controller, with the gain concentrated in Denver. A matched comparison of the selected vector and its zero-vector reference across new buildings and repeated seeds would test the value of calibration directly. [evidence: F01, M04, T01, T02, T03, A03]

## Acknowledgments

We thank nmindui for the public heat-balance controller, the competition organizers for the Starter Kit and Google for sbsim. The project team developed the controller extensions, calibration code and local evaluations. AI assistance supported the evidence audit, manuscript drafting and formatting. [evidence: B01, B02, F01]

## References

[1] Judah Goldfeder, Victoria Dean, Zixin Jiang, Xuezheng Wang, Bing Dong, Hod Lipson and John Sipple. [The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability](https://arxiv.org/abs/2410.03756). arXiv:2410.03756, 2024.

[2] Jan Drgona, Aaron R. Tuor, Vikas Chandan and Draguna L. Vrabie. [Physics-constrained Deep Learning of Multi-zone Building Thermal Dynamics](https://arxiv.org/abs/2011.05987). arXiv:2011.05987, 2020.

[3] Ankit Goel, Adam L. Bruce and Dennis S. Bernstein. [Recursive Least Squares with Variable-Direction Forgetting – Compensating for the loss of persistency](https://arxiv.org/abs/2003.03523). arXiv:2003.03523, 2020.

[4] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv:1707.06347, 2017.

[5] Manzil Zaheer, Satwik Kottur, Siamak Ravanbakhsh, Barnabas Poczos, Ruslan Salakhutdinov and Alexander Smola. [Deep Sets](https://arxiv.org/abs/1703.06114). arXiv:1703.06114, 2017.

[6] Nikolaus Hansen. [The CMA Evolution Strategy: A Tutorial](https://arxiv.org/abs/1604.00772). arXiv:1604.00772, 2016, revised 2023.

## Appendix A. Controller configuration and parameter provenance

The selected artifact is notebook ver 9 (V8-Cloud), `new-version-9.ipynb`. Its four code cells match `kaggle_submission_v8_cloud.ipynb`. Each embedded latent coordinate matches `best_v8_params_kaggle.npz`. The locally calibrated notebook `kaggle_submission_v8.ipynb` instead matches `best_v8_params.npz`. Table 5 decodes both vectors with the same piecewise mapping. [evidence: F01, F03, A02, T06]

**Table 5.** Fixed inference parameters from the notebook specifications and checkpoint vectors. Anchor denotes zero latent input. Cloud and Local denote cloud-calibrated and locally calibrated values. Unit 1 denotes a dimensionless quantity. Temperature differences and absolute temperature use K. The start offset is in five-minute steps. [evidence: F03, T06]

| Group | Coordinate | Unit | Anchor | Cloud | Local |
| :--- | :--- | :--- | ---: | ---: | ---: |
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

The observer coordinates govern thermal memory, load updates and wall coupling. Comfort coefficients set margins, occupied weights and the threshold for overriding the idle plan. Occupancy and precooling settings affect release tests and the value of cooling in advance. Plant settings determine timing, pump pressure and the minimum water target. The controller inherits the 70 W signature per occupant and uses a geometric heuristic of 0.20 m per wall face. Neither quantity was tuned. [evidence: T06, M04]

Both checkpoints record generation 10. Their stored validation means are 0.01187085 and 0.01187567 penalty units per step, respectively. Their actual validation windows and generation histories remain unknown. The Cloud checkpoint's stored mean also differs slightly from the separate ten-day screen's Cloud value of 0.01187049. We keep the records distinct. [evidence: F03, A04]

## Appendix B. Evaluation and reproduction

**Diagnostics and timing.** Diagnostic uses the four pairs in Table 1. The supervisor is the building-level controller. Its demand-reset successor serves as the continuous control for pulsed dispatch. Both comparisons reuse summary records. Timing uses 2/Denver 8, 8/Fairbanks 8, 8/Phoenix 4 and 1/Fairbanks 1 for ten days each. [evidence: T01, T02]

**Residual prediction.** Short uses the three five-day cases in Table 7. The early forecast network trained on 2/Fairbanks 2, 4/Singapore 3 and 5/Denver 3. We used the first 1,440 steps of the reference trajectories. The later heating network used two hyperbolic tangent layers, AdamW with Huber loss and training seed 42. We collected seven days (2,016 steps) per pair on 2/Fairbanks 2 and 7/Atlanta 8 for training and 4/Denver 2 for validation. Its two monthly Cold cases were 1/Fairbanks 1 and 8/Fairbanks 8. Adaptive denotes the unchanged physics controller used to collect the later data. [evidence: T03, T04, A07]

**Early physics and tuning.** Hot comprises 8/Phoenix 4 and 8/Singapore 7. Pilot adds 8/Fairbanks 8. Load adds 8/Atlanta 1 and 8/Denver 6 to Pilot. These three monthly comparisons use the early physics reference. The five-parameter pilot ran 12 trials using pycma 4.6.0 and seed 42 on 864-step windows for 1/Fairbanks 1, 1/Phoenix 5 and 7/Singapore 6. The Pilot evaluation uses different pairs. [evidence: T03, T05]

**Scheduling and parameter selection.** Seasonal adds 8/Atlanta 1 to Pilot. Mixed adds 4/Denver 2 to Seasonal. The gain-only adjustment applies to mild conditions using a 24-hour outdoor filter, a $-16$ °C threshold and 4 K hysteresis. The screen compared this control and eight single changes on Seasonal (36 runs). Each used 288 warm-up and 1,440 scored steps. Seed 42 selected windows beginning at 06:00 on 11 February in Atlanta, 7 June in Phoenix, 15 October in Singapore and 23 November in Fairbanks, all in 2023. For each parameter we selected the direction with the lowest mean scenario percentage if it was negative and improved at least two cases. Transfer uses the four bundle rows in Table 9. These pairs were held out only from this screen. [evidence: A05, T05]

**Search defaults.** The trainer uses 7/Fairbanks 7, 1/Denver 7, 7/Phoenix 3 and 8/Atlanta 1 for optimization. Buildings 1, 7 and 8 recur in Table 10 with different weather identifiers. The default seed is 2026, the initial step size is 0.35 and the budget is 60 generations. Each generation evaluates six mirrored pairs on slices of 1,440, 1,584 or 1,728 steps. Starts rotate among early, middle and late parts of the available month. The zero vector supplies reference penalties. The trainer checks the search mean every five generations. [evidence: M05]

For fractional changes $h_i=(J_i-J_i^0)/J_i^0$ from positive reference penalties $J_i^0$, write $h=(J-J^0)/J^0$, $\bar h$ for the mean of $h_i$, $[x]_+=\max(0,x)$ and $n_g$ for the number of guarded steps. The trainer minimizes the following default objective. [evidence: M05]

$$
L=\tfrac12(\bar h+h)+2.5\sum_i[h_i-0.002]_+
+0.0005\sum_k[|\zeta_k|-1.5]_+^2+10n_g.
$$

A new validation mean vector must improve the stored loss by more than $10^{-7}$ with zero guarded steps to replace the checkpoint. The loss includes penalties and therefore has a different interpretation from $J$. The default validation rollouts use 2,880 steps on each of the eight Calibration pairs in Table 10. The monthly comparison uses the same pairs and a separate evaluator. It resets each episode and seeds convection and occupancy from scenario settings. The occupancy normalization constant is 125. We cannot reconstruct the complete simulator seed manifest, software environment or actual optimization histories. Matching timestamps and counts cannot establish identical zone-level occupancy. [evidence: M05, A03, A07]

## Appendix C. Additional results and ablations

**Equipment overlap.** Table 6 counts each affected step once even when multiple AHUs cool and reheat simultaneously. The diagnostic loss estimate fell from 5.949 to 3.651 reward units. Adding it to the reward decomposition would double count part of the same energy use. [evidence: T02]

**Table 6.** Continuous demand reset (A) versus pulsed operation (B), 8,640 steps each. Lower overlap counts and estimated overlap losses are preferable. Higher episode reward $R_i$ is better. [evidence: T02]

| Scenario | Steps A | Steps B | Loss A | Loss B | $R_i$ A | $R_i$ B |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/Atlanta 2 | 111 | 78 | 0.673 | 0.529 | −22.2341 | −22.2583 |
| 2/Denver 8 | 481 | 387 | 2.274 | 1.754 | −30.4374 | −30.4877 |
| 8/Fairbanks 8 | 53 | 17 | 2.822 | 1.206 | −175.9338 | −175.7964 |
| 4/Phoenix 8 | 227 | 149 | 0.181 | 0.162 | −9.7236 | −9.7975 |

**Forecast checks.** Table 7 distinguishes the original controller from applying the new lead calculation with an uncorrected physical forecast. Relative to the original, the lead calculation alone raised $J$ by 0.0846%. Only Fairbanks recorded crossings between the corrected and uncorrected lead tests. [evidence: T03]

**Table 7.** Five-day control penalty $J_i$ per step, lower is better. Lead only uses the physics forecast. Crossings count changes to the start decision among MLP checks. [evidence: T03]

| Scenario | Physics | RLS | Lead only | MLP | Crossings |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1/Fairbanks 1 | 0.03987034 | 0.04638425 | 0.03991384 | 0.03983418 | 5/22 |
| 1/Singapore 8 | 0.00734482 | 0.00741974 | 0.00734482 | 0.00734482 | 0/15 |
| 8/Denver 6 | 0.00418359 | 0.00448975 | 0.00418359 | 0.00418359 | 0/15 |

**PPO engineering tests.** Over 72 iterations each in 2/Denver 8 and 5/Singapore 4, the largest recorded difference in continuous actions between the zero actor and the physics core was zero. With synthetic weights the maximum Torch versus NumPy discrepancy was $1.49\times10^{-7}$. A separate Denver test used eight warm-up iterations, a reset and 288 iterations with copied observations and clock updates. It reported 1.3394 ms per iteration with synthetic weights. Hardware was unspecified. These tests document numerical agreement and a test-specific execution time. They supply no policy return or deployment latency for the selected controller. [evidence: T04]

**Timing and airflow.** A separate JIT rule lets each AHU engage when its own zones require preconditioning. Compared with the building-wide rule, the ten-day sweep reported changes of −0.466% in 2/Denver 8, +0.172% in 8/Fairbanks 8, +0.000% in 8/Phoenix 4 and −0.389% in 1/Fairbanks 1 for this scheduling variant. The exact sweep settings are unavailable. The airflow experiment recomputed return air for each plan and imposed a 20 m³/s AHU cap. Neither hot-climate trajectory recorded delivered flow at the cap. The test cannot separate the effects of the two changes. [evidence: T02, T05]

**Climate trade-offs.** Table 8 compares scheduling and margin changes against the adaptive policy. Table 9 uses different references for the wall-inference and four-setting comparisons. Expenditures are differences in the summed electricity and natural gas bills. Comfort is the change in the weighted productivity penalty. [evidence: T05, A05, A06]

**Table 8.** Monthly results against adaptive physics, 8,640 steps per arm. Fixed and Risk advance heating, Margin narrows the comfort buffer and Joint adds risk-based heat and cooling lookahead. Lower $J_i$ and negative changes are better. The last three columns give electricity and gas changes in USD and comfort changes in reward units. [evidence: T05]

| Arm | Pair | Ref. $J_i$ | Arm $J_i$ | % | Elec. | Gas | Comfort |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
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

**Table 9.** Monthly results over 8,640 steps. Wall compares wall inference against the joint schedule. Bundle compares four settings against gain only. Lower $J_i$ and negative changes are better. The final three columns use the same units and signs as Table 8. [evidence: A05, A06]

| Arm | Pair | Ref. $J_i$ | Arm $J_i$ | % | Elec. | Gas | Comfort |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wall | 4/Denver 2 | 0.00450482 | 0.00450458 | −0.005 | −0.33 | −0.74 | +0.077 |
| Wall | 8/Atlanta 1 | 0.00390351 | 0.00389567 | −0.201 | −0.38 | −0.33 | +0.002 |
| Wall | 8/Fairbanks 8 | 0.02018150 | 0.02029455 | +0.560 | +2.21 | −1.31 | +1.143 |
| Wall | 8/Phoenix 4 | 0.00914358 | 0.00912713 | −0.180 | −4.75 | 0.00 | +0.074 |
| Wall | 8/Singapore 7 | 0.00517726 | 0.00517278 | −0.087 | −3.05 | 0.00 | +0.085 |
| Bundle | 1/Fairbanks 1 | 0.04179024 | 0.04186351 | +0.175 | −17.32 | +2.22 | +0.714 |
| Bundle | 2/Atlanta 3 | 0.00267282 | 0.00264400 | −1.078 | −8.97 | +0.02 | −0.113 |
| Bundle | 7/Phoenix 3 | 0.00566831 | 0.00534918 | −5.630 | −14.61 | 0.00 | −2.254 |
| Bundle | 7/Singapore 6 | 0.00543975 | 0.00539852 | −0.758 | −3.57 | 0.00 | −0.237 |

**Short option screen.** The ten-day option screen used an ensemble parameter vector as its reference ($J=0.01187936$). Over the same eight pairs as Table 10, the two-pass pump configuration recorded 0.01186460, selective per-AHU JIT recorded 0.01188849 and the single-person release variant recorded 0.01200885. The latter two increased the penalty. These 2,880-step comparisons used a different parameter vector from the monthly cloud-calibrated experiment. [evidence: A04]

**Table 10.** Monthly local penalty $J_i$ per step for the cloud-calibrated controller and the pump and timing extension. Both use the same calibration. Lower values and negative changes favor the extension. Each row covers 8,640 steps per policy. [evidence: A03]

| Pair | Cloud fit | Pump and timing | Change (%) |
| :--- | ---: | ---: | ---: |
| 1/Atlanta 2 | 0.00256997 | 0.00256995 | −0.0009 |
| 1/Fairbanks 1 | 0.04179286 | 0.04180860 | +0.0377 |
| 2/Denver 8 | 0.00353974 | 0.00348200 | −1.6313 |
| 4/Phoenix 8 | 0.00112553 | 0.00112579 | +0.0228 |
| 5/Singapore 4 | 0.00525321 | 0.00525322 | +0.0002 |
| 7/Atlanta 8 | 0.00573016 | 0.00573057 | +0.0072 |
| 8/Fairbanks 8 | 0.02017898 | 0.02018643 | +0.0369 |
| 8/Phoenix 4 | 0.00903541 | 0.00904049 | +0.0563 |

**Additional monthly contrasts.** Table 11 separates the three changes applied to the early physics controller from the three interventions on the adaptive controller. The pilot reduced the penalty in Fairbanks, but its Phoenix regression alone exceeded the Fairbanks improvement in absolute penalty per step. The airflow change increased the electricity bill by USD 0.30 across the two hot cases. [evidence: T03, T05]

**Table 11.** Monthly penalty and component changes over 8,640 steps per arm. Load, Flow and Pilot compare the heat residual, revised airflow and five-parameter search with early physics. Gain, Risk and Cooling compare gain adjustment, early heating and cooling lookahead with adaptive physics. Lower is better. Electricity and gas changes are in USD and comfort changes are in weighted reward units. The 8/Fairbanks 8 Risk case also appears in Table 8. [evidence: T03, T05]

| Arm | Pair | Ref. $J_i$ | Arm $J_i$ | % | Elec. | Gas | Comfort |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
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

## Appendix D. Artifact and experiment provenance

**Software and credit.** The [competition rules](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview), organizers' [Starter Kit](https://github.com/smart-buildings-2026/starter-kit) and Google's [sbsim](https://github.com/google/sbsim) define the task and simulation. The public Kaggle notebook by nmindui, *Smart Buildings: Heat-Balance Dispatch + Thermal Occupancy Sensing*, contains `HeatBalanceDispatchPolicy`. The supplied copy has SHA-256 prefix `a8d4edde013a51a1`. The team adapted the observer and dispatch code and implemented the training and evaluation procedures. The project explicitly names PPO, Deep Sets and CMA-ES. We added the benchmark, thermal-modeling and RLS papers as background. Algorithm citations identify methods without assuming which papers individual developers read. [evidence: S02, B01, B02]

**Controller archive.** In the [controller repository snapshot](https://github.com/Lhc2707/INT3405E2_24/tree/fe2f8c35f3acf8eb90dc1ba9bd1158ef43fb586b/starter-kit) (`cuong`, `fe2f8c35`), inspect `loss_diagnosis_report.json` and its text summary, then `v2_evaluation_report.json` and `v3_evaluation_report.json` for Table 1, Table 3 and Table 6. The timing result is step 2B of `v6_ablation_report.txt`, row `V6_B3_PAHU` against `V4_CORE`. The PPO test uses `my_policy_v5.py`, `train_v5_ppo.py`, `best_v5_weights.npz` and `v5_unit_and_resource_report.json`. Both output heads are zero in the checkpoint and embedded notebook. [evidence: T01, T02, T04]

**Calibration records.** Use `train_v8_cmaes.py` for the objective and `eval_v8_5.py` for the evaluation registry. For Table 10 group `v8_5_full8640_8640.json` by scenario and compare `V8_CLOUD` with `V85_CORE` using `kaggle_per_step`, a local metric. The option screen is `v8_5_ablation_2880.json`. The selected notebook hash begins `2bd1441109c31e33`. Its final output contains the gateway reward. The team's internal summary (Sections 3.6–3.7) and `report_harness/submissions.csv` document the reported scores and missing receipt fields. [evidence: A02, A03, A04, F02]

**Forecast and control logs.** In the [evaluation repository snapshot](https://github.com/Lhc2707/INT3405E2_24/tree/e8e0aad1082061cc7cffcf961f80ec61d927c2ef/starter-kit) (`viet`, `e8e0aad1`), the local `results/v3-residual-mlp` directory contains the test arrays, model, forecast scripts and comparison for Table 2 and Table 7. Use `v3-baseline`, `v3-rls-5d-baseline` and `v3-rls-5d` for the controls and RLS. The load experiment uses `hybrid-dispatch-30d`. We exclude an older saved hybrid run whose settings could not be identified. [evidence: T03]

**Paired monthly records.** Within `smart_buildings/results`, inspect `comparison.json` in `airflow_ab`, `cma_es`, `v6_mlp_fairbanks`, `v6_early_heat_ab`, `v6_climate_params_ab` and `v6_combined_climate_ab`. Heating-model diagnostics use `training.json` and saved physics trajectories from `notebook_v6_vs_v3` and `v6_recovery_ab`. The `v8_vs_v6_combined` directory refers to notebook ver 8 (V7-GraphExact). The four-setting test uses `v6_parameter_screen/holdout`. Sum `agent_reward` from each `reward_components.csv` and match rows by time and total occupancy. [evidence: T05, A05, A06, A07]

The local experiment directories are excluded from Git. The project archive provides `report_harness/audit.py` and `audit_tracks.py` with an inventory and episode totals. Full verification requires the original local files, supplied notebooks, internal report and both repository snapshots. The exported totals support aggregate comparisons. Daily concentration and reward equality require step records. [evidence: A01, T03, T05]
