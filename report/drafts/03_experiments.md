## 4 Experimental setup

### 4.1 Reward and aggregation

The competition weights normalized productivity shortfall, energy cost and carbon emissions by 0.6, 0.2 and 0.2 [1, 2]. Writing all three as nonnegative penalties $p_{i,t},c_{i,t},e_{i,t}$ for scenario $i$ at step $t$, reward is $r_{i,t}=-(0.6p_{i,t}+0.2c_{i,t}+0.2e_{i,t})$. For $T_i$ evaluated steps and scenario set $S$, we compute [evidence: B02, A01]

$$
R_i=\sum_{t=1}^{T_i}r_{i,t},\qquad J_i=|R_i/T_i|,\qquad J=\frac{1}{|S|}\sum_{i\in S}J_i.
$$

Higher total reward $R_i$ and lower normalized penalty per step $J$ are better. We report $\Delta J=J_{\mathrm{candidate}}-J_{\mathrm{reference}}$ and $100\Delta J/J_{\mathrm{reference}}$ for positive references. A negative change indicates improvement. Each scenario receives equal weight. A percentage computed from means can differ from the mean of individual percentages because the latter normalizes each change by a different baseline. We round only for display. Dollar amounts are sums across episodes. Weighted comfort is the summed productivity penalty in reward units. [evidence: B02, A01, A03]

### 4.2 Comparison design

Each local monthly episode contains 8,640 scored steps of 300 seconds, including the first step. We abbreviate `building_train_1/atlanta_2` as 1/Atlanta 2 and use the same convention throughout. For the experiments on the viet branch [6], we paired the saved trajectories by scenario, checked every timestamp and building occupancy count, and recomputed reward from the step logs. The Cloud benchmark [5] retains per-scenario summaries. We checked scenario identifiers and episode lengths there. Its evaluator resets the environment and seeds convection and occupancy from scenario settings, but the summaries do not permit an independent check of the trajectories. Each comparison uses one recorded episode per configuration and scenario. [evidence: A01, A03, A05, A06, A07]

**Prediction and control.** V6 here denotes the controller from notebook ver 6, whose base class is the project's V4 policy [6]. A residual MLP with layer widths 14, 32, 16 and 1 predicts one-step temperature error. Data collection used seven days (2,016 steps) per scenario. Training used 2/Fairbanks 2 and 7/Atlanta 8, with 6,699 eligible zone-step samples in total. Model selection used 2,430 samples from 4/Denver 2. We report root mean squared error (RMSE) in kelvin on that validation set. In control, the policy scales the prediction by 0.70, clips it to $\pm0.35$ K and adjusts the heating lead calculation during eligible preconditioning periods. The monthly comparison uses unmodified V6 on 1/Fairbanks 1 and 8/Fairbanks 8 as the reference. [evidence: A07, V07]

**Controller packages.** A separate comparison uses V6 combined, which adds risk-triggered heating up to ten minutes early and a twenty-minute cooling lookahead [6]. Its opponent is notebook ver 8 (V7-GraphExact). Table 1 compares complete policies. They differ in scheduling as well as occupancy estimation, so this comparison cannot isolate wall correction. [evidence: V09, A06]

**Parameter screening.** The V6 gain-only reference sets the gain adaptation rate to 0.02 during mild conditions. We screened two values for each of four additional parameters, one at a time, plus the reference on four building 8 windows (Atlanta 1, Phoenix 4, Singapore 7 and Fairbanks 8). Each of 36 runs used 288 warm-up steps and 1,440 scored steps. A direction qualified if it reduced the mean scenario percentage and improved at least two climates. We combined the best qualifying direction for each parameter and tested the bundle on four different pairs (Table 2). This separation applies only to this screen [6]. [evidence: V12, A05]

**Calibration and local evaluation.** The V8 trainer defaults to four training pairs and eight distinct validation pairs with some buildings shared across sets. Its mean-vector validation uses 2,880 steps per pair. The eight pairs in Table 3 coincide with the default validation set [5]. We treat the separate 2,880-step option screen and 8,640-step benchmark on these pairs as development results. Only the latter compares V8.5-Core against V8-Cloud over a full month. The gateway preview and the competition leaderboard have separate evidence requirements. [evidence: M03, M05, F03, A03, A04]

## 5 Results

### 5.1 Prediction accuracy and monthly control

In the Denver validation records [6], the MLP reduced one-step RMSE from 0.08958 K to 0.05998 K. Applying the inference limits gave 0.06346 K. Across the two Fairbanks episodes, the estimated heating lead changed on 1,215 of 1,716 recorded MLP evaluations. Still, all 17,280 paired step rewards agreed, with $J=0.03097913$ for each policy. This equality concerns reward. The logs do not establish that every actuator command was identical. The forecast and control experiments also used different climates. [evidence: A01, A07]

Table 1 shows that GraphExact lowered the penalty in four of five scenarios relative to V6 combined. Its increase on 8/Fairbanks 8 outweighed the other reductions. Across the five months, electricity expenditure fell by USD 6.30 and gas expenditure by USD 2.38, while the weighted comfort penalty rose by 1.381 reward units. The resulting mean penalty increased by 0.196%. [evidence: A06]

**Table 1.** Monthly local comparison of notebook ver 8 (GraphExact) against V6 combined [6]. Each row covers 8,640 steps per policy. Lower penalty per step and negative relative changes favor GraphExact. [evidence: A06]

| Scenario | V6 combined | GraphExact | Change (%) |
|:---|---:|---:|---:|
| 4/Denver 2 | 0.00450482 | 0.00450458 | −0.005 |
| 8/Atlanta 1 | 0.00390351 | 0.00389567 | −0.201 |
| 8/Fairbanks 8 | 0.02018150 | 0.02029455 | +0.560 |
| 8/Phoenix 4 | 0.00914358 | 0.00912713 | −0.180 |
| 8/Singapore 7 | 0.00517726 | 0.00517278 | −0.087 |
| Mean | 0.00858213 | 0.00859894 | +0.196 |

### 5.2 A four-parameter change on V6

The screen selected a disturbance update rate of 0.70, a lead-time multiplier of 1.20, an electricity cost multiplier of 1.15 and a comfort weight multiplier of 0.80. These settings affect internal decisions. The evaluator retains the same reward weights. Table 2 reports the joint effect. The mean fell by 0.00007898 per step (0.568%). The largest relative reduction occurred in Phoenix, where the seventeenth 288-step block accounted for 66.84% of the month's net reward gain. Omitting Phoenix changed the aggregate result to a 0.0065% increase. [evidence: A05]

**Table 2.** V6 parameter bundle against gain only on the four local pairs excluded from screening [6]. Each policy ran for 8,640 scored steps per pair. Lower penalty per step and negative changes favor the bundle. [evidence: A05]

| Scenario | Gain only | Bundle | Change (%) |
|:---|---:|---:|---:|
| 1/Fairbanks 1 | 0.04179024 | 0.04186351 | +0.175 |
| 2/Atlanta 3 | 0.00267282 | 0.00264400 | −1.078 |
| 7/Phoenix 3 | 0.00566831 | 0.00534918 | −5.630 |
| 7/Singapore 6 | 0.00543975 | 0.00539852 | −0.758 |
| Mean | 0.01389278 | 0.01381380 | −0.568 |

Across these four episodes, electricity expenditure fell by USD 44.47 and gas expenditure rose by USD 2.23. Weighted comfort and energy penalties fell by 1.890 and 0.844 reward units, respectively, while the weighted carbon penalty rose by 0.005. In Fairbanks, the controller classified 6,098 steps as cold. During that month the weighted comfort penalty increased from 7.033 to 7.746 despite lower electricity expenditure. This trade-off is specific to the bundle and the observed month. [evidence: A05]

### 5.3 The selected Cloud controller and dispatch extensions

The ten-day option screen used a V8 ensemble as its reference ($J=0.01187936$). Over the same eight pairs as Table 3, the two-pass pump configuration recorded 0.01186460, selective per-AHU JIT recorded 0.01188849 and the single-person release variant recorded 0.01200885 [5]. The latter two increased the penalty. These 2,880-step comparisons used a different parameter vector from the monthly Cloud experiment. [evidence: A04]

For the full-month evaluation, V8.5-Core added a second shared-pump optimization pass and enabled separate JIT scheduling in buildings with at least eight AHUs. Both policies used the Cloud vector. As Table 3 shows, Core lowered $J_i$ in two cases. The reduction on 2/Denver 8 was large enough to lower $J$ by 0.0323%. Without that case, Core raised $J$ by 0.0338%. The mean of the eight scenario percentages was −0.1839%. The additional configuration labeled Convex in the archive matched Core on all eight stored penalties. [evidence: A03, C07]

**Table 3.** V8.5-Core against notebook ver 9 (V8-Cloud) on the eight local validation pairs [5]. Each policy ran for 8,640 steps per pair. Lower penalty per step and negative changes favor Core. Percentages use unrounded JSON rows. [evidence: A03]

| Scenario | V8-Cloud | V8.5-Core | Change (%) |
|:---|---:|---:|---:|
| 1/Atlanta 2 | 0.00256997 | 0.00256995 | −0.0009 |
| 1/Fairbanks 1 | 0.04179286 | 0.04180860 | +0.0377 |
| 2/Denver 8 | 0.00353974 | 0.00348200 | −1.6313 |
| 4/Phoenix 8 | 0.00112553 | 0.00112579 | +0.0228 |
| 5/Singapore 4 | 0.00525321 | 0.00525322 | +0.0002 |
| 7/Atlanta 8 | 0.00573016 | 0.00573057 | +0.0072 |
| 8/Fairbanks 8 | 0.02017898 | 0.02018643 | +0.0369 |
| 8/Phoenix 4 | 0.00903541 | 0.00904049 | +0.0563 |
| Mean | 0.01115323 | 0.01114963 | −0.0323 |

### 5.4 Gateway preview and leaderboard status

**Gateway preview.** The saved output of notebook ver 9 (V8-Cloud) records $R_i=-22.20701$ for 1/Atlanta 2 over 8,641 steps. This single preview includes a different observed step count from the local benchmark. We keep its total reward separate from the monthly means. [evidence: A02, F02]

**Kaggle leaderboard.** The team reports 0.00934 for V8-Cloud and 0.00931 for V8-Local [10]. Neither value has a submission record linking a scored notebook version to a public or private split. We therefore treat both as unverified and draw no conclusion about their ordering on unseen buildings. [evidence: F02, A02]
