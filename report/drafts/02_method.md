## 3 Method

### 3.1 From sensors to actions

The selected artifact is **notebook ver 9 (V8-Cloud)**, distributed as `new-version-9.ipynb`. The inference server creates `SubmissionPolicy` with building metadata and the action specification. Its constructor calls `BreakthroughV8Policy` with no external parameter override [5]. The four code cells match the archived Cloud notebook. They contain the V4 heat-balance controller, the V7 graph extension, the V8 parameter decoder and policy, and the server wrapper, respectively. Appendix A distinguishes the other version labels. [evidence: F01, A02, F03, M04]

At initialization, the controller associates zones and variable air volume (VAV) terminals with AHUs and reads equipment limits. At each five-minute step, it receives zone temperatures, outdoor conditions, schedule signals, water state and a building-level count when available. It returns a discrete vector of equipment commands and a continuous vector of setpoints. The latter controls supply temperature, static pressure, recirculation, dampers, reheat valves, water temperature and differential pressure. It clips native commands to their bounds and maps them into the action specification's normalized range [1, 4, 5]. [evidence: B01, B02, M04]

**Delay compensation.** The inherited resistance-capacitance observer tracks a fast air temperature, a slower thermal mass and a residual heat load for each zone. The team retained the command history and added envelope and operating-mode adjustments [4, 5]. Once two action records are available, the observer evaluates the older command against the newly available reading. The temperature innovation is the difference between the reading and that prediction. The controller updates its load estimate and uses the newest stored command to propagate the delayed reading forward for dispatch. This ordering prevents the observer from assigning the entire measured change to the most recent command. [evidence: B01, M01, M04]

### 3.2 Separating wall heat transfer from occupancy

The V7-GraphExact extension estimates how a changing temperature gradient alters the heat entering a zone. It identifies connected interiors on `zone_map`, associates components with zone identifiers and counts shared and exterior wall faces at an assumed spacing of 0.20 m. A missing map or an inconsistent component count gives zero geometric lengths. The model multiplies the estimated shared length between zones $z$ and $j$ and the exterior length of $z$ by separate conductances per metre. The resulting $G_{zj}$ and $G_{zo}$ have units of W/K [5]. [evidence: M02, M04, F03]

Let $d_z$ be the increment between the two stored room readings immediately preceding the current update. Let $d_{o,z}$ be the increment from the previous to the current outdoor input for zone $z$. For temperature innovation $\epsilon_z$ in K and sensitivity $s_z$ in K/W, the corrected signal in watts is [5] [evidence: M04]

$$
q_z = \frac{\epsilon_z}{\max(s_z,10^{-9})}
- \sum_j G_{zj}(d_j-d_z) - G_{zo}(d_{o,z}-d_z).
$$

If a neighboring zone warms faster than zone $z$, the corresponding positive heat-flow change reduces the residual available to explain an arrival. The correction feeds the occupancy detector after the underlying observer update. It leaves the original thermal innovation available to the load estimator. The label GraphExact refers to the implementation. Wall lengths and conductances remain model estimates. [evidence: M04]

When the building count changes, the detector orients the signal by the sign of the change, divides by the inherited 70 W per person and removes common variation. It uses the uncorrected signal if the graph history is unavailable. A Bayesian update maintains zone count distributions and reconciles their expected totals with the building count. Under the selected strict rule, an additional departure assignment requires stable operating mode, no departure credit from the inherited test, limited dispersion, and a feasible integer allocation that accounts for the entire observed decrease. During departure periods a zone can be released through the inherited mask or sufficient accumulated departure credit. A high estimated probability of vacancy alone is insufficient [5]. [evidence: M02, M04]

### 3.3 Dispatch and preconditioning

The controller uses the schedule, live comfort bounds, uncertainty margins and release mask to set zone targets. For each AHU, it evaluates an off option and candidate combinations of static pressure, supply temperature and recirculation. The heat balance yields damper demand, reheat and predicted comfort shortfalls. The search ranks candidates by a proxy that includes fan, chiller and pump demand, coil cost and weighted shortfalls. It can credit precooling under favorable outdoor conditions. A shared water-loop calculation reconciles reheat requests and pump pressure. If the decision routine raises an exception, the wrapper in the policy returns the previous action when available or a predefined initial action [4, 5]. [evidence: B01, M01, M04]

V8-Cloud enables the graph observer, Bayesian occupancy estimation, strict departure tests, precooling and shared pump optimization. Building-wide just-in-time (JIT) preconditioning remains active. Per-AHU JIT, the empty-AHU gate, convex preheating and tank glide are disabled. Neither the PPO actor nor the residual multilayer perceptron (MLP) is in this inference path [5, 6]. [evidence: M02, M04, A07, A08]

### 3.4 Offline calibration and online state

The team calibrated 20 parameters covering the observer, comfort margins and weights, occupancy tests, outdoor-air cooling, preconditioning and water-loop control [5]. For latent coordinate $\zeta_k$, the decoder uses the V7 reference $a_k$ and bounds $\ell_k,u_k$ to obtain [evidence: M03, F03]

$$
\theta_k = a_k + \tanh(\zeta_k)
\begin{cases}
u_k-a_k & \zeta_k\ge 0,\\
a_k-\ell_k & \zeta_k<0.
\end{cases}
$$

The zero vector recovers the reference values. Separate scales allow unequal distances to the two bounds. The trainer samples opposite perturbations about a common mean, ranks the simulated candidates and updates the mean, full covariance matrix and step size [5, 8]. Its objective gives equal weight to the mean relative change across scenarios and the relative change in aggregate penalty. Additional terms penalize regressions, extreme latent coordinates and fallback steps. Appendix B gives the defaults. [evidence: M03, M05, S01]

At deployment the notebook decodes a compressed array once at initialization. The 20 coordinates stay fixed during the episode while the observer continues to update thermal mass, loads, uncertainty and occupancy estimates. Two archived checkpoints have different latent vectors. We matched each embedded vector directly to its corresponding checkpoint (Table 4). [evidence: F03, M04]
