"""Measure real simulator headroom near the combined V6 AHU on/off boundary."""

import argparse
import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from evaluate import DEFAULT_SCENARIOS_DIR, SimulationTracker, create_building_meta_data, load_hybrid_environment, validate_action
from evaluate_notebook_v6 import read_policy
from experiment_v6_combined_climate import SCENARIOS
from experiment_v6_start_headroom import clone, read_rows, restore_rng, rng_state
from tune_v3_cma import write_json
from v6_cooling_lookahead import make_cooling_lookahead_policy
from v6_early_heat import make_early_heat_policy


HORIZON = 6
PILOT_STEPS = 10 * 288
MIN_SPACING = 12
SAMPLES_PER_DAY = 3
MAX_RELATIVE_GAP = 0.35


def make_probe(base_class, max_gap):
    class Probe(base_class):
        def reset(self):
            super().reset()
            self.scan = False
            self.forced_group = None
            self.nearby = []
            self.captured_plan = None
            self.probe_counts = {"searched": 0, "within_cost_gap": 0, "comfort_safe": 0, "eligible": 0}

        def get_action(self, obs):
            self.nearby = []
            return super().get_action(obs)

        def _search_mode(self, *args, **kwargs):
            plan = super()._search_mode(*args, **kwargs)
            if self.scan or self.forced_group is not None:
                self.captured_plan = plan
            return plan

        def _dispatch(
            self, group, temp, low, high, load, mass, outside, water, max_flow,
            engaged, elec_weight, w_comfort_group, hour, day, now, soon, c_lo_real, c_hi_real, count,
        ):
            self.captured_plan = None
            chosen = super()._dispatch(
                group, temp, low, high, load, mass, outside, water, max_flow, engaged,
                elec_weight, w_comfort_group, hour, day, now, soon, c_lo_real, c_hi_real, count,
            )
            plan = self.captured_plan
            if plan is None or not now or not engaged or self.precool_target_shift > 0.05:
                return chosen
            ahu = int(self.zone_ahu[group[0]])
            if not self.scan and self.forced_group != ahu:
                return chosen
            gain = self.gain[group]
            ua = self.ua[group] if self.enable_pump_boiler_u else 0.0
            tie = self.coupling[group] + ua
            pull = load + self.coupling[group] * mass + ua * outside
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            miss = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
            off_cost = float(np.where(miss <= 5.0, miss, 5.0 + 0.2 * (miss - 5.0) ** 2) @ w_comfort_group)
            on_cost, p, sat, r, full, cond, supply, coil, on_miss, chill, after = plan
            gap = abs(off_cost - on_cost) / max(abs(off_cost), abs(on_cost), 1.0)
            active = ~self.released[group]
            if not np.any(active):
                return chosen
            t_alternative = floating if chosen["run"] else after
            violation = float(np.maximum(
                0.0, np.maximum(c_lo_real - t_alternative[active], t_alternative[active] - c_hi_real),
            ).max())
            safe = violation <= self.OFF_NEGLECT_REAL_VIOL_K
            near = gap <= max_gap
            if self.scan:
                self.probe_counts["searched"] += 1
                self.probe_counts["within_cost_gap"] += int(near)
                self.probe_counts["comfort_safe"] += int(safe)
                self.probe_counts["eligible"] += int(near and safe)
            if not near or not safe:
                return chosen
            self.nearby.append({
                "ahu": ahu, "v6_on": bool(chosen["run"]), "relative_model_cost_gap": gap,
                "predicted_alternative_real_violation_K": violation,
            })
            if self.forced_group != ahu:
                return chosen
            if chosen["run"]:
                return {
                    "run": 0, "pressure": 0.0, "setpoint": self.sat_max, "recirc": self.RECIRCULATION_CAP,
                    "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
                    "miss": float(miss.sum()), "chiller_w": 0.0,
                }
            return {
                "run": 1, "pressure": p, "setpoint": sat, "recirc": r,
                "damper": np.clip(cond / np.maximum(full, 1e-9), self.DAMPER_FLOOR, 1.0),
                "conductance": cond, "supply": np.full(group.size, supply),
                "coil": coil, "miss": on_miss, "chiller_w": chill,
            }

    return Probe


def summarize(rows, weight):
    return {
        "loss": -math.fsum(row["agent_reward"] for row in rows),
        "electricity_usd": math.fsum(row["electricity_energy_cost"] for row in rows),
        "natural_gas_usd": math.fsum(row["natural_gas_energy_cost"] for row in rows),
        "weighted_comfort_penalty": -weight * math.fsum(row["normalized_productivity_regret"] for row in rows),
    }


def transition(tracker, policy, action=None):
    if action is None:
        action = policy.get_action(tracker.last_obs)
    if policy.stats.get("guarded_steps", 0):
        raise RuntimeError("Policy used the guarded fallback during AHU replay")
    action = validate_action(action, tracker.env.action_spec())
    tracker.step(action)
    return action


def replay(snapshot, original_action, ahu, forced):
    env, policy, obs, state = snapshot
    env, policy, obs = clone(env, policy, obs)
    restore_rng(state)
    tracker = SimulationTracker(env, capture_snapshots=False)
    tracker.last_obs = obs
    policy.forced_group = ahu if forced else None
    first = transition(tracker, policy)
    if forced:
        changed = np.flatnonzero(first["discrete_action"] != original_action["discrete_action"])
        # Flipping heating can also change the shared boiler run command.
        if not np.array_equal(changed[changed < policy.na], np.array([ahu])):
            raise RuntimeError("Replay did not flip exactly the requested AHU")
    else:
        if any(not np.array_equal(first[name], original_action[name]) for name in first):
            raise RuntimeError("Replayed control action differs from original")
    policy.forced_group = None
    for _ in range(HORIZON - 1):
        transition(tracker, policy)
    return tracker.reward_components


def run(scenario, source, settings, reference, max_gap):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    base = make_early_heat_policy(make_cooling_lookahead_policy(namespace["BreakthroughV4Policy"]), risk_only=True)
    cls = make_probe(base, max_gap)
    folder = DEFAULT_SCENARIOS_DIR / scenario
    env = load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    metadata = create_building_meta_data(env, folder)
    policy = cls(metadata, env.action_spec(), **settings)
    tracker = SimulationTracker(env, capture_snapshots=False)
    tracker.reset()
    saved = read_rows(reference)
    records, day_counts = [], {}
    last_sample = -MIN_SPACING
    for index in range(PILOT_STEPS):
        ts = env.building.current_timestamp
        day = ts.date().isoformat()
        policy.scan = (6 <= ts.hour < 19 and index - last_sample >= MIN_SPACING
                       and day_counts.get(day, 0) < SAMPLES_PER_DAY)
        prior = copy.deepcopy(policy, {id(metadata): metadata}) if policy.scan else None
        action = policy.get_action(tracker.last_obs)
        if policy.nearby:
            event = min(policy.nearby, key=lambda item: item["relative_model_cost_gap"])
            state = rng_state()
            snapshot = (*clone(env, prior, tracker.last_obs), state)
            control = replay(snapshot, action, event["ahu"], forced=False)
            alternative = replay(snapshot, action, event["ahu"], forced=True)
            restore_rng(state)
            for offset, (a, b) in enumerate(zip(control, alternative, strict=True)):
                ref = saved[index + offset]
                if (a["timestamp"] != b["timestamp"] or a["total_occupancy"] != b["total_occupancy"]
                    or a["timestamp"] != ref["timestamp"] or a["total_occupancy"] != ref["total_occupancy"]
                    or not math.isclose(a["agent_reward"], ref["agent_reward"], abs_tol=1e-12, rel_tol=0.0)):
                    raise RuntimeError("Replay does not match the control timeline, occupancy, or reward")
            before = summarize(control, tracker.productivity_weight)
            after = summarize(alternative, tracker.productivity_weight)
            records.append({
                "timestamp": ts.isoformat(), **event, "v6": before, "flipped": after,
                "flip_minus_v6": {name: after[name] - before[name] for name in before},
            })
            last_sample = index
            day_counts[day] = day_counts.get(day, 0) + 1
        transition(tracker, policy, action=action)
        if not math.isclose(tracker.rewards[-1], saved[index]["agent_reward"], abs_tol=1e-12, rel_tol=0.0):
            raise RuntimeError("V6 control diverged from the archived rollout")
        if (index + 1) % (3 * 288) == 0:
            print(f"{scenario}: {index + 1}/{PILOT_STEPS} steps, {len(records)} paired decisions", flush=True)
    return records, policy.probe_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--max-gap", type=float, default=MAX_RELATIVE_GAP)
    args = parser.parse_args()
    src, settings, digest = read_policy(args.notebook)
    root = Path("smart_buildings/results")
    reference = root / "v6_combined_climate_ab"
    if json.loads((reference / "comparison.json").read_text(encoding="utf-8"))["notebook_sha256"] != digest:
        raise ValueError("Notebook does not match the archived combined V6 runs")
    output = root / ("v6_ahu_headroom" if args.max_gap == MAX_RELATIVE_GAP else "v6_ahu_headroom_wider")
    report = {"horizon_steps": HORIZON, "pilot_steps": PILOT_STEPS, "rule_max_relative_gap": args.max_gap,
              "notebook_sha256": digest, "scenarios": {}, "probe_counts": {}}
    with ProcessPoolExecutor(max_workers=len(SCENARIOS)) as pool:
        jobs = {pool.submit(run, s, src, settings, reference / s / "combined", args.max_gap): s for s in SCENARIOS}
        for job in as_completed(jobs):
            s = jobs[job]
            report["scenarios"][s], report["probe_counts"][s] = job.result()
            print(f"{s}: completed {len(report['scenarios'][s])} paired decisions", flush=True)
            write_json(output / "comparison.json", report)


if __name__ == "__main__":
    main()
