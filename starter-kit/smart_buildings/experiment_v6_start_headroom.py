"""Replay four cold-morning schedules from identical V6 simulator states."""

import argparse
import copy
import csv
import json
import math
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
from numba import _helperlib

from evaluate import DEFAULT_SCENARIOS_DIR, SimulationTracker, create_building_meta_data, load_hybrid_environment, validate_action
from evaluate_notebook_v6 import read_policy
from experiment_v6_recovery import SCENARIOS
from experiment_v6_start_or_wait import first_ahu_starts
from tune_v3_cma import HOLDOUT_STEPS, write_json


OFFSETS = (-10, 0, 5, 10)
FORK_TIME = (2, 45)


def make_branch_policy(base_class):
    class BranchV6(base_class):
        forced_start = None
        original_start = None

        def _compute_jit_lead_hours(self, *args):
            lead = super()._compute_jit_lead_hours(*args)
            if self.forced_start is None:
                return lead
            if self.k < self.forced_start:
                return 0.0
            if self.k <= max(self.forced_start, self.original_start):
                return 24.0
            return lead

    return BranchV6


def read_rows(folder):
    with (folder / "reward_components.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return [
        {"timestamp": datetime.fromisoformat(row["timestamp"]),
         **{name: float(value) for name, value in row.items() if name != "timestamp"}}
        for row in rows
    ]


def select_days(rows, starts, comfort_weight):
    by_day = defaultdict(list)
    for row in rows:
        ts = row["timestamp"]
        if 6 <= ts.hour < 8 and ts.date().isoformat() in starts:
            by_day[ts.date().isoformat()].append(row)
    candidates = [
        (day, -comfort_weight * math.fsum(r["normalized_productivity_regret"] for r in items))
        for day, items in by_day.items() if any(r["total_occupancy"] > 0 for r in items)
    ]
    candidates.sort(key=lambda row: (row[1], row[0]))
    if len(candidates) < 4:
        raise RuntimeError("Four occupied cold mornings are required for this experiment")
    return {day: group for group, subset in (("low_penalty", candidates[:2]), ("high_penalty", candidates[-2:]))
            for day, _ in subset}


def rng_state():
    # The simulator's Numba convection kernel uses its own NumPy RNG.
    return random.getstate(), np.random.get_state(), _helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr())


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    _helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(), state[2])


def clone(env, policy, obs):
    # SuperLU factors the fixed heat matrix. Each branch may solve against
    # that same factorization while keeping a private mutable solver state.
    lu = env.building.simulator._solver._factorization
    return copy.deepcopy((env, policy, obs), {id(lu): lu})


def step(tracker, policy):
    action = validate_action(policy.get_action(tracker.last_obs), tracker.env.action_spec())
    tracker.step(action)
    if policy.stats.get("guarded_steps", 0):
        raise RuntimeError("V6 fell back during replay")


def actual_start(tracker):
    for row in tracker.ahu_log:
        ts = datetime.fromisoformat(str(row["timestamp"]))
        if ts.hour < 6 and any(row["ahu_run_cmds"]):
            return ts.isoformat()
    return None


def metrics(rows, comfort_weight):
    morning = [r for r in rows if 6 <= r["timestamp"].hour < 8]
    before_08 = [r for r in rows if r["timestamp"].hour < 8 and r["timestamp"] != rows[-1]["timestamp"]]
    return {
        "daily_score": -math.fsum(r["agent_reward"] for r in rows) / len(rows),
        "daily_gas_usd": math.fsum(r["natural_gas_energy_cost"] for r in rows),
        "gas_until_08_usd": math.fsum(r["natural_gas_energy_cost"] for r in before_08),
        "comfort_06_08": -comfort_weight * math.fsum(r["normalized_productivity_regret"] for r in morning),
        "daily_comfort": -comfort_weight * math.fsum(r["normalized_productivity_regret"] for r in rows),
    }


def replay(snapshot, forced_step, original_step, n_steps, prefix):
    env, policy, obs, state = snapshot
    env, policy, obs = clone(env, policy, obs)
    restore_rng(state)
    tracker = SimulationTracker(env, capture_snapshots=False)
    tracker.last_obs = obs
    policy.forced_start = forced_step
    policy.original_start = original_step
    for _ in range(n_steps):
        step(tracker, policy)
    return tracker.reward_components, metrics(prefix + tracker.reward_components, tracker.productivity_weight), actual_start(tracker)


def run_scenario(scenario, source, settings, reference, output):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    cls = make_branch_policy(namespace["BreakthroughV4Policy"])
    folder = DEFAULT_SCENARIOS_DIR / scenario
    env = load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    policy = cls(create_building_meta_data(env, folder), env.action_spec(), **settings)
    tracker = SimulationTracker(env, capture_snapshots=False)
    tracker.reset()
    ref = read_rows(reference)
    starts = first_ahu_starts(reference)
    selected = select_days(ref, starts, tracker.productivity_weight)
    print(f"{scenario} selected: {selected}", flush=True)
    write_json(output / (scenario.replace("/", "_") + "_selected.json"), selected)
    snapshots, active_steps, records = {}, {}, {}
    for _ in range(HOLDOUT_STEPS):
        ts = env.building.current_timestamp
        day = ts.date().isoformat()
        index = len(tracker.reward_components)
        if day in selected and (ts.hour, ts.minute) == FORK_TIME:
            snapshots[day] = (*clone(env, policy, tracker.last_obs), rng_state(), index)
        was_heating = policy.precond_ran_today
        k = policy.k
        step(tracker, policy)
        if day in selected and ts.hour < 6 and not was_heating and policy.precond_ran_today:
            active_steps.setdefault(day, k)
        if day in snapshots and env.building.current_timestamp.date() != ts.date():
            records[day] = len(tracker.reward_components)
            print(f"{scenario} exact V6 morning captured: {day}", flush=True)
            if len(records) == len(selected):
                break
    if records.keys() != selected.keys() or active_steps.keys() != selected.keys():
        raise RuntimeError(f"Incomplete V6 prefixes for {scenario}")
    base_rows = tracker.reward_components
    for actual, logged in zip(base_rows, ref):
        if actual["timestamp"] != logged["timestamp"] or any(
            not math.isclose(actual[key], logged[key], rel_tol=0.0, abs_tol=1e-10)
            for key in ("agent_reward", "natural_gas_energy_cost", "normalized_productivity_regret", "total_occupancy")
        ):
            raise RuntimeError(f"Fresh V6 prefix differs from the saved logs for {scenario}")
    report = {}
    for day, group in selected.items():
        *snapshot, start_index = snapshots[day]
        end_index = records[day]
        original_step = active_steps[day]
        if original_step - 2 < snapshot[1].k:
            raise RuntimeError("Snapshot is too late for the earliest branch")
        prefix = base_rows[end_index - 288:start_index]
        original_rows = base_rows[start_index:end_index]
        variants = {}
        for offset in OFFSETS:
            forced = original_step + offset // 5 if offset else None
            rows, result, first_start = replay(snapshot, forced, original_step, len(original_rows), prefix)
            for observed, control in zip(rows, original_rows, strict=True):
                assert observed["timestamp"] == control["timestamp"]
                assert observed["total_occupancy"] == control["total_occupancy"]
                if offset == 0:
                    assert math.isclose(observed["agent_reward"], control["agent_reward"], rel_tol=0.0, abs_tol=1e-12)
            variants[str(offset)] = {"metrics": result, "first_ahu_before_06": first_start}
        best = min(variants, key=lambda off: (variants[off]["metrics"]["daily_score"], off != "0"))
        report[day] = {"group": group, "variants": variants, "best_offset_minutes": int(best)}
        print(f"{scenario} {day}: best {best} min, {variants['0']['metrics']['daily_score']:.9f} "
              f"-> {variants[best]['metrics']['daily_score']:.9f}", flush=True)
        write_json(output / (scenario.replace("/", "_") + "_replays.json"), report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    source, settings, digest = read_policy(args.notebook)
    root = Path("smart_buildings/results")
    v6 = root / "notebook_v6_vs_v3"
    if json.loads((v6 / "comparison.json").read_text(encoding="utf-8"))["notebook_sha256"] != digest:
        raise ValueError("Notebook does not match the saved V6 baseline")
    output = root / "v6_start_headroom"
    refs = {SCENARIOS[0]: v6 / SCENARIOS[0] / "notebook_v6",
            SCENARIOS[1]: root / "v6_recovery_ab" / SCENARIOS[1] / "v6"}
    with ProcessPoolExecutor(max_workers=len(SCENARIOS)) as pool:
        jobs = {pool.submit(run_scenario, s, source, settings, refs[s], output): s for s in SCENARIOS}
        results = {jobs[job]: job.result() for job in as_completed(jobs)}
    write_json(output / "comparison.json", {"offsets_minutes": OFFSETS, "scenarios": results})


if __name__ == "__main__":
    main()
