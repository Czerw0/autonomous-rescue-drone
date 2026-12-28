"""Stage 3, time step: the same trained network, but it decides less often. There is no new training.

Run: uv run learning/s3/s3_08_decision_step.py
After the table, the 3D window shows the same flight for every decision step.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from envs.altitude_env import AltitudeEnv
from live_preview import fly_in_window

DECISION_STEPS_S = [0.05, 0.10, 0.25, 0.50]  # 0.05 s was used in training
VALIDATION_SEED = 32
FLIGHTS = 100
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 8.0
MAX_PAYLOAD_KG = 1.0
SHOWN_FLIGHT = (3.0, 6.0, 0.5)  # start [m], target [m], payload [kg]
SHOW_S = 6.0

# Karol's definition of a successful flight, the same as in stage 2.
MAX_ERROR_M = 0.10
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s3_08_decision_step"
NETWORK_PATH = sorted((ROOT / "models" / "s3_06_full_thrust").glob("*seed0.zip"))[-1]

network = PPO.load(NETWORK_PATH, device="cpu")
env = AltitudeEnv(see_last_action=True, full_thrust=True)
rng = np.random.default_rng(VALIDATION_SEED)
starts_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
targets_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
payloads_kg = rng.uniform(0.0, MAX_PAYLOAD_KG, FLIGHTS)

rows = []
print("decision step  successful  median overshoot [m]  median swing at the end [m]")
for decision_step_s in DECISION_STEPS_S:
    env.physics_steps = round(decision_step_s / env.model.opt.timestep)
    successes, overshoots_m, swings_m = 0, [], []
    for start_m, target_m, payload_kg in zip(starts_m, targets_m, payloads_kg):
        observation = env.start_flight(start_m, target_m, payload_kg)
        times_s, heights_m, finished = [0.0], [start_m], False
        while not finished:
            action, _ = network.predict(observation, deterministic=True)
            observation, _, _, finished, _ = env.step(action)
            times_s.append(env.data.time)
            heights_m.append(float(env.data.qpos[2]))
        times_s, heights_m = np.array(times_s), np.array(heights_m)
        limit_s = BASE_TIME_S + TIME_PER_METRE_S * abs(target_m - start_m)
        successes += bool(times_s[-1] > limit_s and np.all(np.abs(target_m - heights_m)[times_s >= limit_s] <= MAX_ERROR_M))
        overshoots_m.append(max(0.0, np.max((heights_m - target_m) * np.sign(target_m - start_m))))
        last_heights_m = heights_m[times_s >= times_s[-1] - 5.0]
        swings_m.append(np.max(last_heights_m) - np.min(last_heights_m))  # highest minus lowest in the last 5 s
    row = {"decision_step_s": decision_step_s, "successes": successes,
           "median_overshoot_m": round(float(np.median(overshoots_m)), 3), "median_swing_m": round(float(np.median(swings_m)), 3)}
    rows.append(row)
    print(f"{decision_step_s:11.2f} s  {successes:3} of {FLIGHTS}  {row['median_overshoot_m']:20.2f}  {row['median_swing_m']:27.2f}", flush=True)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
result_path = RESULTS_DIR / f"s3_08_decision_step_{datetime.now():%Y%m%d_%H%M%S}.json"
result = {"experiment": "s3_08_decision_step", "validation_seed": VALIDATION_SEED, "network": NETWORK_PATH.name, "rows": rows}
result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
print("Saved:", result_path)

with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    viewer.cam.distance = 12
    viewer.cam.elevation = -5
    viewer.cam.lookat[:] = [0, 0, 5]
    for decision_step_s in DECISION_STEPS_S:
        print(f"3D window: a decision every {decision_step_s:.2f} s", flush=True)
        env.physics_steps = round(decision_step_s / env.model.opt.timestep)
        fly_in_window(viewer, env, network, SHOWN_FLIGHT, SHOW_S)
