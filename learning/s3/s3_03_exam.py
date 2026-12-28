"""Stage 3 exam, step 1 (exact mass): the trained network against PD on the same 100 new flights.

Run: uv run learning/s3/s3_03_exam.py
It takes the newest network from learning/models/s3_02_train. There is no 3D window.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np
from stable_baselines3 import PPO

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from envs.altitude_env import HOVER_THRUST_N, AltitudeEnv

SEED = 30  # start and target heights, never used in training or tuning
FLIGHTS = 100
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 8.0

# Karol's definition of a successful flight, the same as in stage 2.
MAX_ERROR_M = 0.10
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

KP_N_PER_M, KD_N_S_PER_M = 2.0, 3.0  # the PD that passed 100 of 100 with exact mass (s2_03_exam)
MOTORS = 4

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s3_03_exam"
MODEL_PATH = max((ROOT / "models" / "s3_02_train").glob("*.zip"))  # the date is in the name, so the largest name is the newest
network = PPO.load(MODEL_PATH, device="cpu")


def network_pilot(observation):
    action, _ = network.predict(observation, deterministic=True)
    return action


def pd_pilot(observation):
    error_m, vertical_speed_m_s = observation
    correction_n = KP_N_PER_M * error_m - KD_N_S_PER_M * vertical_speed_m_s
    return np.array([correction_n / (MOTORS * HOVER_THRUST_N)])  # the same scale as the action of the network


def fly(env, pilot, start_m, target_m):
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[2] = start_m
    env.target_m = target_m
    mujoco.mj_forward(env.model, env.data)
    times_s, heights_m, finished = [0.0], [start_m], False
    while not finished:
        _, _, _, finished, _ = env.step(pilot(env.observation()))
        times_s.append(env.data.time)
        heights_m.append(float(env.data.qpos[2]))
    return np.array(times_s), np.array(heights_m)


env = AltitudeEnv()
rng = np.random.default_rng(SEED)
starts_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
targets_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
result = {"experiment": "s3_03_exam", "seed": SEED, "network": MODEL_PATH.name, "pilots": {}}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

print("Network:", MODEL_PATH.name)
print("pilot    successful  median time to target [s]  median overshoot [m]")
for ax, (name, pilot) in zip(axes, [("PD", pd_pilot), ("network", network_pilot)]):
    rows = []
    for start_m, target_m in zip(starts_m, targets_m):
        times_s, heights_m = fly(env, pilot, float(start_m), float(target_m))
        errors_m = np.abs(target_m - heights_m)
        limit_s = BASE_TIME_S + TIME_PER_METRE_S * abs(target_m - start_m)
        success = bool(times_s[-1] > limit_s and np.all(errors_m[times_s >= limit_s] <= MAX_ERROR_M))
        outside = errors_m > MAX_ERROR_M
        rows.append({
            "start_m": round(float(start_m), 3),
            "target_m": round(float(target_m), 3),
            "success": success,
            # last moment more than 10 cm from the target
            "time_to_target_s": round(float(times_s[outside][-1]), 2) if outside.any() else 0.0,
            "overshoot_m": round(max(0.0, float(np.max((heights_m - target_m) * np.sign(target_m - start_m)))), 3),
        })
        ax.plot(times_s, target_m - heights_m, color="tab:green" if success else "tab:red", alpha=0.3, linewidth=0.8)
    hits = sum(row["success"] for row in rows)
    median_time_s = float(np.median([row["time_to_target_s"] for row in rows]))
    median_overshoot_m = float(np.median([row["overshoot_m"] for row in rows]))
    result["pilots"][name] = {"successes": hits, "median_time_to_target_s": median_time_s,
                              "median_overshoot_m": median_overshoot_m, "rows": rows}
    print(f"{name:8} {hits:3} of {FLIGHTS}  {median_time_s:25.2f}  {median_overshoot_m:20.2f}")

    ax.axhspan(-MAX_ERROR_M, MAX_ERROR_M, color="gray", alpha=0.4)
    ax.set_title(f"{name}: {hits} of {FLIGHTS} (green = success)")
    ax.set_xlabel("time [s]")
    ax.set_xlim(0, 8)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("error [m]")
fig.tight_layout()

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
result_path = RESULTS_DIR / f"s3_03_exam_{datetime.now():%Y%m%d_%H%M%S}.json"
result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
fig.savefig(result_path.with_suffix(".png"), dpi=120)
print("Saved:", result_path)
plt.show()
