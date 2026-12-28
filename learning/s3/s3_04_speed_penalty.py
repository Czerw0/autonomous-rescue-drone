"""Stage 3: does a penalty for speed reduce the overshoot? Several trainings for every weight.

Run: uv run learning/s3/s3_04_speed_penalty.py
There is no 3D window. The trainings run at the same time, one per processor core, and take 1-2 minutes.
"""

import json
from concurrent.futures import ProcessPoolExecutor
import sys
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from envs.altitude_env import AltitudeEnv

SPEED_WEIGHTS = [0.0, 0.2, 5.0]  # 0.0 is the old reward, for comparison
TRAINING_SEEDS = [0, 1, 2]  # one training is not enough, because the results differ by chance
TRAINING_STEPS = 49152

VALIDATION_SEED = 31  # flights for comparing the weights, not for the final exam
FLIGHTS = 100
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 8.0

# Karol's definition of a successful flight, the same as in stage 2.
MAX_ERROR_M = 0.10
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s3_04_speed_penalty"
MODELS_DIR = ROOT / "models" / "s3_04_speed_penalty"


def train_and_test(speed_weight, training_seed, run_name):
    torch.set_num_threads(1)  # each training uses one core, so they do not slow each other down
    model = PPO("MlpPolicy", AltitudeEnv(speed_weight), seed=training_seed, device="cpu")
    model.learn(TRAINING_STEPS)
    model.save(MODELS_DIR / f"{run_name}_weight{speed_weight}_seed{training_seed}.zip")

    env = AltitudeEnv()
    env.reset(seed=0)
    rng = np.random.default_rng(VALIDATION_SEED)
    starts_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
    targets_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
    successes, times_to_target_s, overshoots_m = 0, [], []
    for start_m, target_m in zip(starts_m, targets_m):
        mujoco.mj_resetData(env.model, env.data)
        env.data.qpos[2], env.target_m = start_m, target_m
        mujoco.mj_forward(env.model, env.data)
        times_s, heights_m, finished = [0.0], [start_m], False
        while not finished:
            action, _ = model.predict(env.observation(), deterministic=True)
            _, _, _, finished, _ = env.step(action)
            times_s.append(env.data.time)
            heights_m.append(float(env.data.qpos[2]))
        times_s, heights_m = np.array(times_s), np.array(heights_m)
        errors_m = np.abs(target_m - heights_m)
        limit_s = BASE_TIME_S + TIME_PER_METRE_S * abs(target_m - start_m)
        successes += bool(times_s[-1] > limit_s and np.all(errors_m[times_s >= limit_s] <= MAX_ERROR_M))
        outside = errors_m > MAX_ERROR_M
        times_to_target_s.append(times_s[outside][-1] if outside.any() else 0.0)
        overshoots_m.append(max(0.0, np.max((heights_m - target_m) * np.sign(target_m - start_m))))
    return {
        "speed_weight": speed_weight,
        "training_seed": training_seed,
        "successes": successes,
        "median_time_to_target_s": round(float(np.median(times_to_target_s)), 2),
        "median_overshoot_m": round(float(np.median(overshoots_m)), 3),
        "max_overshoot_m": round(float(np.max(overshoots_m)), 3),
    }


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    run_name = f"s3_04_speed_penalty_{datetime.now():%Y%m%d_%H%M%S}"
    jobs = [(weight, seed, run_name) for weight in SPEED_WEIGHTS for seed in TRAINING_SEEDS]
    print(f"Training {len(jobs)} networks, please wait...")
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(train_and_test, *zip(*jobs)))

    print("weight  seed  successful  time to target [s]  median overshoot [m]  largest overshoot [m]")
    for row in rows:
        print(f"{row['speed_weight']:6}  {row['training_seed']:4}  {row['successes']:6} of {FLIGHTS}"
              f"  {row['median_time_to_target_s']:14.2f}  {row['median_overshoot_m']:20.2f}  {row['max_overshoot_m']:21.2f}")

    result_path = RESULTS_DIR / f"{run_name}.json"
    result = {"experiment": "s3_04_speed_penalty", "validation_seed": VALIDATION_SEED,
              "training_steps": TRAINING_STEPS, "rows": rows}
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path)
