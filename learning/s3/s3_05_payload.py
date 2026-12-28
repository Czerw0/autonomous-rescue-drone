"""Stage 3, step 2: learning with an unknown payload. Does the network need to see its last action?

Run: uv run learning/s3/s3_05_payload.py
There is no 3D window. Six trainings run at the same time and take about 4 minutes.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from envs.altitude_env import AltitudeEnv

SEE_LAST_ACTION = [False, True]
TRAINING_SEEDS = [0, 1, 2]
TRAINING_STEPS = 150_000  # three times more than with a known mass
SPEED_WEIGHT = 0.2  # chosen by Karol in s3_04
MAX_PAYLOAD_KG = 1.0

VALIDATION_SEED = 32  # flights for comparing the versions, not for the final exam
FLIGHTS = 100
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 8.0

# Karol's definition of a successful flight, the same as in stage 2.
MAX_ERROR_M = 0.10
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

# Fine-tuning: a path to a saved network continues its training, None starts from zero.
# The network must have the same number of inputs: two for no_last_action, three for last_action.
START_FROM = {"no_last_action": None, "last_action": None}

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s3_05_payload"
MODELS_DIR = ROOT / "models" / "s3_05_payload"


def train_and_test(see_last_action, training_seed, run_name):
    torch.set_num_threads(1)  # each training uses one core, so they do not slow each other down
    version = "last_action" if see_last_action else "no_last_action"
    training_env = AltitudeEnv(SPEED_WEIGHT, MAX_PAYLOAD_KG, see_last_action)
    if START_FROM[version] is None:
        model = PPO("MlpPolicy", training_env, seed=training_seed, device="cpu")
    else:
        model = PPO.load(ROOT / START_FROM[version], env=training_env, device="cpu")
        model.set_random_seed(training_seed)
    model.learn(TRAINING_STEPS)
    model.save(MODELS_DIR / f"{run_name}_{version}_seed{training_seed}.zip")

    env = AltitudeEnv(see_last_action=see_last_action)
    rng = np.random.default_rng(VALIDATION_SEED)
    starts_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
    targets_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
    payloads_kg = rng.uniform(0.0, MAX_PAYLOAD_KG, FLIGHTS)
    successes, times_to_target_s, final_errors_m = 0, [], []
    for start_m, target_m, payload_kg in zip(starts_m, targets_m, payloads_kg):
        observation = env.start_flight(start_m, target_m, payload_kg)
        times_s, heights_m, finished = [0.0], [start_m], False
        while not finished:
            action, _ = model.predict(observation, deterministic=True)
            observation, _, _, finished, _ = env.step(action)
            times_s.append(env.data.time)
            heights_m.append(float(env.data.qpos[2]))
        times_s, heights_m = np.array(times_s), np.array(heights_m)
        errors_m = np.abs(target_m - heights_m)
        limit_s = BASE_TIME_S + TIME_PER_METRE_S * abs(target_m - start_m)
        successes += bool(times_s[-1] > limit_s and np.all(errors_m[times_s >= limit_s] <= MAX_ERROR_M))
        outside = errors_m > MAX_ERROR_M
        times_to_target_s.append(times_s[outside][-1] if outside.any() else 0.0)
        final_errors_m.append(errors_m[-1])
    return {
        "version": version,
        "training_seed": training_seed,
        "successes": successes,
        "median_time_to_target_s": round(float(np.median(times_to_target_s)), 2),
        "median_final_error_m": round(float(np.median(final_errors_m)), 4),
        "max_final_error_m": round(float(np.max(final_errors_m)), 3),
    }


if __name__ == "__main__": 
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    run_name = f"s3_05_payload_{datetime.now():%Y%m%d_%H%M%S}"
    jobs = [(see, seed, run_name) for see in SEE_LAST_ACTION for seed in TRAINING_SEEDS]
    print(f"Training {len(jobs)} networks, please wait...")
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(train_and_test, *zip(*jobs)))

    print("version         seed  successful  time to target [s]  median final error [cm]  largest final error [cm]")
    for row in rows:
        print(f"{row['version']:14}  {row['training_seed']:4}  {row['successes']:3} of {FLIGHTS}"
              f"  {row['median_time_to_target_s']:17.2f}  {100 * row['median_final_error_m']:23.1f}  {100 * row['max_final_error_m']:24.1f}")

    result = {"experiment": "s3_05_payload", "validation_seed": VALIDATION_SEED, "training_steps": TRAINING_STEPS,
              "start_from": START_FROM, "speed_weight": SPEED_WEIGHT, "max_payload_kg": MAX_PAYLOAD_KG, "rows": rows}
    result_path = RESULTS_DIR / f"{run_name}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path)
