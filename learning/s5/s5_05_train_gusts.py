"""Stage 5: learning to land in gusts, with the same reward as in s5_03.

Run: uv run learning/s5/s5_05_train_gusts.py
Three trainings continue the pilot, now with the rule of waiting in gusts (s5_06). Every practice flight has a random wind (0-20 knots), payload (0-1 kg) and strength of the
gusts (0-20 knots). The final table compares the pilot and the new networks on the same new flights.
The 3D window shows the first training. Closing it stops only the preview.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import mujoco
import mujoco.viewer
import numpy as np
import torch
from s5_02_train_weather import (BATCH_SIZE, DRONES, ROOT, STEPS_PER_DRONE, TRAINING_SEEDS, WAIT_AFTER_LANDING_S, KeepBest,
                                 add_inputs, fly_landing, landings)
from s5_04_gusts import WindWindow
from s5_06_wait_in_gusts import PILOT, load_pilot
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from envs.landing_env import random_landing_route
from envs.route_env import CHECKPOINT_RADIUS_M, SLIDE_S
from envs.weather import MAX_GUST_KNOTS, MAX_PAYLOAD_KG, MAX_WIND_KNOTS, GustLandingEnv, random_gusts, random_weather
from live_preview import draw_route

# Run 20261227_185023: 1 million steps from the pilot of s5_04, no waiting, seeds 21 (practice), 110 (choice), 109 (validation).
WAIT_IN_GUSTS = True
TRAINING_STEPS = 500_000
PRACTICE_SEED = 31
REPORT_EVERY_STEPS = 50_000
CHOICE_SEED = 115  # flights only for choosing the best moment of a training
CHOICE_FLIGHTS = 120  # with 40 flights, as before, luck decided which moment was the best
VALIDATION_SEED = 114  # flights of the final table
FLIGHTS = 200
PREVIEW_SEED = 111
# Columns of the final table: strength of the gusts. "calm" has no wind, no payload and no gusts.
CONDITIONS = ["calm", 0, 10, 20]

RESULTS_DIR = ROOT / "results" / "s5_05_train_gusts"
MODELS_DIR = ROOT / "models" / "s5_05_train_gusts"
SNAPSHOT_PATH = ROOT / "runs" / "s5_05_live.zip"  # the newest network for the 3D window


def test_network(network, seed, flights, condition="random"):
    """condition: "random" strength of the gusts as in training, "calm", or a fixed strength in knots."""
    env, rng = GustLandingEnv(wait_in_gusts=WAIT_IN_GUSTS, see_last_action=True), np.random.default_rng(seed)
    results = []
    for _ in range(flights):
        route, weather, gusts = random_landing_route(rng), random_weather(rng), random_gusts(rng)
        gust_knots = rng.uniform(0.0, MAX_GUST_KNOTS)
        if condition == "calm":
            weather, gust_knots = (0.0, 0.0, 0.0), 0.0
        elif condition != "random":
            gust_knots = condition
        env.set_gusts(*weather, gust_knots, gusts)
        flight = fly_landing(env, network, route)
        results.append({"wind_knots": round(weather[0], 1), "payload_kg": round(weather[2], 2), "gust_knots": round(gust_knots, 1),
                        "checkpoints": env.reached, **flight})
    return results


class KeepBestInGusts(KeepBest):
    choice_flights = CHOICE_FLIGHTS

    def count_landings(self):
        return landings(test_network(self.model, CHOICE_SEED, self.choice_flights))


def train(training_seed, run_name):
    torch.set_num_threads(1)  # each training uses one core, so they do not slow each other down
    drones = make_vec_env(GustLandingEnv, DRONES, seed=1000 * (training_seed + PRACTICE_SEED),
                          env_kwargs={"wait_in_gusts": WAIT_IN_GUSTS, "see_last_action": True})
    model = PPO("MlpPolicy", drones, seed=training_seed, device="cpu", n_steps=STEPS_PER_DRONE, batch_size=BATCH_SIZE)
    add_inputs(load_pilot(), model)
    progress = KeepBestInGusts(f"training seed {training_seed}", TRAINING_STEPS, REPORT_EVERY_STEPS,
                               SNAPSHOT_PATH if training_seed == TRAINING_SEEDS[0] else None, see_last_action=True,
                               model_path=MODELS_DIR / f"{run_name}_seed{training_seed}.zip")
    model.learn(TRAINING_STEPS, callback=progress)
    return {"training_seed": training_seed, "best_step": progress.best_step, "curve": progress.curve}


def final_test(training_seed, run_name, condition):
    """training_seed "pilot" means the network from before this training."""
    torch.set_num_threads(1)
    network = load_pilot() if training_seed == "pilot" else PPO.load(MODELS_DIR / f"{run_name}_seed{training_seed}.zip", device="cpu")
    return test_network(network, VALIDATION_SEED, FLIGHTS, condition)


def watch(is_training):
    """Fly preview routes with the newest network, at normal speed, as long as is_training() is True."""
    env, rng = GustLandingEnv(wait_in_gusts=WAIT_IN_GUSTS, see_last_action=True), np.random.default_rng(PREVIEW_SEED)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 6
        viewer.cam.elevation = -15
        while viewer.is_running() and is_training():
            try:
                network = PPO.load(SNAPSHOT_PATH, device="cpu")
            except (FileNotFoundError, PermissionError):  # not saved yet, or being replaced right now
                time.sleep(0.2)
                continue
            route, weather, gust_knots = random_landing_route(rng), random_weather(rng), rng.uniform(0.0, MAX_GUST_KNOTS)
            env.set_gusts(*weather, gust_knots, random_gusts(rng))
            draw_route(viewer, route)
            flight = fly_landing(env, network, route, WindWindow(viewer, env))
            print(f"   3D window: network after {network.num_timesteps} steps, wind {weather[0]:.0f} knots, gusts +{gust_knots:.0f},"
                  f" payload {weather[2]:.1f} kg: {flight['result']}", flush=True)
            time.sleep(WAIT_AFTER_LANDING_S)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    for folder in (RESULTS_DIR, MODELS_DIR, SNAPSHOT_PATH.parent):
        folder.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.unlink(missing_ok=True)  # do not show a network from an older run
    run_name = f"s5_05_train_gusts_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"Training {len(TRAINING_SEEDS)} networks, wind 0-{MAX_WIND_KNOTS:.0f} knots, gusts up to +{MAX_GUST_KNOTS:.0f} knots,"
          f" payload 0-{MAX_PAYLOAD_KG:.0f} kg", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        trainings = [pool.submit(train, seed, run_name) for seed in TRAINING_SEEDS]
        watch(lambda: not all(training.done() for training in trainings))
        rows = [{"training_seed": "pilot", "best_step": 0, "curve": []}] + [training.result() for training in trainings]
        print(f"Training finished, now {FLIGHTS} test flights in every condition", flush=True)
        tests = {(row["training_seed"], condition): pool.submit(final_test, row["training_seed"], run_name, condition)
                 for row in rows for condition in CONDITIONS}
        for row in rows:
            row["tests"] = {str(condition): tests[row["training_seed"], condition].result() for condition in CONDITIONS}

    print(f"Landings of {FLIGHTS}:")
    print("network  best step   calm air  no gusts  gusts +10  gusts +20  failures at +20")
    for row in rows:
        landed = [landings(row["tests"][str(condition)]) for condition in CONDITIONS]
        failures = [flight["result"] for flight in row["tests"]["20"] if flight["result"] != "landed"]
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        print(f"{row['training_seed']:>7}  {row['best_step']:9}  {landed[0]:9}  {landed[1]:8}  {landed[2]:9}  {landed[3]:9}  {reasons}")

    result = {"experiment": "s5_05_train_gusts", "start_from": PILOT, "wait_in_gusts": WAIT_IN_GUSTS, "practice_seed": PRACTICE_SEED, "training_steps": TRAINING_STEPS,
              "validation_seed": VALIDATION_SEED, "choice_seed": CHOICE_SEED, "choice_flights": CHOICE_FLIGHTS,
              "max_wind_knots": MAX_WIND_KNOTS, "max_gust_knots": MAX_GUST_KNOTS, "max_payload_kg": MAX_PAYLOAD_KG,
              "checkpoint_radius_m": CHECKPOINT_RADIUS_M, "slide_s": SLIDE_S, "rows": rows}
    result_path = RESULTS_DIR / f"{run_name}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path)
