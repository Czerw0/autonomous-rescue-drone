"""Stage 5: learning to fly in a steady wind and with a payload. Do the last motor settings help?

Run: uv run learning/s5/s5_02_train_weather.py
Two versions learn in the same way, three times each. Version A also sees its last 4 motor settings, version B does not.
All start from the pilot of stage 4. They practise routes in random weather, but the tests are full flights with a landing.
During the training each network is tested again and again, and its best moment is saved.
The 3D window shows version A. Closing it stops only the preview.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
sys.path.append(str(Path(__file__).parent.parent / "s4"))  # the pilot and one landing flight come from stage 4
from s4.s4_05_train_route import add_inputs
from s4.s4_06_route_exam import NETWORKS, ROOT, load_network
from s4.s4_07_landing_test import WAIT_AFTER_LANDING_S, fly_landing
from s4.s4_08_landing_exam import PILOT_SEED

from envs.landing_env import LandingEnv, random_landing_route
from envs.route_env import SLIDE_S
from envs.weather import MAX_PAYLOAD_KG, MAX_WIND_KNOTS, WeatherRouteEnv, random_weather, set_weather
from live_preview import Progress, draw_route, draw_wind

VERSIONS = {"A": True, "B": False}  # does the network see its last 4 motor settings?
TRAINING_SEEDS = [0, 1, 2]
TRAINING_STEPS = 2_000_000
REPORT_EVERY_STEPS = 100_000
DRONES = 8
STEPS_PER_DRONE = 1024
BATCH_SIZE = 256
JERK_WEIGHT = 0.0  # as in the training of the pilot, the penalty for jerky motors cost safety in stage 4

VALIDATION_SEED = 101  # flights for comparing versions, not for the final exam
FLIGHTS = 100
CHOICE_SEED = 102  # other flights, only for choosing the best moment of a training
CHOICE_FLIGHTS = 40
PREVIEW_SEED = 103

RESULTS_DIR = ROOT / "results" / "s5_02_train_weather"
MODELS_DIR = ROOT / "models" / "s5_02_train_weather"
SNAPSHOT_PATH = ROOT / "runs" / "s5_02_live.zip"  # the newest network for the 3D window


def test_network(network, see_last_action, seed, flights, calm=False):
    """Fly routes that end with a landing on flat ground. calm=True: the same routes without wind and payload."""
    env, rng = LandingEnv(see_last_action=see_last_action), np.random.default_rng(seed)
    results = []
    for _ in range(flights):
        route, weather = random_landing_route(rng), random_weather(rng)
        wind_knots, direction_rad, payload_kg = (0.0, 0.0, 0.0) if calm else weather
        set_weather(env, wind_knots, direction_rad, payload_kg)
        results.append({"wind_knots": round(wind_knots, 1), "payload_kg": round(payload_kg, 2), **fly_landing(env, network, route)})
    return results


def landings(flights):
    return sum(flight["result"] == "landed" for flight in flights)


class KeepBest(Progress):
    """Progress messages, and a test of the network at every report. The network with the most landings stays in model_path."""

    choice_flights = CHOICE_FLIGHTS

    def __init__(self, *settings, see_last_action, model_path):
        super().__init__(*settings)
        self.see_last_action = see_last_action
        self.model_path = model_path
        self.best_landings, self.best_step, self.tested_reports = -1, 0, 0
        self.curve = []  # [steps, landings]

    def count_landings(self):
        return landings(test_network(self.model, self.see_last_action, CHOICE_SEED, self.choice_flights))

    def keep_if_best(self):
        steps = self.num_timesteps - self.start_steps
        landed = self.count_landings()
        self.curve.append([steps, landed])
        is_best = landed > self.best_landings
        if is_best:
            self.best_landings, self.best_step = landed, steps
            self.model.save(self.model_path)
        print(f"{self.name:20} {steps:7} steps, test: {landed} of {self.choice_flights} landings{'  best' if is_best else ''}", flush=True)

    def _on_training_start(self):
        super()._on_training_start()
        self.keep_if_best()  # the start network also takes part

    def _on_rollout_start(self):
        # Between two updates of the network, so the test does not disturb the data collection.
        report = (self.num_timesteps - self.start_steps) // self.report_every_steps
        if report > self.tested_reports:
            self.tested_reports = report
            self.keep_if_best()

    def _on_training_end(self):
        self.keep_if_best()


def train_and_test(version, training_seed, run_name):
    torch.set_num_threads(1)  # each training uses one core, so they do not slow each other down
    see_last_action = VERSIONS[version]
    drones = make_vec_env(WeatherRouteEnv, DRONES, seed=1000 * (training_seed + 1),
                          env_kwargs={"see_last_action": see_last_action, "jerk_weight": JERK_WEIGHT})
    # Both versions get a new PPO with the copied pilot, so the extra inputs are the only difference between them.
    model = PPO("MlpPolicy", drones, seed=training_seed, device="cpu", n_steps=STEPS_PER_DRONE, batch_size=BATCH_SIZE)
    add_inputs(load_network(PILOT_SEED), model)
    model_path = MODELS_DIR / f"{run_name}_{version}_seed{training_seed}.zip"
    shown = version == "A" and training_seed == TRAINING_SEEDS[0]
    progress = KeepBest(f"version {version}, seed {training_seed}", TRAINING_STEPS, REPORT_EVERY_STEPS,
                        SNAPSHOT_PATH if shown else None, see_last_action=see_last_action, model_path=model_path)
    model.learn(TRAINING_STEPS, callback=progress)
    best = PPO.load(model_path, device="cpu")
    return {"version": version, "training_seed": training_seed, "best_step": progress.best_step, "curve": progress.curve,
            "weather": test_network(best, see_last_action, VALIDATION_SEED, FLIGHTS),
            "calm": test_network(best, see_last_action, VALIDATION_SEED, FLIGHTS, calm=True)}


def test_pilot():
    """The pilot of stage 4 without any training in weather, for comparison."""
    torch.set_num_threads(1)
    pilot = load_network(PILOT_SEED)
    return {"version": "pilot", "training_seed": None, "best_step": 0, "curve": [],
            "weather": test_network(pilot, False, VALIDATION_SEED, FLIGHTS),
            "calm": test_network(pilot, False, VALIDATION_SEED, FLIGHTS, calm=True)}


def watch(is_training, snapshot_path=SNAPSHOT_PATH):
    """Fly preview routes with the newest network, at normal speed, as long as is_training() is True."""
    env, rng = LandingEnv(see_last_action=VERSIONS["A"]), np.random.default_rng(PREVIEW_SEED)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 6
        viewer.cam.elevation = -15
        while viewer.is_running() and is_training():
            try:
                network = PPO.load(snapshot_path, device="cpu")
            except (FileNotFoundError, PermissionError):  # not saved yet, or being replaced right now
                time.sleep(0.2)
                continue
            route, (wind_knots, direction_rad, payload_kg) = random_landing_route(rng), random_weather(rng)
            set_weather(env, wind_knots, direction_rad, payload_kg)
            draw_route(viewer, route)
            draw_wind(viewer, env.model.opt.wind)
            flight = fly_landing(env, network, route, viewer)
            print(f"   3D window: network after {network.num_timesteps} steps, wind {wind_knots:.0f} knots,"
                  f" payload {payload_kg:.1f} kg: {flight['result']}", flush=True)
            time.sleep(WAIT_AFTER_LANDING_S)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    for folder in (RESULTS_DIR, MODELS_DIR, SNAPSHOT_PATH.parent):
        folder.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.unlink(missing_ok=True)  # do not show a network from an older run
    run_name = f"s5_02_train_weather_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"Training {len(VERSIONS)} x {len(TRAINING_SEEDS)} networks, wind 0-{MAX_WIND_KNOTS:.0f} knots,"
          f" payload 0-{MAX_PAYLOAD_KG:.0f} kg", flush=True)
    with ProcessPoolExecutor(max_workers=len(VERSIONS) * len(TRAINING_SEEDS) + 1) as pool:
        pilot = pool.submit(test_pilot)
        trainings = [pool.submit(train_and_test, version, seed, run_name) for version in VERSIONS for seed in TRAINING_SEEDS]
        watch(is_training=lambda: not all(training.done() for training in trainings))
        rows = [pilot.result()] + [training.result() for training in trainings]

    print("version  seed  best step  landings in weather  landings in calm air  failures in weather")
    for row in rows:
        failures = [flight["result"] for flight in row["weather"] if flight["result"] != "landed"]
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        seed = "-" if row["training_seed"] is None else row["training_seed"]
        print(f"{row['version']:7}  {seed:>4}  {row['best_step']:9}  {landings(row['weather']):12} of {FLIGHTS}"
              f"  {landings(row['calm']):13} of {FLIGHTS}  {reasons}")

    result = {"experiment": "s5_02_train_weather", "start_from": f"{NETWORKS}_seed{PILOT_SEED}", "training_steps": TRAINING_STEPS,
              "validation_seed": VALIDATION_SEED, "choice_seed": CHOICE_SEED, "max_wind_knots": MAX_WIND_KNOTS,
              "max_payload_kg": MAX_PAYLOAD_KG, "jerk_weight": JERK_WEIGHT, "slide_s": SLIDE_S, "rows": rows}
    result_path = RESULTS_DIR / f"{run_name}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path)
