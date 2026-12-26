"""Stage 4: learning to fly smoothly through a route. The network sees the current target and 2 more points ahead.

Run: uv run learning/s4/s4_05_train_route.py
Every run continues the best networks so far. During the training the network is tested again and again, and the best moment
is saved, so a long or unlucky training cannot give back a worse network than the one it started from.
The final table compares every network before and after the training on the same 100 routes.
Closing the 3D window stops only the preview.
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

sys.path.append(str(Path(__file__).parent.parent))  # route_env.py is one folder up
from live_preview import Progress, draw_route
from route_env import CHECKPOINT_RADIUS_M, FINAL_RADIUS_M, JERK_WEIGHT, SLIDE_S, TARGETS, RouteEnv, random_route

FIRST_NETWORKS = "s4_05_train_route_20261226_184634"  # the best networks from before the best moment was saved
# The name of a run continues that run, "best" the newest run that saved its best moment, None trains from zero.
START_FROM = "s4_05_train_route_20261226_184634"  # all routes without a crash, better than the later runs
START_LOG_STD = -1.0  # size of the random attempts at the start, only for training from zero
TRAINING_SEEDS = [0, 1, 2]
TRAINING_STEPS = 1_000_000
REPORT_EVERY_STEPS = 50_000
DRONES = 8
STEPS_PER_DRONE = 1024
BATCH_SIZE = 256

VALIDATION_SEED = 60  # routes for comparing versions, not for the final exam
ROUTES = 100
INPUTS_WITH_LAST_ACTION = 28  # networks without the last action have 24 inputs
FINAL_HOLD_S = 1.0  # how long the drone must stay at the final target, as in s4_04
TILT_LIMIT_DEG = 45.0  # only counted, it does not decide about success
PREVIEW_SEED = 70

# Choosing the best moment of a training: among networks that fly enough routes, the one with the smoothest motors wins.
CHOICE_SEED = 61  # other routes than in the final table
CHOICE_ROUTES = 40
ENOUGH_SUCCESSES = 0.95

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s4_05_train_route"
MODELS_DIR = ROOT / "models" / "s4_05_train_route"
SNAPSHOT_PATH = ROOT / "runs" / "s4_05_live.zip"  # the newest network for the 3D window


def best_run():
    """Return the newest run that saved its best moment. Such a run is never worse than its start on the choice routes."""
    for path in sorted(RESULTS_DIR.glob("*.json"), reverse=True):  # the date is in the name, so the newest comes first
        saved_best_moment = "choice_seed" in json.loads(path.read_text(encoding="utf-8"))
        if saved_best_moment and all((MODELS_DIR / f"{path.stem}_seed{seed}.zip").exists() for seed in TRAINING_SEEDS):
            return path.stem
    return FIRST_NETWORKS


def add_inputs(old, new):
    """Copy a network into one that sees extra numbers at the end of the observation. It flies as before,
    because the new inputs start with zero weight."""
    old_weights, weights = old.policy.state_dict(), new.policy.state_dict()
    for name in weights:
        extra = weights[name].shape[-1] - old_weights[name].shape[-1]
        weights[name] = torch.nn.functional.pad(old_weights[name], (0, extra))  # adds columns of zeros when extra > 0
    new.policy.load_state_dict(weights)


def start_network(training_seed, start_from, drones):
    if start_from == "zero":
        return PPO("MlpPolicy", drones, seed=training_seed, device="cpu", n_steps=STEPS_PER_DRONE, batch_size=BATCH_SIZE,
                   policy_kwargs={"log_std_init": START_LOG_STD})
    path = MODELS_DIR / f"{start_from}_seed{training_seed}.zip"
    old = PPO.load(path, device="cpu")
    if old.observation_space.shape == drones.observation_space.shape:
        model = PPO.load(path, env=drones, device="cpu")
    else:
        model = PPO("MlpPolicy", drones, device="cpu", n_steps=STEPS_PER_DRONE, batch_size=BATCH_SIZE)
        add_inputs(old, model)
    model.set_random_seed(int(time.time()) % 100_000 + training_seed)  # new practice routes in every continued run
    return model


def test_network(model, seed=VALIDATION_SEED, routes=ROUTES):
    env = RouteEnv(see_last_action=model.observation_space.shape[0] == INPUTS_WITH_LAST_ACTION)
    rng = np.random.default_rng(seed)
    flights, jumps = [], []  # jumps: change of the motor settings in the first decision after a checkpoint
    for _ in range(routes):
        just_passed = False
        observation = env.start_route(random_route(rng))
        done_s, in_zone_since_s, max_tilt_deg, checkpoint_speeds_m_s = None, None, 0.0, []
        crashed = finished = False
        while not (crashed or finished) and done_s is None:
            passed_before, reached_before = just_passed, env.reached
            action, _ = model.predict(observation, deterministic=True)
            observation, _, crashed, finished, _ = env.step(action)
            max_tilt_deg = max(max_tilt_deg, env.tilt_deg())
            if passed_before:
                jumps.append(env.action_change)
            just_passed = env.reached > reached_before
            if just_passed:
                checkpoint_speeds_m_s.append(float(np.linalg.norm(env.velocity_m_s())))
            if env.reached == TARGETS - 1 and np.linalg.norm(env.target_offset_m()) <= FINAL_RADIUS_M:
                in_zone_since_s = env.data.time if in_zone_since_s is None else in_zone_since_s
                if env.data.time - in_zone_since_s >= FINAL_HOLD_S - 1e-6 and not crashed:
                    done_s = env.data.time
            else:
                in_zone_since_s = None
        flights.append({"done_s": done_s, "crashed": crashed, "max_tilt_deg": max_tilt_deg, "speeds": checkpoint_speeds_m_s})
    times_s = [flight["done_s"] for flight in flights if flight["done_s"] is not None]
    speeds_m_s = [speed for flight in flights for speed in flight["speeds"]]
    return {
        "successes": len(times_s),
        "crashes": sum(flight["crashed"] for flight in flights),
        "median_time_s": round(float(np.median(times_s)), 2) if times_s else None,
        "median_checkpoint_speed_m_s": round(float(np.median(speeds_m_s)), 2) if speeds_m_s else None,
        "mean_motor_jump": round(float(np.mean(jumps)), 3) if jumps else None,
        "median_max_tilt_deg": round(float(np.median([flight["max_tilt_deg"] for flight in flights])), 1),
        "routes_above_tilt_limit": sum(flight["max_tilt_deg"] > TILT_LIMIT_DEG for flight in flights),
    }


class KeepBest(Progress):
    """Progress messages, and a test of the network at every report. The best network so far stays in model_path."""

    def __init__(self, *settings, model_path):
        super().__init__(*settings)
        self.model_path = model_path
        self.best_score = None
        self.best_step = 0
        self.tested_reports = 0

    def score(self):
        test = test_network(self.model, CHOICE_SEED, CHOICE_ROUTES)
        enough = test["successes"] >= ENOUGH_SUCCESSES * CHOICE_ROUTES
        return (enough, -test["mean_motor_jump"] if enough else test["successes"]), test

    def keep_if_best(self):
        score, test = self.score()
        is_best = self.best_score is None or score > self.best_score
        if is_best:
            self.best_score, self.best_step = score, self.num_timesteps - self.start_steps
            self.model.save(self.model_path)
        print(f"{self.name:20} {self.num_timesteps - self.start_steps:7} steps, test: {test['successes']} of {CHOICE_ROUTES} routes,"
              f" motor jump {test['mean_motor_jump'] or np.nan:.2f}{'  <- best so far' if is_best else ''}", flush=True)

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


def train_and_test(training_seed, run_name, start_from):
    torch.set_num_threads(1)  # each training uses one core, so they do not slow each other down
    drones = make_vec_env(RouteEnv, DRONES, seed=100 + training_seed)
    model = start_network(training_seed, start_from, drones)
    before = test_network(model)
    model_path = MODELS_DIR / f"{run_name}_seed{training_seed}.zip"
    progress = KeepBest(f"training seed {training_seed}", TRAINING_STEPS, REPORT_EVERY_STEPS,
                        SNAPSHOT_PATH if training_seed == TRAINING_SEEDS[0] else None, model_path=model_path)
    model.learn(TRAINING_STEPS, callback=progress)
    print(f"training seed {training_seed}: finished, best after {progress.best_step} steps, now {ROUTES} test routes", flush=True)
    best = PPO.load(model_path, device="cpu")
    return {"training_seed": training_seed, "best_step": progress.best_step, "before": before, "after": test_network(best)}


def watch(is_training):
    """Fly preview routes with the newest network, at normal speed, as long as is_training() is True."""
    env = RouteEnv()
    rng = np.random.default_rng(PREVIEW_SEED)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # the camera follows the drone
        viewer.cam.trackbodyid = env.model.body("x2").id
        viewer.cam.distance = 8
        viewer.cam.elevation = -20
        while viewer.is_running() and is_training():
            try:
                network = PPO.load(SNAPSHOT_PATH, device="cpu")
            except (FileNotFoundError, PermissionError):  # not saved yet, or being replaced right now
                time.sleep(0.2)
                continue
            route = random_route(rng)
            observation = env.start_route(route)
            draw_route(viewer, route)
            crashed = finished = False
            wall_start_s = time.perf_counter()
            while not (crashed or finished) and viewer.is_running() and is_training():
                action, _ = network.predict(observation, deterministic=True)
                observation, _, crashed, finished, _ = env.step(action)
                viewer.sync()
                ahead_s = env.data.time - (time.perf_counter() - wall_start_s)
                if ahead_s > 0:
                    time.sleep(ahead_s)
            print(f"   3D window: network after {network.num_timesteps} steps, {env.reached} of {TARGETS - 1} checkpoints"
                  f"{', CRASH' if crashed else ''}", flush=True)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    for folder in (RESULTS_DIR, MODELS_DIR, SNAPSHOT_PATH.parent):
        folder.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.unlink(missing_ok=True)  # do not show a network from an older run
    run_name = f"s4_05_train_route_{datetime.now():%Y%m%d_%H%M%S}"
    start_from = "zero" if START_FROM is None else best_run() if START_FROM == "best" else START_FROM
    print(f"Training {len(TRAINING_SEEDS)} networks, start: {start_from}", flush=True)
    with ProcessPoolExecutor(max_workers=len(TRAINING_SEEDS)) as pool:
        trainings = [pool.submit(train_and_test, seed, run_name, start_from) for seed in TRAINING_SEEDS]
        watch(is_training=lambda: not all(training.done() for training in trainings))
        rows = [training.result() for training in trainings]

    print("seed          full routes  crashes  median time [s]  speed at checkpoint [m/s]  motor jump  median max tilt [deg]  above 45 deg")
    for row in rows:
        for moment in ("before", "after"):
            test = row[moment]
            print(f"{row['training_seed']:4}  {moment:6}  {test['successes']:4} of {ROUTES}  {test['crashes']:7}  {test['median_time_s'] or np.nan:15.1f}"
                  f"  {test['median_checkpoint_speed_m_s'] or np.nan:25.2f}  {test['mean_motor_jump'] or np.nan:10.2f}  {test['median_max_tilt_deg']:21.0f}  {test['routes_above_tilt_limit']:12}")

    result = {"experiment": "s4_05_train_route", "validation_seed": VALIDATION_SEED, "training_steps": TRAINING_STEPS,
              "start_from": start_from, "choice_seed": CHOICE_SEED,
              "checkpoint_radius_m": CHECKPOINT_RADIUS_M, "slide_s": SLIDE_S, "jerk_weight": JERK_WEIGHT, "see_last_action": RouteEnv().see_last_action,
              "speed_weight": RouteEnv().speed_weight,
              "tilt_weight": RouteEnv().tilt_weight, "rows": rows}
    result_path = RESULTS_DIR / f"{run_name}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path)
