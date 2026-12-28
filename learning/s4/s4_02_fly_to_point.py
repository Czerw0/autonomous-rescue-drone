"""Stage 4, step 1: the network controls all four motors and learns to fly to a point in the air.

Run: uv run learning/s4/s4_02_fly_to_point.py
Three trainings run at the same time. The terminal shows their progress, and the 3D window shows the newest network
of the first training. The green ball is the target. Closing the window stops only the preview.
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
from live_preview import Progress
from envs.point_env import START_HEIGHT_M, PointEnv

# "best" continues the best earlier run (Karol's rule): training 0 from its seed 0, and so on. None trains from zero.
# The name of a run continues that run. The old files stay, the result is saved under a new name.
START_FROM = "best"
TRAINING_SEEDS = [0, 1, 2]
TRAINING_STEPS = 600_000
REPORT_EVERY_STEPS = 25_000
DRONES = 8  # each training collects data from 8 drones at once, so it sees more varied flights before each update
STEPS_PER_DRONE = 1024  # decisions of each drone before each update of the network
BATCH_SIZE = 256
START_LOG_STD = -1.0  # smaller random attempts at the start (0.37 instead of 1), otherwise a beginner only tumbles

VALIDATION_SEED = 40  # flights for comparing versions, not for the final exam
FLIGHTS = 100
MAX_TARGET_OFFSET_M = 2.0  # on each axis

# Karol's definition of a successful flight, as in stage 2, but with the distance in 3D: near the target
# at the latest 2 s + 1 s per metre after the start, and until the end of the flight.
MAX_ERROR_M = 0.10
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

PREVIEW_OFFSETS_M = [(2.0, 0.0, 0.0), (0.0, 2.0, 1.0), (-1.5, -1.5, 0.0), (1.0, -1.0, -1.5)]
PREVIEW_S = 6.0

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s4_02_fly_to_point"
MODELS_DIR = ROOT / "models" / "s4_02_fly_to_point"
SNAPSHOT_PATH = ROOT / "runs" / "s4_02_live.zip"  # the newest network for the 3D window


def best_run():
    """Return the earlier run with the most successful flights in total. When two are equal, the newer one wins."""
    best_name, best_successes = None, -1
    for path in sorted(RESULTS_DIR.glob("*.json")):  # the date is in the name, so the oldest comes first
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        has_networks = all((MODELS_DIR / f"{path.stem}_seed{seed}.zip").exists() for seed in TRAINING_SEEDS)
        successes = sum(row.get("successes", 0) for row in rows)
        if has_networks and successes >= best_successes:
            best_name, best_successes = path.stem, successes
    return best_name


def train_and_test(training_seed, run_name, start_from):
    torch.set_num_threads(1)  # each training uses one core, so they do not slow each other down
    drones = make_vec_env(PointEnv, DRONES, seed=training_seed, env_kwargs={"max_target_offset_m": MAX_TARGET_OFFSET_M})
    if start_from is None:
        model = PPO("MlpPolicy", drones, seed=training_seed, device="cpu", n_steps=STEPS_PER_DRONE, batch_size=BATCH_SIZE,
                    policy_kwargs={"log_std_init": START_LOG_STD})
    else:
        model = PPO.load(MODELS_DIR / f"{start_from}_seed{training_seed}.zip", env=drones, device="cpu")
        model.set_random_seed(100 + training_seed)  # new practice flights, not a repeat of the first training
    progress = Progress(f"training seed {training_seed}", TRAINING_STEPS, REPORT_EVERY_STEPS,
                        SNAPSHOT_PATH if training_seed == TRAINING_SEEDS[0] else None)
    model.learn(TRAINING_STEPS, callback=progress)
    model.save(MODELS_DIR / f"{run_name}_seed{training_seed}.zip")
    print(f"training seed {training_seed}: finished, now {FLIGHTS} test flights", flush=True)

    env = PointEnv()
    rng = np.random.default_rng(VALIDATION_SEED)
    crashes, successes, final_errors_m, max_tilts_deg = 0, 0, [], []
    for offset_m in rng.uniform(-MAX_TARGET_OFFSET_M, MAX_TARGET_OFFSET_M, (FLIGHTS, 3)):
        observation = env.start_flight(offset_m)
        limit_s = BASE_TIME_S + TIME_PER_METRE_S * np.linalg.norm(offset_m)
        near_after_limit = True
        max_tilt_deg = 0.0
        crashed = finished = False
        while not (crashed or finished):
            action, _ = model.predict(observation, deterministic=True)
            observation, _, crashed, finished, _ = env.step(action)
            max_tilt_deg = max(max_tilt_deg, env.tilt_deg())
            if env.data.time >= limit_s and np.linalg.norm(env.target_offset_m()) > MAX_ERROR_M:
                near_after_limit = False
        successes += near_after_limit and not crashed
        crashes += crashed
        max_tilts_deg.append(round(max_tilt_deg, 1))  # also from flights with a crash
        if not crashed:
            final_errors_m.append(float(np.linalg.norm(env.target_offset_m())))
    return {"training_seed": training_seed, "successes": int(successes), "crashes": crashes, "final_errors_m": [round(e, 4) for e in final_errors_m],
            "max_tilts_deg": max_tilts_deg}


def watch(is_training):
    """Fly the preview flights in turn with the newest network, at normal speed, as long as is_training() is True."""
    env = PointEnv()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 9
        viewer.cam.elevation = -15
        viewer.cam.lookat[:] = [0, 0, START_HEIGHT_M]
        flight_number = 0
        while viewer.is_running() and is_training():
            try:
                network = PPO.load(SNAPSHOT_PATH, device="cpu")
            except (FileNotFoundError, PermissionError):  # not saved yet, or being replaced right now
                time.sleep(0.2)
                continue
            observation = env.start_flight(PREVIEW_OFFSETS_M[flight_number % len(PREVIEW_OFFSETS_M)])
            flight_number += 1
            # The ball is only drawn, the drone cannot hit it.
            mujoco.mjv_initGeom(viewer.user_scn.geoms[0], type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.1, 0, 0],
                                pos=env.target_m, mat=np.eye(3).flatten(), rgba=[0.1, 0.8, 0.2, 0.6])
            viewer.user_scn.ngeom = 1

            crashed = False
            max_tilt_deg = 0.0
            wall_start_s = time.perf_counter()
            while env.data.time < PREVIEW_S and not crashed and viewer.is_running():
                action, _ = network.predict(observation, deterministic=True)
                observation, _, crashed, _, _ = env.step(action)
                max_tilt_deg = max(max_tilt_deg, env.tilt_deg())
                viewer.sync()
                ahead_s = env.data.time - (time.perf_counter() - wall_start_s)
                if ahead_s > 0:
                    time.sleep(ahead_s)
            ending = "CRASH" if crashed else f"{np.linalg.norm(env.target_offset_m()):.2f} m from the target"
            print(f"   3D window: network after {network.num_timesteps} steps, {ending} after {env.data.time:.1f} s,"
                  f" largest tilt {max_tilt_deg:.0f} deg", flush=True)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    for folder in (RESULTS_DIR, MODELS_DIR, SNAPSHOT_PATH.parent):
        folder.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.unlink(missing_ok=True)  # do not show a network from an older run
    run_name = f"s4_02_fly_to_point_{datetime.now():%Y%m%d_%H%M%S}"
    start_from = best_run() if START_FROM == "best" else START_FROM
    print(f"Training {len(TRAINING_SEEDS)} networks, start: {start_from or 'from zero'}", flush=True)
    with ProcessPoolExecutor(max_workers=len(TRAINING_SEEDS)) as pool:
        trainings = [pool.submit(train_and_test, seed, run_name, start_from) for seed in TRAINING_SEEDS]
        watch(is_training=lambda: not all(training.done() for training in trainings))
        rows = [training.result() for training in trainings]

    print("seed  successful  crashes     median final distance [cm]  largest final distance [cm]  median max tilt [deg]  largest tilt [deg]")
    for row in rows:
        errors_cm = 100 * np.array(row["final_errors_m"]) if row["final_errors_m"] else np.array([np.nan])
        print(f"{row['training_seed']:4}  {row['successes']:3} of {FLIGHTS}  {row['crashes']:3} of {FLIGHTS}  {np.median(errors_cm):19.1f}  {np.max(errors_cm):27.1f}"
              f"  {np.median(row['max_tilts_deg']):21.0f}  {np.max(row['max_tilts_deg']):18.0f}")
    print("Final distances are only from flights without a crash, tilts are from all flights.")

    result = {"experiment": "s4_02_fly_to_point", "validation_seed": VALIDATION_SEED, "training_steps": TRAINING_STEPS,
              "start_from": start_from,
              "drones": DRONES, "steps_per_drone": STEPS_PER_DRONE, "batch_size": BATCH_SIZE, "start_log_std": START_LOG_STD,
              "max_target_offset_m": MAX_TARGET_OFFSET_M, "speed_weight": PointEnv().speed_weight,
              "tilt_weight": PointEnv().tilt_weight, "rows": rows}
    result_path = RESULTS_DIR / f"{run_name}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path)
