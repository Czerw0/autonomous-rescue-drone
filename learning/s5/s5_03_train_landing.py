"""Stage 5: learning real landings in a steady wind and with a payload, with Karol's reward for landing.

Run: uv run learning/s5/s5_03_train_landing.py
In s5_02 the networks practised routes in the air, and their landings got worse. Now every practice flight ends on the ground.
Version A sees its last 4 motor settings, version B does not. Each continues its own best network from s5_02, three times.
The 3D window shows version A. Closing it stops only the preview.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import torch
from s5_02_train_weather import (BATCH_SIZE, CHOICE_SEED, DRONES, FLIGHTS, ROOT, STEPS_PER_DRONE, TRAINING_SEEDS, VERSIONS,
                                 KeepBest, add_inputs, landings, test_network, watch)
from s5_02_train_weather import MODELS_DIR as START_DIR
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from envs.route_env import SLIDE_S
from envs.weather import MAX_PAYLOAD_KG, MAX_WIND_KNOTS, WeatherLandingEnv

START_FROM = {"A": "s5_02_train_weather_20261227_150148_A_seed2", "B": "s5_02_train_weather_20261227_150148_B_seed2"}
TRAINING_STEPS = 1_000_000
REPORT_EVERY_STEPS = 100_000
# New flights: the start networks were chosen on seed 101, so on those flights they would look too good.
VALIDATION_SEED = 104

RESULTS_DIR = ROOT / "results" / "s5_03_train_landing"
MODELS_DIR = ROOT / "models" / "s5_03_train_landing"
SNAPSHOT_PATH = ROOT / "runs" / "s5_03_live.zip"  # the newest network for the 3D window


def test_both(network, version):
    return {"weather": test_network(network, VERSIONS[version], VALIDATION_SEED, FLIGHTS),
            "calm": test_network(network, VERSIONS[version], VALIDATION_SEED, FLIGHTS, calm=True)}


def test_start(version):
    """The network before this training, on the same flights."""
    torch.set_num_threads(1)
    network = PPO.load(START_DIR / f"{START_FROM[version]}.zip", device="cpu")
    return {"version": version, "training_seed": None, "best_step": 0, "curve": [], **test_both(network, version)}


def train_and_test(version, training_seed, run_name):
    torch.set_num_threads(1)  # each training uses one core, so they do not slow each other down
    see_last_action = VERSIONS[version]
    drones = make_vec_env(WeatherLandingEnv, DRONES, seed=1000 * (training_seed + 11), env_kwargs={"see_last_action": see_last_action})
    model = PPO("MlpPolicy", drones, seed=training_seed, device="cpu", n_steps=STEPS_PER_DRONE, batch_size=BATCH_SIZE)
    add_inputs(PPO.load(START_DIR / f"{START_FROM[version]}.zip", device="cpu"), model)
    model_path = MODELS_DIR / f"{run_name}_{version}_seed{training_seed}.zip"
    shown = version == "A" and training_seed == TRAINING_SEEDS[0]
    progress = KeepBest(f"version {version}, seed {training_seed}", TRAINING_STEPS, REPORT_EVERY_STEPS,
                        SNAPSHOT_PATH if shown else None, see_last_action=see_last_action, model_path=model_path)
    model.learn(TRAINING_STEPS, callback=progress)
    best = PPO.load(model_path, device="cpu")
    return {"version": version, "training_seed": training_seed, "best_step": progress.best_step, "curve": progress.curve,
            **test_both(best, version)}


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    for folder in (RESULTS_DIR, MODELS_DIR, SNAPSHOT_PATH.parent):
        folder.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.unlink(missing_ok=True)  # do not show a network from an older run
    run_name = f"s5_03_train_landing_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"Training {len(VERSIONS)} x {len(TRAINING_SEEDS)} networks, wind 0-{MAX_WIND_KNOTS:.0f} knots,"
          f" payload 0-{MAX_PAYLOAD_KG:.0f} kg", flush=True)
    with ProcessPoolExecutor(max_workers=len(VERSIONS) * (len(TRAINING_SEEDS) + 1)) as pool:
        starts = [pool.submit(test_start, version) for version in VERSIONS]
        trainings = [pool.submit(train_and_test, version, seed, run_name) for version in VERSIONS for seed in TRAINING_SEEDS]
        watch(lambda: not all(training.done() for training in trainings), SNAPSHOT_PATH)
        rows = [job.result() for job in starts + trainings]

    print("version  seed   best step  landings in weather  landings in calm air  failures in weather")
    for row in rows:
        failures = [flight["result"] for flight in row["weather"] if flight["result"] != "landed"]
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        seed = "start" if row["training_seed"] is None else row["training_seed"]
        print(f"{row['version']:7}  {seed:>5}  {row['best_step']:9}  {landings(row['weather']):12} of {FLIGHTS}"
              f"  {landings(row['calm']):13} of {FLIGHTS}  {reasons}")

    result = {"experiment": "s5_03_train_landing", "start_from": START_FROM, "training_steps": TRAINING_STEPS,
              "validation_seed": VALIDATION_SEED, "choice_seed": CHOICE_SEED, "max_wind_knots": MAX_WIND_KNOTS,
              "max_payload_kg": MAX_PAYLOAD_KG, "slide_s": SLIDE_S, "rows": rows}
    result_path = RESULTS_DIR / f"{run_name}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path)
