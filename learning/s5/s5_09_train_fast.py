"""Stage 5: learning to fly fast, with Karol's rewards from envs/glide_env.py.

Run: uv run learning/s5/s5_09_train_fast.py          the training and the final tests
     uv run learning/s5/s5_09_train_fast.py window   only the 3D window, for a training that runs in another terminal
     uv run learning/s5/s5_09_train_fast.py check    the same in about a minute, only to see that everything works
Three trainings continue the pilot. Half of the drones practise fast ways, half practise landings in gusts.
Again and again each network flies 60 fast ways and 60 landings, and its best moment is saved.
At the end the pilot and the new networks are compared on new flights. The best one also flies from the hospital to the hills.
The 3D window shows the first training on fast ways. Closing it stops only the preview.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import mujoco
import mujoco.viewer
import numpy as np
import torch
from s5_02_train_weather import BATCH_SIZE, DRONES, ROOT, STEPS_PER_DRONE, KeepBest, add_inputs, fly_landing, landings
from s5_04_gusts import WindWindow
from s5_06_wait_in_gusts import PILOT, load_pilot
from s5_08_fly_to_hills import FIRST_WORLD, fly, prepare
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.glide_env import CRASH_REWARD, FAST_CRASH_REWARD, LANDING_REWARD, LEADS_M, SMOOTH_WEIGHT, FastEnv, NewLandingEnv, random_way
from envs.landing_env import random_landing_route
from envs.point_env import DECISION_EVERY_S
from envs.weather import MAX_GUST_KNOTS, random_gusts, random_weather
from live_preview import draw_route

CHECK = "check" in sys.argv
TRAINING_SEEDS = [0, 1, 2]
TRAINING_STEPS = 20_000 if CHECK else 2_000_000
REPORT_EVERY_STEPS = 10_000 if CHECK else 100_000
FAST_DRONES = DRONES // 2  # the other half practises landings
PRACTICE_SEED = 41
TEST_LEAD_M = 2.0  # the pilot flew 3.9 m/s with it, the goal is at least 3 m/s
END_OF_WAY_M = 1.0  # closer to the end than this counts as arrived

CHOICE_SEED = 116  # flights only for choosing the best moment of a training
CHOICE_FLIGHTS = 6 if CHECK else 60  # of each kind
VALIDATION_SEED = 117  # flights of the final table
FLIGHTS = 10 if CHECK else 200
WORLDS = 4 if CHECK else 100  # the same worlds as in s5_08. The exam of the stage gets other ones.
LANDING_GUST_KNOTS = 20.0
PREVIEW_SEED = 118
PREVIEW_PAUSE_S = 1.0

# What counts as success, agreed with Karol before the training.
MAX_WAY_CRASHES = 0.05  # 3 of 60
MIN_LANDINGS = 0.925  # 185 of 200, gusts +20 knots
MIN_ARRIVED = 0.95
MIN_SPEED_M_S = 3.0

OUTPUT = ROOT / "runs" / "s5_09_check" if CHECK else ROOT
RESULTS_DIR = OUTPUT / "results" / "s5_09_train_fast"
MODELS_DIR = OUTPUT / "models" / "s5_09_train_fast"
SNAPSHOT_PATH = ROOT / "runs" / "s5_09_live.zip"  # the newest network for the 3D window


def fly_way(env, network, observation, window=None):
    """One fast way after env.start_way()."""
    crashed = finished = arrived = False
    wall_start_s, accelerations_m_s2 = time.perf_counter(), []
    while not (crashed or finished or arrived):
        observation, _, crashed, finished, _ = env.step(network.predict(observation, deterministic=True)[0])
        arrived = not crashed and env.along_m[-1] - env.done_m < END_OF_WAY_M
        accelerations_m_s2.append(env.acceleration_m_s2)
        if window is not None:
            if not window.is_running():
                break
            window.sync()
            time.sleep(max(0.0, env.data.time - (time.perf_counter() - wall_start_s)))
    return {"result": "crashed" if crashed else "arrived" if arrived else "too slow", "time_s": round(float(env.data.time), 2),
            "flown_m": round(env.done_m, 1), "acceleration_m_s2": round(float(np.mean(accelerations_m_s2)), 2)}


def start_random_way(env, rng, lead_m):
    return env.start_way(random_way(rng), lead_m, random_weather(rng), rng.uniform(0.0, MAX_GUST_KNOTS), random_gusts(rng))


def test_ways(network, seed, flights):
    env, rng = FastEnv(see_last_action=True), np.random.default_rng(seed)
    return [fly_way(env, network, start_random_way(env, rng, TEST_LEAD_M)) for _ in range(flights)]


def test_landings(network, seed, flights, gust_knots=None):
    """gust_knots=None: a random strength of the gusts in every flight, as in the training."""
    env, rng = NewLandingEnv(wait_in_gusts=True, see_last_action=True), np.random.default_rng(seed)
    results = []
    for _ in range(flights):
        route, weather, gusts, random_knots = random_landing_route(rng), random_weather(rng), random_gusts(rng), rng.uniform(0.0, MAX_GUST_KNOTS)
        env.set_gusts(*weather, random_knots if gust_knots is None else gust_knots, gusts)
        results.append(fly_landing(env, network, route))
    return results


def count(flights, result):
    return sum(flight["result"] == result for flight in flights)


class KeepBestFast(KeepBest):
    """The best moment has the most arrivals on fast ways and landings together."""

    def keep_if_best(self):
        steps = self.num_timesteps - self.start_steps
        ways = count(test_ways(self.model, CHOICE_SEED, CHOICE_FLIGHTS), "arrived")
        landed = landings(test_landings(self.model, CHOICE_SEED, CHOICE_FLIGHTS))
        self.curve.append([steps, ways, landed])
        is_best = ways + landed > self.best_landings
        if is_best:
            self.best_landings, self.best_step = ways + landed, steps
            self.model.save(self.model_path)
        print(f"{self.name:20} {steps:7} steps, test: {ways} of {CHOICE_FLIGHTS} fast ways, {landed} of {CHOICE_FLIGHTS} landings"
              f"{'  best' if is_best else ''}", flush=True)


def make_drone(number):
    env = FastEnv(see_last_action=True) if number < FAST_DRONES else NewLandingEnv(wait_in_gusts=True, see_last_action=True)
    return Monitor(env)


def train(training_seed, run_name):
    torch.set_num_threads(1)  # each training uses one core, so they do not slow each other down
    drones = DummyVecEnv([lambda number=number: make_drone(number) for number in range(DRONES)])
    drones.seed(1000 * (training_seed + PRACTICE_SEED))
    model = PPO("MlpPolicy", drones, seed=training_seed, device="cpu", n_steps=STEPS_PER_DRONE, batch_size=BATCH_SIZE)
    add_inputs(load_pilot(), model)
    progress = KeepBestFast(f"training seed {training_seed}", TRAINING_STEPS, REPORT_EVERY_STEPS,
                            SNAPSHOT_PATH if training_seed == TRAINING_SEEDS[0] else None, see_last_action=True,
                            model_path=MODELS_DIR / f"{run_name}_seed{training_seed}.zip")
    model.learn(TRAINING_STEPS, callback=progress)
    return {"training_seed": training_seed, "best_step": progress.best_step, "best_choice": progress.best_landings, "curve": progress.curve}


def load(training_seed, run_name):
    """training_seed "pilot" means the network from before this training."""
    torch.set_num_threads(1)
    return load_pilot() if training_seed == "pilot" else PPO.load(MODELS_DIR / f"{run_name}_seed{training_seed}.zip", device="cpu")


def final_ways(training_seed, run_name):
    return test_ways(load(training_seed, run_name), VALIDATION_SEED, FLIGHTS)


def final_landings(training_seed, run_name):
    return test_landings(load(training_seed, run_name), VALIDATION_SEED, FLIGHTS, LANDING_GUST_KNOTS)


def final_world(training_seed, run_name, world):
    env, goal_m = prepare(world, "bad")
    env.lead_m = TEST_LEAD_M
    return {"world": world, **fly(env, load(training_seed, run_name), goal_m)}


def speed_m_s(flights):
    good = [flight for flight in flights if flight["result"] == "arrived"]
    return float(np.median([flight["flown_m"] / flight["time_s"] for flight in good])) if good else 0.0


class FollowWindow(WindWindow):
    """The camera looks straight at the drone. MuJoCo's own tracking looked far above it: it uses the centre of mass, which is
    wrong when only the mass of the body was changed for the payload, and 200 m above the ground the error was about 40 m."""

    def sync(self):
        self.viewer.cam.lookat[:] = self.env.position_m()
        super().sync()


def watch(is_training):
    """Fly fast ways with the newest network, at normal speed, as long as is_training() is True."""
    env, rng = FastEnv(see_last_action=True), np.random.default_rng(PREVIEW_SEED)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 5
        viewer.cam.elevation = -15
        while viewer.is_running() and is_training():
            try:
                network = PPO.load(SNAPSHOT_PATH, device="cpu")
            except (FileNotFoundError, PermissionError):  # not saved yet, or being replaced right now
                time.sleep(0.2)
                continue
            observation = start_random_way(env, rng, TEST_LEAD_M)
            draw_route(viewer, env.route[1:], env.route[0])
            flight = fly_way(env, network, observation, FollowWindow(viewer, env))
            print(f"   3D window: network after {network.num_timesteps} steps, wind {env.weather[0]:.0f} knots, gusts +{env.gust_knots:.0f},"
                  f" payload {env.weather[2]:.1f} kg: {flight['result']}, {flight['flown_m'] / flight['time_s']:.1f} m/s", flush=True)
            time.sleep(PREVIEW_PAUSE_S)


if __name__ == "__main__":  # needed on Windows, because every process imports this file again
    if "window" in sys.argv:
        watch(lambda: True)
        sys.exit()
    for folder in (RESULTS_DIR, MODELS_DIR, SNAPSHOT_PATH.parent):
        folder.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.unlink(missing_ok=True)  # do not show a network from an older run
    run_name = f"s5_09_train_fast_{datetime.now():%Y%m%d_%H%M%S}"
    print(f"Training {len(TRAINING_SEEDS)} networks, {TRAINING_STEPS} steps each", flush=True)
    with ProcessPoolExecutor(max_workers=10) as pool:
        trainings = [pool.submit(train, seed, run_name) for seed in TRAINING_SEEDS]
        if not CHECK:
            watch(lambda: not all(training.done() for training in trainings))
        rows = [{"training_seed": "pilot", "best_step": 0, "curve": []}] + [training.result() for training in trainings]
        print(f"Training finished, now {FLIGHTS} fast ways and {FLIGHTS} landings for every network", flush=True)
        tests = [(pool.submit(final_ways, row["training_seed"], run_name), pool.submit(final_landings, row["training_seed"], run_name)) for row in rows]
        for row, (ways, landed) in zip(rows, tests):
            row["ways"], row["landings"] = ways.result(), landed.result()

        # Chosen by the flights of the training, not by the final table, so the final table stays an honest test.
        best = max(rows[1:], key=lambda row: row["best_choice"])
        print(f"Now {WORLDS} worlds for the pilot and for network {best['training_seed']}", flush=True)
        world_tests = {row["training_seed"]: [pool.submit(final_world, row["training_seed"], run_name, FIRST_WORLD + number) for number in range(WORLDS)]
                       for row in (rows[0], best)}
        for row in (rows[0], best):
            row["worlds"] = [flight.result() for flight in world_tests[row["training_seed"]]]

    print(f"\nFast ways and landings (gusts +{LANDING_GUST_KNOTS:.0f} knots), {FLIGHTS} each:")
    print("network  best step  arrived  crashed  too slow  speed [m/s]  acceleration [m/s2]  landings")
    for row in rows:
        ways = row["ways"]
        print(f"{row['training_seed']:>7}  {row['best_step']:9}  {count(ways, 'arrived'):7}  {count(ways, 'crashed'):7}  {count(ways, 'too slow'):8}"
              f"  {speed_m_s(ways):11.2f}  {np.mean([flight['acceleration_m_s2'] for flight in ways]):19.2f}  {landings(row['landings']):8}")
    print(f"\nFrom the hospital to the hills in bad weather, {WORLDS} worlds:")
    print("network  arrived  speed [m/s]  failures")
    for row in (rows[0], best):
        failures = [flight["result"] for flight in row["worlds"] if flight["result"] != "arrived"]
        reasons = ", ".join(f"{failures.count(reason)} {reason}" for reason in sorted(set(failures))) or "none"
        print(f"{row['training_seed']:>7}  {count(row['worlds'], 'arrived'):7}  {speed_m_s(row['worlds']):11.2f}  {reasons}")

    goals = {
        f"crashes on fast ways at most {MAX_WAY_CRASHES:.0%}": count(best["ways"], "crashed") <= MAX_WAY_CRASHES * FLIGHTS,
        f"landings at least {MIN_LANDINGS:.1%}": landings(best["landings"]) >= MIN_LANDINGS * FLIGHTS,
        f"arrived in the hills at least {MIN_ARRIVED:.0%}": count(best["worlds"], "arrived") >= MIN_ARRIVED * WORLDS,
        f"speed in the hills at least {MIN_SPEED_M_S} m/s": speed_m_s(best["worlds"]) >= MIN_SPEED_M_S,
    }
    print(f"\nGoals for network {best['training_seed']}:")
    for goal, reached in goals.items():
        print(f"  {'yes' if reached else 'NO ':3}  {goal}")

    result = {"experiment": "s5_09_train_fast", "start_from": PILOT, "training_steps": TRAINING_STEPS, "practice_seed": PRACTICE_SEED,
              "choice_seed": CHOICE_SEED, "choice_flights": CHOICE_FLIGHTS, "validation_seed": VALIDATION_SEED, "first_world": FIRST_WORLD,
              "leads_m": LEADS_M, "test_lead_m": TEST_LEAD_M, "decision_every_s": DECISION_EVERY_S, "smooth_weight": SMOOTH_WEIGHT,
              "landing_reward": LANDING_REWARD, "crash_penalty": CRASH_REWARD, "extra_fast_crash_penalty": FAST_CRASH_REWARD,
              "best_network": best["training_seed"], "goals": {goal: bool(reached) for goal, reached in goals.items()}, "rows": rows}
    result_path = RESULTS_DIR / f"{run_name}.json"
    result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("Saved:", result_path)
