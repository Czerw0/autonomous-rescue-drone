"""Stage 3 final exam: the three networks from s3_06 against Karol's PID, on exactly the flights of the stage 2 exam.

Run: uv run learning/s3/s3_07_final_exam.py
Run it once. Do not change the networks after seeing the result.
At the end the 3D window shows how the first network flies the flights that the PID failed.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from envs.altitude_env import FLIGHT_S, HOVER_THRUST_N, AltitudeEnv
from live_preview import fly_in_window

SEED = 20  # the seed of s2_07_final_exam, never used for training or choosing the networks
FLIGHTS = 100
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 8.0
MAX_PAYLOAD_KG = 1.0
PASS_SUCCESSES = 95  # from the plan
SHOW_S = 6.0

# Karol's definition of a successful flight, the same as in stage 2.
MAX_ERROR_M = 0.10
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

# Karol's PID from s2_07_final_exam.
KP_N_PER_M, KI_N_PER_M_S, KD_N_S_PER_M = 30.0, 18.0, 12.325
I_ZONE_M = 1.0
MOTORS = 4

ROOT = Path(__file__).parent.parent
RESULTS_DIR = ROOT / "results" / "s3_07_final_exam"
NETWORK_PATHS = sorted((ROOT / "models" / "s3_06_full_thrust").glob("*.zip"))[-3:]  # the newest run


def fly_pid(env, start_m, target_m, payload_kg):
    env.start_flight(start_m, target_m, payload_kg)
    data, dt_s = env.data, env.model.opt.timestep
    times_s, heights_m, error_sum_m_s = [], [], 0.0
    for _ in range(round(FLIGHT_S / dt_s) + 1):
        times_s.append(data.time)
        heights_m.append(float(data.qpos[2]))
        error_m = target_m - data.qpos[2]
        if abs(error_m) < I_ZONE_M:
            error_sum_m_s += error_m * dt_s
        correction_n = KP_N_PER_M * error_m + KI_N_PER_M_S * error_sum_m_s - KD_N_S_PER_M * data.qvel[2]
        data.ctrl[:] = HOVER_THRUST_N + correction_n / MOTORS
        mujoco.mj_step(env.model, data)
    return np.array(times_s), np.array(heights_m)


def fly_network(env, network, start_m, target_m, payload_kg):
    # The network decides every 5 physics steps, as in training, but the height is recorded at every step, as for the PID.
    steps_per_decision = env.physics_steps
    env.physics_steps = 1
    observation = env.start_flight(start_m, target_m, payload_kg)
    times_s, heights_m = [0.0], [start_m]
    for step in range(round(FLIGHT_S / env.model.opt.timestep)):
        if step % steps_per_decision == 0:
            action, _ = network.predict(observation, deterministic=True)
        observation, _, _, _, _ = env.step(action)
        times_s.append(env.data.time)
        heights_m.append(float(env.data.qpos[2]))
    env.physics_steps = steps_per_decision
    return np.array(times_s), np.array(heights_m)


env = AltitudeEnv(see_last_action=True, full_thrust=True)
rng = np.random.default_rng(SEED)
starts_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
targets_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
payloads_kg = rng.uniform(0.0, MAX_PAYLOAD_KG, FLIGHTS)
flights = [(float(s), float(t), float(p)) for s, t, p in zip(starts_m, targets_m, payloads_kg)]

networks = [PPO.load(path, device="cpu") for path in NETWORK_PATHS]
pilots = {"PID": lambda *flight: fly_pid(env, *flight)}
for path, network in zip(NETWORK_PATHS, networks):
    pilots["network " + path.stem.split("_")[-1]] = lambda *flight, network=network: fly_network(env, network, *flight)

result = {"experiment": "s3_07_final_exam", "seed": SEED, "networks": [path.name for path in NETWORK_PATHS], "pilots": {}}
fig, axes = plt.subplots(1, len(pilots), figsize=(5 * len(pilots), 4.5), sharey=True)
for ax, (name, pilot) in zip(axes, pilots.items()):
    rows = []
    for number, (start_m, target_m, payload_kg) in enumerate(flights, start=1):
        times_s, heights_m = pilot(start_m, target_m, payload_kg)
        errors_m = np.abs(target_m - heights_m)
        limit_s = BASE_TIME_S + TIME_PER_METRE_S * abs(target_m - start_m)
        success = bool(np.all(errors_m[times_s >= limit_s] <= MAX_ERROR_M))
        outside = errors_m > MAX_ERROR_M
        rows.append({
            "start_m": round(start_m, 3), "target_m": round(target_m, 3), "payload_kg": round(payload_kg, 3),
            "success": success,
            "time_to_target_s": round(float(times_s[outside][-1]), 2) if outside.any() else 0.0,
            "overshoot_m": round(max(0.0, float(np.max((heights_m - target_m) * np.sign(target_m - start_m)))), 3),
            "final_error_m": round(float(errors_m[-1]), 4),
        })
        ax.plot(times_s, target_m - heights_m, color="tab:green" if success else "tab:red", alpha=0.3, linewidth=0.8)
        if number % 25 == 0:
            print(f"{name:14} {number:3} of {FLIGHTS} flights, successful so far: {sum(row['success'] for row in rows)}", flush=True)
    hits = sum(row["success"] for row in rows)
    result["pilots"][name] = {"successes": hits, "rows": rows}
    ax.axhspan(-MAX_ERROR_M, MAX_ERROR_M, color="gray", alpha=0.4)
    ax.set_title(f"{name}: {hits} of {FLIGHTS}")
    ax.set_xlabel("time [s]")
    ax.set_xlim(0, 8)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("error [m]")
fig.tight_layout()

print("\npilot          successful  time to target [s]  largest overshoot [m]  median final error [cm]")
for name, pilot_result in result["pilots"].items():
    rows = pilot_result["rows"]
    print(f"{name:14} {pilot_result['successes']:3} of {FLIGHTS}"
          f"  {np.median([row['time_to_target_s'] for row in rows]):18.2f}"
          f"  {max(row['overshoot_m'] for row in rows):21.2f}"
          f"  {100 * np.median([row['final_error_m'] for row in rows]):23.1f}")
print(f"Needed by a network: {PASS_SUCCESSES}")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
result_path = RESULTS_DIR / f"s3_07_final_exam_{datetime.now():%Y%m%d_%H%M%S}.json"
result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
fig.savefig(result_path.with_suffix(".png"), dpi=120)
print("Saved:", result_path)

failed_by_pid = [flight for flight, row in zip(flights, result["pilots"]["PID"]["rows"]) if not row["success"]]
if failed_by_pid:
    print("\n3D window: the first network flies the flights that the PID failed")
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 12
        viewer.cam.elevation = -5
        viewer.cam.lookat[:] = [0, 0, 5]
        for start_m, target_m, payload_kg in failed_by_pid:
            print(f"   from {start_m:.2f} m to {target_m:.2f} m, payload {payload_kg:.2f} kg", flush=True)
            fly_in_window(viewer, env, networks[0], (start_m, target_m, payload_kg), SHOW_S)
plt.show()
