"""Stage 2, final exam: the tuned controllers on 100 new random flights with an unknown payload.

Run: uv run experiments/s2_07_final_exam.py
Run it once. Do not change the gains after seeing the result: tune in s2_06, then use a new seed here.
There is no 3D window. The table is printed, the plot and the numbers are saved in experiments/results.
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

SEED = 20  # never used for tuning
FLIGHTS = 100
FLIGHT_S = 15.0
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 8.0  # range for both start and target

# Karol's definition of a successful flight, fixed before the exam.
MAX_ERROR_M = 0.10
BASE_TIME_S = 2.0
TIME_PER_METRE_S = 1.0

MIN_PAYLOAD_KG, MAX_PAYLOAD_KG = 0.0, 1.0  # the controllers must not use the payload

I_ZONE_M = 1.0  # I adds up the error only this close to the target
HOVER_THRUST_N = 3.2495625  # per motor
MOTORS = 4
VERBOSE = True  # print every validated flight and its result

ROOT = Path(__file__).parent.parent
SCENE_PATH = ROOT / "assets" / "skydio_x2" / "scene.xml"
RESULTS_DIR = ROOT / "experiments" / "results"


def is_success(times_s, heights_m, target_m):
    """Return True if the flight meets Karol's definition of success."""
    time_limit = BASE_TIME_S + TIME_PER_METRE_S * abs(target_m - heights_m[0])
    gap_error = np.abs(target_m - heights_m)
    return np.all(gap_error[times_s >= time_limit] <= MAX_ERROR_M)


def check_is_success():
    """Four made-up flights from 4 m to 5 m, or back, with known answers."""
    t = np.arange(0, FLIGHT_S, 0.01)
    cases = [
        ("reaches the target at 2.5 s and stays", np.where(t < 2.5, 4.0, 5.0), 5.0, True),
        ("reaches the target too late, at 3.5 s", np.where(t < 3.5, 4.0, 5.0), 5.0, False),
        ("leaves the target at 14 s", np.where((t < 2.5) | (t > 14), 4.0, 5.0), 5.0, False),
        ("flies down, on time", np.where(t < 2.5, 5.0, 4.0), 4.0, True),
    ]
    for name, heights_m, target_m, expected in cases:
        if bool(is_success(t, heights_m, target_m)) != expected:
            raise SystemExit(f"is_success is wrong for: {name}. Expected {expected}.")
    print("is_success passes the 4 checks.")


def fly(start_m, target_m, payload_kg, kp, ki, kd):
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    model.body("x2").mass[0] += payload_kg
    data = mujoco.MjData(model)
    data.qpos[2] = start_m
    mujoco.mj_forward(model, data)
    times_s, heights_m = [], []
    dt_s = model.opt.timestep
    error_sum_m_s = 0.0
    for _ in range(round(FLIGHT_S / model.opt.timestep) + 1):
        times_s.append(data.time)
        heights_m.append(data.qpos[2])
        error_m = target_m - data.qpos[2]
        if abs(error_m) < I_ZONE_M:
            error_sum_m_s += error_m * dt_s
        correction_n = kp * error_m + ki * error_sum_m_s - kd * data.qvel[2]
        data.ctrl[:] = HOVER_THRUST_N + correction_n / MOTORS
        mujoco.mj_step(model, data)
    return np.array(times_s), np.array(heights_m)


check_is_success()
# Frozen after tuning in s2_06: (Kp, Ki, Kd)
CONTROLLERS = {
    "PD": (3.0, 0.0, 4.0),
    "PID": (30, 18.0, 12.325),
}

rng = np.random.default_rng(SEED)
starts_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
targets_m = rng.uniform(MIN_HEIGHT_M, MAX_HEIGHT_M, FLIGHTS)
payloads_kg = rng.uniform(MIN_PAYLOAD_KG, MAX_PAYLOAD_KG, FLIGHTS)

result = {
    "experiment": "s2_07_final_exam",
    "seed": SEED,
    "flights": FLIGHTS,
    "flight_s": FLIGHT_S,
    "max_error_m": MAX_ERROR_M,
    "base_time_s": BASE_TIME_S,
    "time_per_metre_s": TIME_PER_METRE_S,
    "payload_range_kg": [MIN_PAYLOAD_KG, MAX_PAYLOAD_KG],
    "i_zone_m": I_ZONE_M,
    "controllers": {},
}
fig, axes = plt.subplots(1, len(CONTROLLERS), figsize=(12, 4.5), sharey=True)

print("controller  successful flights")
for ax, (name, (kp, ki, kd)) in zip(axes, CONTROLLERS.items()):
    rows = []
    for start_m, target_m, payload_kg in zip(starts_m, targets_m, payloads_kg):
        times_s, heights_m = fly(start_m, target_m, payload_kg, kp, ki, kd)
        success = bool(is_success(times_s, heights_m, target_m))
        rows.append({
            "start_m": round(float(start_m), 3),
            "target_m": round(float(target_m), 3),
            "payload_kg": round(float(payload_kg), 3),
            "success": success,
            "final_error_m": round(float(target_m - heights_m[-1]), 4),
        })
        ax.plot(times_s, target_m - heights_m, color="tab:green" if success else "tab:red", alpha=0.3, linewidth=0.8)
    hits = sum(row["success"] for row in rows)
    result["controllers"][name] = {"kp_n_per_m": kp, "ki_n_per_m_s": ki, "kd_n_s_per_m": kd, "successes": hits, "rows": rows}
    print(f"{name:10}  {hits} of {FLIGHTS}")

    ax.axhspan(-MAX_ERROR_M, MAX_ERROR_M, color="gray", alpha=0.4)
    ax.set_title(f"{name}: {hits} of {FLIGHTS} (green = success)")
    ax.set_xlabel("time [s]")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("error [m]")
fig.tight_layout()

RESULTS_DIR.mkdir(exist_ok=True)
result_path = RESULTS_DIR / f"s2_07_final_exam_{datetime.now():%Y%m%d_%H%M%S}.json"
result_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
fig.savefig(result_path.with_suffix(".png"), dpi=120)
print("Saved:", result_path)
plt.show()
