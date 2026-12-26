"""Stage 2, memory: P plus I plus D. The controller adds up the error over time to find the missing thrust.

Run: uv run experiments/s2_05_pid_controller.py
The drone flies for 30 s, then the height plot and the numbers are saved in experiments/results.
"""

import json
import math
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer

GRID_STEP = 0.01
KP_GRID_N_PER_M = 5.63
KD_GRID_N_S_PER_M = 3.27
KI_GRID_N_PER_M_S = 3.10
PAYLOAD_KG = 0.5  # the controller must not use this value
TARGET_HEIGHT_M = 5.0
START_HEIGHT_M = 4.0
HOVER_THRUST_N = 3.2495625  # per motor
MOTORS = 4
FLIGHT_S = 10.0
PRINT_EVERY_S = 0.5
PAUSE_BEFORE_START_S = 2.0  # time to look at the window before the flight

ROOT = Path(__file__).parent.parent
SCENE_PATH = ROOT / "assets" / "skydio_x2" / "scene.xml"
RESULTS_DIR = ROOT / "experiments" / "results"


def motor_thrust_n(height_m, vertical_speed_m_s, error_sum_m_s,
                   kp_n_per_m, kd_n_s_per_m, ki_n_per_m_s):
    """Return the thrust of ONE motor in newtons."""
    error_m = TARGET_HEIGHT_M - height_m
    p_correction_n = kp_n_per_m * error_m
    d_correction_n = kd_n_s_per_m * (-vertical_speed_m_s)
    i_correction_n = ki_n_per_m_s * error_sum_m_s
    correction_n = p_correction_n + d_correction_n + i_correction_n
    total_thrust_n = HOVER_THRUST_N * MOTORS + correction_n
    return total_thrust_n / MOTORS


def simulate(model, kp_n_per_m, kd_n_s_per_m, ki_n_per_m_s):
    """Run one PID combination and return height data and its tracking score."""
    data = mujoco.MjData(model)
    data.qpos[2] = START_HEIGHT_M
    mujoco.mj_forward(model, data)

    dt_s = model.opt.timestep
    steps = round(FLIGHT_S / dt_s)
    error_sum_m_s = 0.0
    times_s = []
    heights_m = []

    for _ in range(steps + 1):
        height_m = float(data.qpos[2])
        times_s.append(float(data.time))
        heights_m.append(height_m)

        error_sum_m_s += (TARGET_HEIGHT_M - height_m) * dt_s
        data.ctrl[:] = motor_thrust_n(
            height_m,
            float(data.qvel[2]),
            error_sum_m_s,
            kp_n_per_m,
            kd_n_s_per_m,
            ki_n_per_m_s,
        )
        mujoco.mj_step(model, data)

    if not heights_m or not all(math.isfinite(height) for height in heights_m):
        return times_s, heights_m, float("inf")

    iae_m_s = sum(abs(TARGET_HEIGHT_M - height) * dt_s for height in heights_m)
    overshoot_m = max(0.0, max(heights_m) - TARGET_HEIGHT_M)
    last_steps = round(3.0 / dt_s)
    steady_error_m = sum(
        abs(TARGET_HEIGHT_M - height)
        for height in heights_m[-last_steps:]
    ) / last_steps
    final_error_m = abs(TARGET_HEIGHT_M - heights_m[-1])
    score = iae_m_s + 2.0 * overshoot_m + 3.0 * steady_error_m + 2.0 * final_error_m
    return times_s, heights_m, score


model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
model.body("x2").mass[0] += PAYLOAD_KG

# Use the fixed PID gains below.
KP_N_PER_M = 5.63
KD_N_S_PER_M = 3.27
KI_N_PER_M_S = 3.10

print(f"PID gains: Kp={KP_N_PER_M:.2f}, Kd={KD_N_S_PER_M:.2f}, Ki={KI_N_PER_M_S:.2f}")

# Fly the best combination in the viewer.
data = mujoco.MjData(model)
data.qpos[2] = START_HEIGHT_M
mujoco.mj_forward(model, data)

times_s, heights_m = [], []
dt_s = model.opt.timestep
error_sum_m_s = 0.0
steps = round(FLIGHT_S / dt_s)
steps_per_print = round(PRINT_EVERY_S / dt_s)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance = 6
    viewer.cam.elevation = -5
    viewer.cam.lookat[:] = [0, 0, TARGET_HEIGHT_M]
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[0],
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.6, 0.005, 0],
        pos=[0, 0, TARGET_HEIGHT_M],
        mat=[1, 0, 0, 0, 1, 0, 0, 0, 1],
        rgba=[0.1, 0.8, 0.2, 0.35],
    )
    viewer.user_scn.ngeom = 1
    viewer.sync()
    time.sleep(PAUSE_BEFORE_START_S)

    print("time [s]  height [m]  vertical speed [m/s]")
    wall_start_s = time.perf_counter()
    for step in range(steps + 1):
        if not viewer.is_running():
            break

        height_m = float(data.qpos[2])
        times_s.append(float(data.time))
        heights_m.append(height_m)
        if step % steps_per_print == 0:
            print(f"{data.time:8.1f}  {height_m:10.2f}  {data.qvel[2]:20.2f}")

        error_sum_m_s += (TARGET_HEIGHT_M - height_m) * dt_s
        data.ctrl[:] = motor_thrust_n(
            height_m,
            float(data.qvel[2]),
            error_sum_m_s,
            KP_N_PER_M,
            KD_N_S_PER_M,
            KI_N_PER_M_S,
        )
        mujoco.mj_step(model, data)
        viewer.sync()

        ahead_s = data.time - (time.perf_counter() - wall_start_s)
        if ahead_s > 0:
            time.sleep(ahead_s)

if len(times_s) < steps + 1:
    raise SystemExit("Window closed before the end of the flight, nothing saved.")

RESULTS_DIR.mkdir(exist_ok=True)
result_path = RESULTS_DIR / f"s2_05_pid_controller_{datetime.now():%Y%m%d_%H%M%S}.json"
result = {
    "experiment": "s2_05_pid_controller_grid_search",
    "seed": None,
    "payload_kg": PAYLOAD_KG,
    "kp_grid_n_per_m": KP_GRID_N_PER_M,
    "kd_grid_n_s_per_m": KD_GRID_N_S_PER_M,
    "ki_grid_n_per_m_s": KI_GRID_N_PER_M_S,
    "kp_n_per_m": KP_N_PER_M,
    "kd_n_s_per_m": KD_N_S_PER_M,
    "ki_n_per_m_s": KI_N_PER_M_S,
    "grid_search_score": best_score,
    "top_5": [
        {"score": score, "kp": kp, "kd": kd, "ki": ki}
        for score, kp, kd, ki in search_results[:5]
    ],
    "start_height_m": START_HEIGHT_M,
    "target_height_m": TARGET_HEIGHT_M,
    "times_s": [round(t, 3) for t in times_s],
    "heights_m": [round(float(height), 4) for height in heights_m],
}
result_path.write_text(json.dumps(result), encoding="utf-8")

plt.figure(figsize=(9, 4.5))
plt.plot(times_s, heights_m, label="drone")
plt.axhline(TARGET_HEIGHT_M, color="green", linestyle="--", label="target")
plt.xlabel("time [s]")
plt.ylabel("height [m]")
plt.title(
    f"Best PID, payload {PAYLOAD_KG} kg, "
    f"Kp={KP_N_PER_M:.2f}, Kd={KD_N_S_PER_M:.2f}, Ki={KI_N_PER_M_S:.2f}"
)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(result_path.with_suffix(".png"), dpi=120)
print("Saved:", result_path)
plt.show()
