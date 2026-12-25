"""Stage 1, stopping a rotation: push the drone into a forward tilt, then push the other way.

Run: uv run experiments/s1_04_stop_rotation.py
Close the 3D window to finish.

Timeline:
  0-1 s    rear motors stronger, front motors weaker (forward tilt)
  1-2 s    the opposite: front motors stronger, rear motors weaker
  from 2 s all motors equal
"""

import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

HOVER_THRUST_N = 3.2495625  # per motor
PUSH_N = 0.01  # change of thrust per motor in the first phase

# How strong the opposite push is: 1.0 = the same as the first push, 2.0 = twice as strong.
COUNTER_STRENGTH = 2.0

PUSH_ENDS_S = 1.0
COUNTER_ENDS_S = 2.0

START_HEIGHT_M = 5.0
PRINT_EVERY_S = 0.25
PRINT_UNTIL_S = 4.0
PAUSE_BEFORE_START_S = 2.0  # time to look at the window before the flight

SCENE_PATH = Path(__file__).parent.parent / "assets" / "skydio_x2" / "scene.xml"

# Motor order in the model file: rear right, rear left, front left, front right.
FORWARD_TILT = np.array([1, 1, -1, -1])

model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
data = mujoco.MjData(model)
data.qpos[2] = START_HEIGHT_M
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # View from the drone's right side: its front points to the right of the screen.
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -10
    viewer.cam.distance = 4
    # The camera flies along with the drone; the floor pattern shows the movement.
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = model.body("x2").id
    viewer.sync()
    time.sleep(PAUSE_BEFORE_START_S)

    print("time [s]  height [m]  forward [m]  forward tilt [deg]")
    dt_s = model.opt.timestep
    steps_per_print = round(PRINT_EVERY_S / dt_s)
    step = 0
    wall_start_s = time.perf_counter()

    while viewer.is_running():
        # Half a step of margin protects the comparisons from rounding of the clock.
        now_s = data.time + dt_s / 2

        if step % steps_per_print == 0 and data.time < PRINT_UNTIL_S + dt_s / 2:
            # Height part of the drone's forward axis: negative when the nose points down.
            nose_up = data.body("x2").xmat[6]
            tilt_deg = np.degrees(np.arcsin(np.clip(-nose_up, -1, 1)))
            print(f"{data.time:8.2f}  {data.qpos[2]:10.2f}  {data.qpos[0]:11.2f}  {tilt_deg:18.1f}")

        if now_s < PUSH_ENDS_S:
            push_n = PUSH_N
        elif now_s < COUNTER_ENDS_S:
            push_n = -PUSH_N * COUNTER_STRENGTH
        else:
            push_n = 0.0
        data.ctrl[:] = HOVER_THRUST_N + push_n * FORWARD_TILT

        mujoco.mj_step(model, data)
        step += 1
        viewer.sync()

        # The simulation runs faster than real time, so wait for the clock.
        ahead_s = data.time - (time.perf_counter() - wall_start_s)
        if ahead_s > 0:
            time.sleep(ahead_s)
