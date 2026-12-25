"""Stage 1, tilt: the Skydio X2 with a separate constant thrust for each motor.

Run: uv run experiments/s1_03_tilt.py
Close the 3D window to finish.
"""

import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

HOVER_THRUST_N = 3.2495625  # per motor

# Change of thrust against hover, in newtons. Seen from above, front = +x, left = +y.
FRONT_LEFT_N = -0.01
FRONT_RIGHT_N = -0.01
REAR_LEFT_N = 0.01
REAR_RIGHT_N = 0.01

# After this time all motors return to hover thrust. None = the change lasts the whole flight.
EQUAL_MOTORS_AFTER_S = 1.0

START_HEIGHT_M = 5.0
PRINT_EVERY_S = 0.25
PRINT_UNTIL_S = 3.0
PAUSE_BEFORE_START_S = 2.0  # time to look at the window before the flight

SCENE_PATH = Path(__file__).parent.parent / "assets" / "skydio_x2" / "scene.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
data = mujoco.MjData(model)
data.qpos[2] = START_HEIGHT_M
# The order comes from the model file: rear right, rear left, front left, front right.
data.ctrl[:] = HOVER_THRUST_N + np.array(
    [REAR_RIGHT_N, REAR_LEFT_N, FRONT_LEFT_N, FRONT_RIGHT_N]
)
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    # View from the drone's right side: its front points to the right of the screen.
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -10
    viewer.cam.distance = 30
    viewer.cam.lookat[:] = [0, 0, 3.5]
    viewer.sync()
    time.sleep(PAUSE_BEFORE_START_S)

    print("time [s]  height [m]  forward [m]  left [m]  tilt from level [deg]")
    steps_per_print = round(PRINT_EVERY_S / model.opt.timestep)
    step = 0
    wall_start_s = time.perf_counter()

    while viewer.is_running():
        if step % steps_per_print == 0 and data.time < PRINT_UNTIL_S + model.opt.timestep / 2:
            forward_m, left_m, height_m = data.qpos[:3]
            # Last element of the rotation matrix = cosine of the angle between
            # the drone's "up" and the world's "up".
            up_cos = data.body("x2").xmat[8]
            tilt_deg = np.degrees(np.arccos(np.clip(up_cos, -1, 1)))
            print(f"{data.time:8.2f}  {height_m:10.2f}  {forward_m:11.2f}  {left_m:8.2f}  {tilt_deg:21.1f}")

        if EQUAL_MOTORS_AFTER_S is not None and data.time >= EQUAL_MOTORS_AFTER_S:
            data.ctrl[:] = HOVER_THRUST_N

        mujoco.mj_step(model, data)
        step += 1
        viewer.sync()

        # The simulation runs faster than real time, so wait for the clock.
        ahead_s = data.time - (time.perf_counter() - wall_start_s)
        if ahead_s > 0:
            time.sleep(ahead_s)
