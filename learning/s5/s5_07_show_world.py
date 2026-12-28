"""Stage 5: look at a generated world in the 3D window. The drone stands on the roof of the hospital, nothing flies yet.

Run: uv run learning/s5/s5_07_show_world.py      world number 1
     uv run learning/s5/s5_07_show_world.py 5    any other number gives another world
Mouse: left button turns, right button moves, the wheel zooms. Light green = meadow, dark green = forest,
grey = rock, dark grey = street, blue = river, brown = swamp. The white building with an H on the roof is the hospital.
"""

import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))  # the folder envs is one folder up
from envs.world import FOREST, HILLS_FULL_M, MEADOW, ROCK, SWAMP, World

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
world = World(seed)
hills = world.zone[:, world.x_m > HILLS_FULL_M]
share = {name: round(100 * float(np.mean(hills == zone))) for name, zone in (("meadow", MEADOW), ("forest", FOREST), ("rock", ROCK), ("swamp", SWAMP))}
print(f"World {seed}, hills: {share['meadow']}% meadow, {share['forest']}% forest, {share['rock']}% rock, {share['swamp']}% swamp, {len(world.trees)} trees, {len(world.buildings)} buildings,"
      f" {world.height_m.max():.0f} m from the lowest to the highest point", flush=True)

model = world.model()
data = mujoco.MjData(model)
data.qpos[:3] = world.start_m + [0.0, 0.0, 0.08]
mujoco.mj_forward(model, data)
with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0.0, 0.0, 10.0]
    viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 330.0, -30.0, 50.0
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.02)
