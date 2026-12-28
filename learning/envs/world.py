"""Stage 5: a generated world. The same seed always gives the same world.

From west to east: a flat town with the hospital, flat meadows with a river and swamps, then hills with forest and rocks.
Karol's decision: the drone starts from the roof of the hospital and flies from the town to the hills.
"""

import io

import mujoco
import numpy as np
from PIL import Image

from envs.point_env import SCENE_PATH

LENGTH_M, WIDTH_M = 400.0, 200.0  # along x (west to east) and y, the middle of the world is x = 0, y = 0
TOWN_END_M = -80.0  # x, the town lies west of this line
HILLS_START_M, HILLS_FULL_M = -40.0, 40.0  # x, between them the flat ground slowly turns into hills
CELL_M = 1.0  # distance between two measured heights
# Hills are a sum of smooth waves: (distance between hills, height), from large to small.
WAVES_M = [(80.0, 60.0), (30.0, 14.0), (10.0, 1.5)]

# Rules of the zones, starting values proposed by Claude. Karol decides about them.
ROCK_SLOPE_DEG = 35.0  # steeper ground is rock
MEADOW_SLOPE_DEG = 15.0  # clearings are only on ground flatter than this
CLEARING_SHARE = 0.5  # part of the flat ground without trees
PEAK_SHARE = 0.1  # no trees on the highest 10% of the world
TREES_PER_HECTARE = 100.0
MIN_TREE_DISTANCE_M = 3.0
TREE_HEIGHT_M = (8.0, 15.0)

# The river winds from south to north through the meadows. The swamps are flat, but the drone must not land there.
RIVER_X_M, RIVER_BEND_M = -60.0, 16.0  # middle of the river and the width of its bends
RIVER_WIDTH_M, BANK_M = 10.0, 4.0
RIVER_DEPTH_M, WATER_LEVEL_M = 2.0, -0.7
SWAMP_SLOPE_DEG = 10.0  # swamps are only on ground flatter than this
SWAMP_NEAR_RIVER_M = 22.0  # from the middle of the river
SWAMP_LOW_SHARE = 0.15  # and in the hills on the lowest 15% of the ground
SWAMP_SHARE = 0.6  # part of these places that is really a swamp

# The town: square blocks with streets between them, one building in every block.
BLOCK_M, STREET_M = 32.0, 8.0
BUILDING_SIDE_M = (12.0, 22.0)
BUILDING_HEIGHT_M = (6.0, 18.0)
FLOOR_M = 3.0
HOSPITAL_SIZE_M = (26.0, 18.0, 15.0)  # it stands in a random block, another one in every world (Karol's decision)

MEADOW, FOREST, ROCK, STREET, WATER, SWAMP = 0, 1, 2, 3, 4, 5
COLORS = np.array([[104, 128, 66], [58, 82, 46], [104, 100, 95], [82, 84, 88], [60, 84, 96], [84, 76, 48]])
WALLS = [[0.78, 0.72, 0.62, 1], [0.70, 0.52, 0.42, 1], [0.66, 0.68, 0.70, 1], [0.80, 0.78, 0.74, 1]]


def smooth_step(part):
    """From 0 to 1, flat at both ends."""
    part = np.clip(part, 0.0, 1.0)
    return part * part * (3.0 - 2.0 * part)


def smooth_noise(rng, x_m, y_m, wave_m):
    """Random numbers from 0 to 1 that change slowly. Every wave_m a new random value, smooth in between."""
    rows, columns = (y_m - y_m[0]) / wave_m, (x_m - x_m[0]) / wave_m
    knots = rng.random((int(rows[-1]) + 2, int(columns[-1]) + 2))
    down, left = rows.astype(int), columns.astype(int)
    part_y, part_x = smooth_step(rows - down)[:, None], smooth_step(columns - left)
    along_y = knots[down] * (1 - part_y) + knots[down + 1] * part_y
    return along_y[:, left] * (1 - part_x) + along_y[:, left + 1] * part_x


class World:
    """Arrays are indexed [row, column] = [y, x], as MuJoCo wants them."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.x_m = np.arange(-LENGTH_M / 2, LENGTH_M / 2 + CELL_M / 2, CELL_M)
        self.y_m = np.arange(-WIDTH_M / 2, WIDTH_M / 2 + CELL_M / 2, CELL_M)
        hills_m = sum(high_m * smooth_noise(rng, self.x_m, self.y_m, wave_m) for wave_m, high_m in WAVES_M)
        hills_m -= hills_m.min()
        self.height_m = hills_m * smooth_step((self.x_m - HILLS_START_M) / (HILLS_FULL_M - HILLS_START_M))
        bends = smooth_noise(rng, self.x_m, self.y_m, 50.0)[:, :1] - 0.5  # one number for every y
        self.river_distance_m = np.abs(self.x_m - RIVER_X_M - RIVER_BEND_M * bends)  # from the middle of the river
        self.height_m = self.height_m - RIVER_DEPTH_M * smooth_step((RIVER_WIDTH_M / 2 + BANK_M / 2 - self.river_distance_m) / BANK_M)
        rise_y, rise_x = np.gradient(self.height_m, CELL_M)
        self.slope_deg = np.degrees(np.arctan(np.hypot(rise_x, rise_y)))
        self.zone = self.choose_zones(smooth_noise(rng, self.x_m, self.y_m, 25.0), smooth_noise(rng, self.x_m, self.y_m, 15.0))
        self.buildings = self.build_town(rng)  # x, y, side along x, side along y, height, the first one is the hospital
        self.trees = self.plant_trees(rng)  # x, y, ground height, height of the tree
        hospital = self.buildings[0]
        self.start_m = np.array([hospital[0], hospital[1], hospital[4]])  # the middle of the roof of the hospital

    def choose_zones(self, clearing_noise, swamp_noise):
        zone = np.full(self.height_m.shape, FOREST)
        flat = self.slope_deg < MEADOW_SLOPE_DEG
        clearing = clearing_noise < np.quantile(clearing_noise, CLEARING_SHARE)
        zone[flat & clearing] = MEADOW
        low_m, peak_m = np.quantile(self.height_m[:, self.x_m > HILLS_FULL_M], [SWAMP_LOW_SHARE, 1.0 - PEAK_SHARE])
        zone[self.height_m > peak_m] = MEADOW
        zone[self.slope_deg > ROCK_SLOPE_DEG] = ROCK
        wet = (self.river_distance_m < SWAMP_NEAR_RIVER_M) | ((self.x_m > HILLS_FULL_M) & (self.height_m < low_m))
        zone[wet & (self.slope_deg < SWAMP_SLOPE_DEG) & (swamp_noise < np.quantile(swamp_noise, SWAMP_SHARE))] = SWAMP
        zone[self.height_m < WATER_LEVEL_M] = WATER
        town = self.x_m < TOWN_END_M
        street_x = (self.x_m + LENGTH_M / 2) % (BLOCK_M + STREET_M) < STREET_M
        street_y = (self.y_m + WIDTH_M / 2) % (BLOCK_M + STREET_M) < STREET_M
        zone[:, town] = MEADOW  # lawns around the buildings
        zone[(street_x | street_y[:, None]) & town] = STREET
        return zone

    def build_town(self, rng):
        buildings = []
        step_m = BLOCK_M + STREET_M
        columns, rows = int((TOWN_END_M + LENGTH_M / 2) / step_m), int(WIDTH_M / step_m)
        hospital_block = (rng.integers(columns), rng.integers(rows))
        for column in range(columns):
            for row in range(rows):
                x_m = -LENGTH_M / 2 + STREET_M + BLOCK_M / 2 + column * step_m
                y_m = -WIDTH_M / 2 + STREET_M + BLOCK_M / 2 + row * step_m
                if (column, row) == hospital_block:
                    buildings.insert(0, (x_m, y_m, *HOSPITAL_SIZE_M))
                else:
                    floors = round(rng.uniform(*BUILDING_HEIGHT_M) / FLOOR_M)
                    buildings.append((x_m, y_m, *rng.uniform(*BUILDING_SIDE_M, 2), floors * FLOOR_M))
        return np.array(buildings)

    def cell(self, x_m, y_m):
        return round((y_m + WIDTH_M / 2) / CELL_M), round((x_m + LENGTH_M / 2) / CELL_M)

    def ground_m(self, x_m, y_m):
        return float(self.height_m[self.cell(x_m, y_m)])

    def plant_trees(self, rng):
        trees = []
        for _ in range(int(TREES_PER_HECTARE * LENGTH_M * WIDTH_M / 10_000)):
            x_m, y_m = rng.uniform(1 - LENGTH_M / 2, LENGTH_M / 2 - 1), rng.uniform(1 - WIDTH_M / 2, WIDTH_M / 2 - 1)
            too_close = any(np.hypot(x_m - tree[0], y_m - tree[1]) < MIN_TREE_DISTANCE_M for tree in trees)
            if self.zone[self.cell(x_m, y_m)] == FOREST and not too_close:
                trees.append((x_m, y_m, self.ground_m(x_m, y_m), rng.uniform(*TREE_HEIGHT_M)))
        return np.array(trees).reshape(-1, 4)

    def picture(self):
        """Colours of the ground, darker where the slope faces away from the light."""
        rise_y, rise_x = np.gradient(self.height_m, CELL_M)
        light = np.clip(1.0 + 0.35 * (rise_x + rise_y), 0.55, 1.3)
        return np.clip(COLORS[self.zone] * light[..., None], 0, 255).astype(np.uint8)

    def model(self):
        """The drone and this world in one MuJoCo model. The drone can hit the ground, the buildings, the trunks and the crowns."""
        spec = mujoco.MjSpec.from_file(str(SCENE_PATH))
        spec.delete(spec.geom("floor"))
        bottom_m, range_m = float(self.height_m.min()), float(np.ptp(self.height_m))
        rows, columns = self.height_m.shape
        spec.add_hfield(name="ground", nrow=rows, ncol=columns, size=[LENGTH_M / 2, WIDTH_M / 2, range_m, 5.0],
                        userdata=((self.height_m - bottom_m) / range_m).flatten())
        image = io.BytesIO()
        Image.fromarray(self.picture()[::-1]).resize((2048, 1024)).save(image, "PNG")  # a picture starts at the top row
        spec.assets = {**spec.assets, "ground.png": image.getvalue()}
        spec.add_texture(name="ground", type=mujoco.mjtTexture.mjTEXTURE_2D, file="ground.png")
        material = spec.add_material(name="ground")
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ground"
        spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="ground", material="ground",
                                pos=[0, 0, bottom_m])
        # One flat sheet of water. It is lower than the meadows, so it shows only in the river. Touching it is a collision too.
        spec.worldbody.add_geom(name="water", type=mujoco.mjtGeom.mjGEOM_BOX, size=[RIVER_BEND_M / 2 + RIVER_WIDTH_M, WIDTH_M / 2, 0.05],
                                pos=[RIVER_X_M, 0, WATER_LEVEL_M - 0.05], rgba=[0.16, 0.40, 0.58, 0.85])
        for x_m, y_m, ground_m, tree_m in self.trees:
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.2, 0.2 * tree_m, 0],
                                    pos=[x_m, y_m, ground_m + 0.2 * tree_m], rgba=[0.36, 0.25, 0.16, 1])
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.15 * tree_m, 0.15 * tree_m, 0.375 * tree_m],
                                    pos=[x_m, y_m, ground_m + 0.625 * tree_m], rgba=[0.13, 0.33, 0.16, 1])
        self.add_buildings(spec)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 800
        spec.visual.map.zfar = 2000.0 / 0.05  # far view, counted in sizes of the drone
        return spec.compile()

    def add_buildings(self, spec):
        box, only_drawn = mujoco.mjtGeom.mjGEOM_BOX, {"contype": 0, "conaffinity": 0}
        for number, (x_m, y_m, side_x_m, side_y_m, high_m) in enumerate(self.buildings):
            hospital = number == 0
            wall = [0.93, 0.94, 0.95, 1] if hospital else WALLS[number % len(WALLS)]
            spec.worldbody.add_geom(name=f"building{number}", type=box, size=[side_x_m / 2, side_y_m / 2, high_m / 2],
                                    pos=[x_m, y_m, high_m / 2], rgba=wall)
            for floor in range(round(high_m / FLOOR_M)):  # a dark strip of windows on every floor
                spec.worldbody.add_geom(type=box, size=[side_x_m / 2 + 0.03, side_y_m / 2 + 0.03, 0.55],
                                        pos=[x_m, y_m, (floor + 0.55) * FLOOR_M], rgba=[0.20, 0.28, 0.36, 1], **only_drawn)
        x_m, y_m, roof_m = self.start_m  # the helipad: a grey disc with a white H, flat on the roof
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[5.0, 0.01, 0], pos=[x_m, y_m, roof_m],
                                rgba=[0.25, 0.30, 0.38, 1], **only_drawn)
        for offset_x_m, offset_y_m, half_x_m, half_y_m in ((-1.3, 0, 0.3, 2.2), (1.3, 0, 0.3, 2.2), (0, 0, 1.3, 0.3)):
            spec.worldbody.add_geom(type=box, size=[half_x_m, half_y_m, 0.015], pos=[x_m + offset_x_m, y_m + offset_y_m, roof_m],
                                    rgba=[1, 1, 1, 1], **only_drawn)
