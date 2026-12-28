"""Stage 5: the map the drone builds during the flight, and the search for a way on it. No learning here.

Before the start the drone knows the ground and the buildings, as from public maps. It does not know the trees.
It finds them with a laser scanner, writes them into the map and plans again when they block the way.
"""

import heapq

import mujoco
import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter1d

from envs.world import LENGTH_M, WIDTH_M

CUBE_M = 2.0
BOTTOM_M, TOP_M = -4.0, 100.0  # heights of the map above the town. The top is below the legal 120 m above the ground.
UNKNOWN, FREE, OCCUPIED = 0, 1, 2

SCAN_RANGE_M = 25.0
SCAN_ANGLES_DEG = np.arange(0, 360, 5), np.linspace(-60, 45, 15)  # around the drone, and down to up

# Prices of the way, the careful version. Karol decides about them.
MARGIN_M = 3.0  # from the middle of the drone to the nearest occupied cube, closer is forbidden
COMFORT_M = 7.0  # closer than this every metre costs more
NEAR_PRICE = 3.0  # extra price of a metre right at the margin, it falls to 0 at COMFORT_M
UNKNOWN_PRICE = 0.5  # extra price of a metre through a cube that nobody has seen yet
CLIMB_PRICE = 1.0  # extra price of every metre up
# How strongly the search is pulled towards the target. With 1 the way is the cheapest possible, but at the start nearly all
# cubes are unknown and cost 1.5, so the search would check most of the map. With 1.5 it is fast and a little less exact.
PULL = 1.0 + UNKNOWN_PRICE
POINT_STEP_M = 1.5  # distance between the points given to the pilot, as in its training


class Map:
    def __init__(self, world):
        self.shape = tuple(int(size_m / CUBE_M) for size_m in (LENGTH_M, WIDTH_M, TOP_M - BOTTOM_M))
        self.corner_m = np.array([-LENGTH_M / 2, -WIDTH_M / 2, BOTTOM_M])
        self.cubes = np.full(self.shape, UNKNOWN, dtype=np.uint8)
        middle_z_m = BOTTOM_M + CUBE_M * (np.arange(self.shape[2]) + 0.5)
        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                rows, columns = slice(2 * j, 2 * j + 3), slice(2 * i, 2 * i + 3)  # the heights are 1 m apart
                self.cubes[i, j, middle_z_m - CUBE_M / 2 < world.height_m[rows, columns].max()] = OCCUPIED
        for x_m, y_m, side_x_m, side_y_m, high_m in world.buildings:
            low = self.cube([x_m - side_x_m / 2, y_m - side_y_m / 2, 0.0])
            high = self.cube([x_m + side_x_m / 2, y_m + side_y_m / 2, high_m - 0.01])
            self.cubes[tuple(slice(a, b + 1) for a, b in zip(low, high))] = OCCUPIED
        self.measure_distances()

    def cube(self, point_m):
        return tuple(np.clip(((np.asarray(point_m) - self.corner_m) / CUBE_M).astype(int), 0, np.array(self.shape) - 1))

    def cubes_of(self, points_m):
        numbers = np.floor((points_m - self.corner_m) / CUBE_M).astype(int)
        inside = np.all((numbers >= 0) & (numbers < self.shape), axis=1)
        return numbers[inside]

    def middle_m(self, cube):
        return self.corner_m + CUBE_M * (np.asarray(cube) + 0.5)

    def measure_distances(self):
        """From the middle of every cube to the middle of the nearest occupied one."""
        self.distance_m = distance_transform_edt(self.cubes != OCCUPIED) * CUBE_M

    def add_scan(self, position_m, ends_m, hits):
        """Cubes on the way of a ray are free, the cube where it ended is occupied. Returns True when something new was found."""
        for part in np.arange(0.0, 1.0, CUBE_M / 2 / SCAN_RANGE_M):
            i, j, k = self.cubes_of(position_m + part * (ends_m - position_m)).T
            self.cubes[i, j, k] = np.maximum(self.cubes[i, j, k], FREE)  # occupied stays occupied
        found = self.cubes_of(ends_m[hits])
        found = found[self.cubes[tuple(found.T)] != OCCUPIED]
        if len(found) == 0:
            return False
        self.cubes[tuple(found.T)] = OCCUPIED
        # Distances only near the new cubes, the whole map would take too long. Farther than COMFORT_M they change nothing.
        edge = int(COMFORT_M / CUBE_M) + 1
        near = tuple(slice(max(0, low - edge), high + edge + 1) for low, high in zip(found.min(axis=0), found.max(axis=0)))
        self.distance_m[near] = np.minimum(self.distance_m[near], distance_transform_edt(self.cubes[near] != OCCUPIED) * CUBE_M)
        return True

    def way_is_free(self, points_m, margin_m=MARGIN_M):
        """Checks a broken line every half a metre."""
        for from_m, to_m in zip(points_m[:-1], points_m[1:]):
            steps = max(2, int(np.linalg.norm(to_m - from_m) / 0.5) + 1)
            i, j, k = self.cubes_of(from_m + np.linspace(0, 1, steps)[:, None] * (to_m - from_m)).T
            if np.any(self.distance_m[i, j, k] < margin_m):
                return False
        return True


class Scanner:
    """A laser scanner on the drone. No noise yet."""

    def __init__(self, model):
        around, up = np.radians(SCAN_ANGLES_DEG[0]), np.radians(SCAN_ANGLES_DEG[1])
        self.directions = np.array([[np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)] for b in up for a in around])
        self.drone = model.body("x2").id

    def scan(self, model, data):
        rays = len(self.directions)
        geoms, distances_m = np.zeros(rays, np.int32), np.zeros(rays)
        position_m = data.qpos[:3].copy()
        mujoco.mj_multiRay(model, data, position_m, self.directions.flatten(), np.ones(6, np.uint8), 1, self.drone, geoms,
                           distances_m, None, rays, SCAN_RANGE_M)
        hits = (geoms >= 0) & (distances_m <= SCAN_RANGE_M)
        lengths_m = np.where(hits, distances_m, SCAN_RANGE_M)
        return position_m, position_m + self.directions * lengths_m[:, None], hits


NEIGHBOURS = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]


def cube_prices(drone_map):
    """Price of one metre in every cube."""
    near = np.clip((COMFORT_M - drone_map.distance_m) / (COMFORT_M - MARGIN_M), 0.0, None)
    return 1.0 + UNKNOWN_PRICE * (drone_map.cubes == UNKNOWN) + NEAR_PRICE * near


def find_way(drone_map, from_m, to_m):
    """A*: returns a cheap line of cube middles, or None when there is no way."""
    start, goal = drone_map.cube(from_m), drone_map.cube(to_m)
    if drone_map.distance_m[goal] < MARGIN_M:
        return None
    # One number for each cube instead of three, and plain lists: many times faster in Python. A wall of closed cubes
    # around the map saves checking its edges.
    shape = tuple(size + 2 for size in drone_map.shape)
    room_m = np.pad(drone_map.distance_m, 1, constant_values=-1.0).ravel().tolist()
    price = np.pad(cube_prices(drone_map), 1).ravel().tolist()
    row, layer = shape[1] * shape[2], shape[2]
    steps = [(i * row + j * layer + k, CUBE_M * (i * i + j * j + k * k) ** 0.5, CLIMB_PRICE * CUBE_M * max(k, 0)) for i, j, k in NEIGHBOURS]
    start = (start[0] + 1) * row + (start[1] + 1) * layer + start[2] + 1
    goal_i, goal_j, goal_k = (number + 1 for number in goal)
    goal = goal_i * row + goal_j * layer + goal_k

    cost, before, done = {start: 0.0}, {}, set()
    queue = [(0.0, start)]
    while queue:
        _, cube = heapq.heappop(queue)
        if cube == goal:
            way = [cube]
            while way[-1] in before:
                way.append(before[way[-1]])
            return np.array([drone_map.middle_m(np.array(np.unravel_index(one, shape)) - 1) for one in way[::-1]])
        if cube in done:
            continue
        done.add(cube)
        here_m, cost_here = room_m[cube], cost[cube]
        for jump, step_m, climb in steps:
            following = cube + jump
            room = room_m[following]
            # Too close to something, or outside the map. Only a way out is allowed, for example from the roof.
            if room < MARGIN_M and (room < 0.0 or room <= here_m):
                continue
            new_cost = cost_here + step_m * price[following] + climb
            if new_cost < cost.get(following, 1e18):
                cost[following], before[following] = new_cost, cube
                i, rest = divmod(following, row)
                j, k = divmod(rest, layer)
                left_m = CUBE_M * ((goal_i - i) ** 2 + (goal_j - j) ** 2 + (goal_k - k) ** 2) ** 0.5
                heapq.heappush(queue, (new_cost + PULL * left_m, following))
    return None


def equal_steps(way_m):
    """The same line with a point about every POINT_STEP_M."""
    along_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(way_m, axis=0), axis=1))])
    places_m = np.linspace(0, along_m[-1], max(2, round(along_m[-1] / POINT_STEP_M) + 1))
    return np.column_stack([np.interp(places_m, along_m, way_m[:, axis]) for axis in range(3)])


def smooth_way(drone_map, way_m):
    """Equal steps and gentle turns. The corners of the grid are averaged away as far as the margin allows."""
    dense_m = equal_steps(way_m)
    for window in (9, 5, 3):
        if len(dense_m) <= window:
            continue
        # The line is made longer at both ends as a mirror image, so averaging does not move its first and last point.
        longer_m = np.pad(dense_m, ((window, window), (0, 0)), mode="reflect", reflect_type="odd")
        for _ in range(2):
            longer_m = uniform_filter1d(longer_m, window, axis=0, mode="nearest")
        smooth_m = longer_m[window:-window]
        smooth_m[0], smooth_m[-1] = dense_m[0], dense_m[-1]
        smooth_m = equal_steps(smooth_m)
        if drone_map.way_is_free(smooth_m[3:]):  # the first points may lie on the roof
            return smooth_m
    return dense_m


def plan(drone_map, from_m, to_m):
    way_m = find_way(drone_map, from_m, to_m)
    if way_m is None:
        return None
    way_m[0], way_m[-1] = from_m, to_m
    return smooth_way(drone_map, way_m)
