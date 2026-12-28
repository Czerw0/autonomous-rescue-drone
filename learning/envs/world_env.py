"""Stage 5: the pilot flies through a generated world along a planned way, and the way is planned again when it is blocked."""

import mujoco
import numpy as np

from envs.glide_env import GlideEnv
from envs.landing_env import MAX_BOUNCE_M, MAX_TOUCH_SPEED_M_S, MAX_TOUCH_TILT_DEG, STAND_S, ZONE_RADIUS_M
from envs.planner import MARGIN_M, POINT_STEP_M, Map, Scanner, plan
from envs.point_env import DECISION_EVERY_S, MAX_TILT_DEG
from envs.route_env import POINTS_SEEN
from envs.weather import (GUST_LIMIT_KNOTS, GUST_MEMORY_S, M_S_PER_KNOT, NO_RETURN_HEIGHT_M, WAIT_AFTER_GUST_S, WAIT_HEIGHT_M, gust_part,
                          set_weather)
from envs.world import HILLS_FULL_M, MEADOW, ROCK

FEET_M = 0.08  # height of the middle of the drone when it stands on its legs
TAKEOFF_M = 1.5  # first the drone goes straight up
SCAN_EVERY_S = 0.24
BLOCKED_M = MARGIN_M - 0.5  # plan again when an obstacle is closer to the way than this
REJOIN_M = 15.0  # a new way leads back to the old one this far behind the obstacle
GOAL_RADIUS_M = 0.5
TIME_PER_METRE_S = 2.0  # slower than this means that the drone got stuck


class WorldEnv(GlideEnv):
    def __init__(self, world):
        super().__init__(see_last_action=True)
        self.world = world
        self.model = world.model()
        self.data = mujoco.MjData(self.model)
        self.scanner = Scanner(self.model)
        self.weather, self.gust_knots, self.gusts = (0.0, 0.0, 0.0), 0.0, []

    def set_gusts(self, wind_knots, direction_rad, payload_kg, gust_knots, gusts):
        self.weather, self.gust_knots, self.gusts = (wind_knots, direction_rad, payload_kg), gust_knots, gusts

    def start(self, goal_m):
        """Put the drone on the roof of the hospital and plan the first way. False when there is no way."""
        set_weather(self, *self.weather)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = self.world.start_m + [0.0, 0.0, FEET_M]
        mujoco.mj_forward(self.model, self.data)
        self.goal_m = np.array(goal_m, dtype=float)
        self.map = Map(self.world)
        self.last_action = np.zeros(4)
        self.taking_off, self.crashed_into = True, None
        self.plans, self.no_way, self.next_scan_s = 1, False, 0.0
        above_m = self.world.start_m + [0.0, 0.0, TAKEOFF_M]
        way_m = plan(self.map, above_m, self.goal_m)
        if way_m is None:
            return False
        self.set_way(np.vstack([self.position_m(), way_m]))
        self.limit_s = 10.0 + TIME_PER_METRE_S * float(self.along_m[-1])
        return True

    def move(self, action):
        knots, direction_rad, payload_kg = self.weather
        set_weather(self, knots + self.gust_knots * gust_part(self.gusts, self.data.time), direction_rad, payload_kg)
        self.set_motors(action)
        for _ in range(self.physics_steps):
            mujoco.mj_step(self.model, self.data)
            if self.taking_off:
                self.taking_off = self.position_m()[2] < self.world.start_m[2] + 0.4
            elif self.data.ncon > 0:
                self.crashed_into = self.name_of_obstacle()
                break
        mujoco.mj_kinematics(self.model, self.data)
        return bool(self.crashed_into or self.tilt_deg() > MAX_TILT_DEG)

    def name_of_obstacle(self):
        names = [self.model.geom(int(number)) for number in self.data.contact[0].geom]
        other = next(geom for geom in names if self.model.geom_bodyid[geom.id] == 0)
        return other.name or "tree"

    def look_around(self):
        """Scan, and plan again when something new blocks the way."""
        new = self.map.add_scan(*self.scanner.scan(self.model, self.data))
        if not new or self.map.way_is_free(self.route[self.reached:], BLOCKED_M):
            return
        self.plans += 1
        # The nearest piece of the way stays when it is free, so the points in front of the pilot do not jump.
        keep = min(self.reached + int(POINTS_SEEN * self.lead_m / POINT_STEP_M), len(self.route) - 1)
        kept_m = self.route[self.reached - 1:keep + 1]
        if not self.map.way_is_free(np.vstack([self.position_m(), kept_m[1:]]), BLOCKED_M):
            kept_m = self.position_m()[None]
        way_m = self.detour(kept_m[-1])
        if way_m is None:
            self.no_way = True  # keep flying the old way and try again after the next scan
            return
        self.no_way = False
        self.set_way(np.vstack([kept_m[:-1], way_m]))

    def detour(self, from_m):
        """Search only around the obstacle first, because the whole way takes seconds to plan."""
        rest_m = self.route[self.reached:]
        i, j, k = self.map.cubes_of(rest_m).T
        blocked = np.where(self.map.distance_m[i, j, k] < BLOCKED_M)[0] if len(i) == len(rest_m) else []
        if len(blocked):
            join = blocked[-1] + int(REJOIN_M / POINT_STEP_M)
            if join < len(rest_m) - 1 and self.map.distance_m[self.map.cube(rest_m[join])] >= MARGIN_M:
                way_m = plan(self.map, from_m, rest_m[join])
                if way_m is not None:
                    return np.vstack([way_m, rest_m[join + 1:]])
        return plan(self.map, from_m, self.goal_m)

    def advance(self, action):
        """One decision of the pilot. Returns the result of the flight, or None while it lasts."""
        crashed, _ = self.fly(action)
        if crashed:
            return f"hit: {self.crashed_into}" if self.crashed_into else "fell over in the air"
        if np.linalg.norm(self.goal_m - self.position_m()) <= GOAL_RADIUS_M:
            return "arrived"
        if self.data.time > self.limit_s:
            return "no way" if self.no_way else "too slow"
        if self.data.time >= self.next_scan_s:
            self.next_scan_s = self.data.time + SCAN_EVERY_S - DECISION_EVERY_S / 2
            self.look_around()
        return None


# Karol's rule for a landing place: a meadow or rock, not steeper than 25% (14 degrees), at least 2 m from the crown of a tree.
LANDING_ZONES = (MEADOW, ROCK)
MAX_LANDING_SLOPE = 0.25  # metres up per metre forward
LANDING_FROM_CROWN_M = 2.0
CROWN_PART = 0.15  # radius of a crown, as a part of the height of the tree, as in World.model()
EDGE_M = 8.0  # not closer than this to the edge of the world
LANDING_LIMIT_S = 30.0
STAND_TILT_DEG = 25.0  # standing on the steepest allowed ground is already 14 degrees, more than this means that it tipped over
ABOVE_PLACE_M = 6.0  # the flight through the world ends here, then the drone comes straight down


def landing_places(world):
    """All places in the hills that fulfil the rule, as rows of x, y, z of the ground."""
    allowed = np.isin(world.zone, LANDING_ZONES) & (np.tan(np.radians(world.slope_deg)) <= MAX_LANDING_SLOPE)
    rows, columns = np.where(allowed)
    places_m = np.column_stack([world.x_m[columns], world.y_m[rows], world.height_m[rows, columns]])
    x_m, y_m = places_m[:, 0], places_m[:, 1]
    inside = (x_m > HILLS_FULL_M) & (x_m < world.x_m[-1] - EDGE_M) & (np.abs(y_m) < world.y_m[-1] - EDGE_M)
    places_m = places_m[inside]
    trees = world.trees
    from_trunks_m = np.hypot(places_m[:, None, 0] - trees[:, 0], places_m[:, None, 1] - trees[:, 1])
    return places_m[(from_trunks_m - CROWN_PART * trees[:, 3]).min(axis=1) >= LANDING_FROM_CROWN_M]


class WorldLandingEnv(WorldEnv):
    """After the flight through the world the drone comes down to a place on the ground. The rules of a good landing and of
    waiting in gusts are the same as in LandingEnv and GustLandingEnv."""

    landing = False

    def start(self, place_m):
        self.place_m, self.landing = np.array(place_m, dtype=float), False
        self.touched = self.propeller_hit = False
        self.measured_knots, self.last_gust_s = [], -np.inf
        return super().start(self.place_m + [0.0, 0.0, ABOVE_PLACE_M])

    def start_landing(self):
        self.landing = True
        self.set_way(np.linspace(self.place_m + [0.0, 0.0, ABOVE_PLACE_M], self.place_m, 7))
        self.landing_limit_s = self.data.time + LANDING_LIMIT_S

    def height_above_place_m(self):
        return float(self.position_m()[2] - self.place_m[2])

    def points_ahead_m(self):
        """In a gust the points in front of the drone stop 1 m above the place."""
        points_m = super().points_ahead_m()
        if not self.landing:
            return points_m
        gust = self.data.time - self.last_gust_s <= WAIT_AFTER_GUST_S
        if gust and self.height_above_place_m() > NO_RETURN_HEIGHT_M:
            lowest_m = self.place_m[2] + WAIT_HEIGHT_M - self.position_m()[2]
            points_m[:, 2] = np.maximum(points_m[:, 2], lowest_m)
        return points_m

    def move(self, action):
        speed_m_s, tilt_deg = float(np.linalg.norm(self.velocity_m_s())), self.tilt_deg()
        crashed = super().move(action)
        self.measured_knots.append(float(np.linalg.norm(self.model.opt.wind)) / M_S_PER_KNOT)
        recent = self.measured_knots[-round(GUST_MEMORY_S / DECISION_EVERY_S):]
        if recent[-1] > min(recent) + GUST_LIMIT_KNOTS:
            self.last_gust_s = self.data.time
        if self.landing and self.crashed_into == "ground":
            # Speed and tilt from the start of this decision, up to 0.02 s before the contact, because the impact changes them.
            self.touched, self.touch_speed_m_s, self.touch_tilt_deg = True, speed_m_s, tilt_deg
            self.propeller_hit = self.propeller_on_ground()
        return crashed

    def propeller_on_ground(self):
        touching = self.data.contact[:self.data.ncon].geom.flatten()
        return any(self.model.geom(int(number)).name.startswith("rotor") for number in touching)

    def off_place_m(self):
        return float(np.linalg.norm(self.position_m()[:2] - self.place_m[:2]))

    def land(self, action):
        """One decision of the landing. Returns the result, or None while it lasts."""
        crashed, _ = self.fly(action)
        if self.touched:
            return self.judge_landing()
        if crashed:
            return f"hit while landing: {self.crashed_into}" if self.crashed_into else "fell over while landing"
        return "too slow landing" if self.data.time > self.landing_limit_s else None

    def judge_landing(self):
        if self.propeller_hit:
            return "propeller hit the ground"
        if self.off_place_m() > ZONE_RADIUS_M:
            return "outside the zone"
        if self.touch_speed_m_s > MAX_TOUCH_SPEED_M_S:
            return "too fast"
        if self.touch_tilt_deg > MAX_TOUCH_TILT_DEG:
            return "too tilted"
        self.data.ctrl[:] = 0.0  # motors off, now the drone has to stand
        touch_height_m, end_s = self.position_m()[2], self.data.time + STAND_S
        while self.data.time < end_s:
            mujoco.mj_step(self.model, self.data)
            if self.propeller_on_ground():
                return "propeller hit the ground"
            if self.position_m()[2] > touch_height_m + MAX_BOUNCE_M:
                return "bounced off or slid away"
        mujoco.mj_kinematics(self.model, self.data)
        return "landed" if self.off_place_m() <= ZONE_RADIUS_M and self.tilt_deg() <= STAND_TILT_DEG else "bounced off or slid away"
