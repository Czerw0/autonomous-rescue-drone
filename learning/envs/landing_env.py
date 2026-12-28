"""Stage 4 environment: the drone flies a route of 8 points and then lands in a small zone, on flat ground or on a slope."""

import gymnasium as gym
import mujoco
import numpy as np

from envs.point_env import CRASH_REWARD, MAX_DISTANCE_M, MAX_TILT_DEG, SOFT_TILT_DEG, START_HEIGHT_M
from envs.route_env import MAX_TURN_DEG, MAX_STEP_M, MIN_STEP_M, TARGETS, RouteEnv

# Karol's rules for a good touchdown. Anything worse counts as a crash. A propeller may never touch the ground.
MAX_TOUCH_SPEED_M_S = 0.5
MAX_TOUCH_TILT_DEG = 15.0
ZONE_RADIUS_M = 0.15
STAND_S = 2.0  # after the touchdown the motors stop, and the drone must stand in the zone this long
MAX_BOUNCE_M = 0.05  # higher than this after the touchdown means that it bounced off
TAKEOFF_HEIGHT_M = 0.4  # above this the take-off is finished and the next touch of the ground counts as a landing

# The route comes down gently, so the last checkpoint is low above the ground. Easy first, higher later.
MIN_LAST_HEIGHT_M, MAX_LAST_HEIGHT_M = 1.0, 2.0
HEIGHT_NOISE_M = 0.2
MAX_ZONE_OFFSET_M = 0.1  # Karol's decision: the drone comes down almost vertically, with 0.5 it hit steep slopes sideways
MIN_CLEARANCE_M = 0.7  # no checkpoint may be closer to the ground than this


def random_landing_route(rng):
    """8 checkpoints and, as the 9th point, the middle of the landing zone on the ground."""
    point_m, route = np.array([0.0, 0.0, START_HEIGHT_M]), []
    direction_rad = rng.uniform(-np.pi, np.pi)
    last_height_m = rng.uniform(MIN_LAST_HEIGHT_M, MAX_LAST_HEIGHT_M)
    for number in range(1, TARGETS + 1):
        step_m = rng.uniform(MIN_STEP_M, MAX_STEP_M)
        point_m = point_m + np.array([step_m * np.cos(direction_rad), step_m * np.sin(direction_rad), 0.0])
        point_m[2] = START_HEIGHT_M + (last_height_m - START_HEIGHT_M) * number / TARGETS
        if number < TARGETS:
            point_m[2] += rng.uniform(-HEIGHT_NOISE_M, HEIGHT_NOISE_M)
        route.append(point_m)
        direction_rad += np.radians(rng.uniform(-MAX_TURN_DEG, MAX_TURN_DEG))
    angle_rad, offset_m = rng.uniform(-np.pi, np.pi), rng.uniform(0.0, MAX_ZONE_OFFSET_M)
    zone_m = np.array([point_m[0] + offset_m * np.cos(angle_rad), point_m[1] + offset_m * np.sin(angle_rad), 0.0])
    return np.array(route + [zone_m])


def ground_normal(slope_deg, uphill_rad):
    """Direction straight out of the ground. uphill_rad says which way the slope goes up."""
    slope_rad = np.radians(slope_deg)
    return np.array([-np.sin(slope_rad) * np.cos(uphill_rad), -np.sin(slope_rad) * np.sin(uphill_rad), np.cos(slope_rad)])


def random_uphill(rng, route, slope_deg):
    """A random direction of the slope that keeps the start and the checkpoints high enough above the ground."""
    points_m = np.vstack([[0.0, 0.0, START_HEIGHT_M], route[:-1]])
    while True:
        uphill_rad = rng.uniform(-np.pi, np.pi)
        if np.min((points_m - route[-1]) @ ground_normal(slope_deg, uphill_rad)) >= MIN_CLEARANCE_M:
            return uphill_rad


class LandingEnv(RouteEnv):
    """One episode ends with the first touch of the ground: a good landing or a crash.

    The observation is the same as in RouteEnv, so the route networks fit. The zone lies on the ground,
    so the offset to it also tells the network how high it is.
    """

    def __init__(self, max_slope_deg=0.0, see_last_action=False, **settings):
        self.max_slope_deg = max_slope_deg
        self.normal = np.array([0.0, 0.0, 1.0])  # direction straight out of the ground
        self.ground_point_m = np.zeros(3)  # any point of the ground, together with the normal it describes the plane
        self.taking_off = False  # True from the start of the motors on the ground until the drone is clearly in the air
        self.touched = False
        self.propeller_hit = False
        self.touch_speed_m_s = self.touch_tilt_deg = self.touch_distance_m = 0.0
        super().__init__(see_last_action=see_last_action, **settings)
        # MuJoCo remembers that the floor was level when the model was loaded and would ignore its new tilt.
        self.model.geom("floor").sameframe[:] = 0
        # A quick filter of collisions also remembers the level floor and would notice a touch of a slope 3-5 cm too late.
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)

    def zone_distance_m(self):
        """Horizontal distance from the middle of the landing zone."""
        return float(np.linalg.norm(self.route[-1][:2] - self.position_m()[:2]))

    def over_zone(self):
        """True when the 8 checkpoints are done and only the landing is left."""
        return self.reached == len(self.route) - 1

    def height_above_ground_m(self):
        """Distance from the ground, measured straight out of it. On flat ground it is the height."""
        return float((self.position_m() - self.ground_point_m) @ self.normal)

    def tilt_to_ground_deg(self):
        """0 when the drone is parallel to the ground. On flat ground it is the same as tilt_deg()."""
        up = self.rotation()[[2, 5, 8]]
        return float(np.degrees(np.arccos(np.clip(up @ self.normal, -1.0, 1.0))))

    def set_ground(self, point_m, slope_deg, uphill_rad):
        """Tilt the whole ground around the given point."""
        self.ground_point_m = np.array(point_m, dtype=float)
        self.normal = ground_normal(slope_deg, uphill_rad)
        floor = self.model.geom("floor")
        axis = np.array([np.sin(uphill_rad), -np.cos(uphill_rad), 0.0])
        mujoco.mju_axisAngle2Quat(floor.quat, axis, np.radians(slope_deg))
        floor.pos[:] = point_m

    def start_route(self, route, slope_deg=0.0, uphill_rad=0.0):
        self.touched = self.taking_off = self.propeller_hit = False
        self.set_ground(route[-1], slope_deg, uphill_rad)
        return super().start_route(route)

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)  # sets self.np_random, so the same seed gives the same routes
        route = random_landing_route(self.np_random)
        slope_deg = self.np_random.uniform(0.0, self.max_slope_deg) if self.max_slope_deg > 0 else 0.0
        return self.start_route(route, slope_deg, random_uphill(self.np_random, route, slope_deg)), {}

    def propeller_on_ground(self):
        touching = self.data.contact[:self.data.ncon].geom.flatten()
        return any(self.model.geom(int(number)).name.startswith("rotor") for number in touching)

    def move(self, action):
        self.set_motors(action)
        for _ in range(self.physics_steps):
            speed_m_s, tilt_deg = float(np.linalg.norm(self.velocity_m_s())), self.tilt_deg()
            mujoco.mj_step(self.model, self.data)
            self.propeller_hit = self.propeller_hit or self.propeller_on_ground()
            if self.taking_off:
                # Touching the ground is normal now. It counts again when the drone is clearly in the air.
                self.taking_off = self.height_above_ground_m() < TAKEOFF_HEIGHT_M
            elif self.data.ncon > 0:  # only the drone and the ground can touch each other
                self.touched = True
                # The values from just before the contact, because the impact itself already slows the drone down.
                self.touch_speed_m_s, self.touch_tilt_deg = speed_m_s, tilt_deg
                self.touch_distance_m = self.zone_distance_m()
                break
        mujoco.mj_kinematics(self.model, self.data)
        lost = self.tilt_deg() > MAX_TILT_DEG or np.linalg.norm(self.target_offset_m()) > MAX_DISTANCE_M
        return bool(lost or self.propeller_hit or (self.touched and not self.good_touch()))

    def good_touch(self):
        return bool(
            self.touched
            and not self.propeller_hit
            and self.over_zone()
            and self.touch_speed_m_s <= MAX_TOUCH_SPEED_M_S
            and self.touch_tilt_deg <= MAX_TOUCH_TILT_DEG
            and self.touch_distance_m <= ZONE_RADIUS_M
        )

    def stands_still(self):
        """Stop the motors after a good touchdown and check the last rule. Used by the tests, not in training."""
        self.data.ctrl[:] = 0.0
        touch_height_m = self.height_above_ground_m()
        end_s = self.data.time + STAND_S
        while self.data.time < end_s:
            mujoco.mj_step(self.model, self.data)
            self.propeller_hit = self.propeller_hit or self.propeller_on_ground()
            if self.propeller_hit or self.height_above_ground_m() > touch_height_m + MAX_BOUNCE_M:
                return False
        mujoco.mj_kinematics(self.model, self.data)
        return bool(self.zone_distance_m() <= ZONE_RADIUS_M and self.tilt_to_ground_deg() <= MAX_TOUCH_TILT_DEG)

    def reward(self, crashed, landed):
        """Points for one step of 0.02 s. A crash and a good touchdown both end the flight."""
        if crashed:
            return CRASH_REWARD
        if landed:
            return 10
        excess_deg = max(0.0, self.tilt_deg() - SOFT_TILT_DEG)
        points = self.progress_m
        penalty = 0.0
        penalty += 0.1 * excess_deg / SOFT_TILT_DEG
        speed_m_s = np.linalg.norm(self.velocity_m_s())
        if self.height_above_ground_m() < 0.5:
            penalty += 0.1 * (0.5 - self.height_above_ground_m()) * speed_m_s 
        return float(points - penalty)

    def advance(self, action):
        """One decision without the reward, so the tests also work before the reward is written."""
        crashed, _ = self.fly(action)
        landed = self.touched and not crashed
        return crashed, landed, bool(self.data.time >= self.limit_s)

    def step(self, action):
        crashed, landed, truncated = self.advance(action)
        return self.observation(), self.reward(crashed, landed), crashed or landed, truncated, {"landed": landed}
