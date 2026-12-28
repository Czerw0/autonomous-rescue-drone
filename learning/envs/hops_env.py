"""Stage 4 environment: take off, fly 8 points, land, and take off again from the place where the drone landed.

The world has only one ground, an endless plane. In the middle of every hop, high in the air, it changes
from the slope of the last landing to the slope of the next one. The drone cannot feel it there.
"""

import mujoco
import numpy as np

from envs.landing_env import (MAX_LAST_HEIGHT_M, MAX_ZONE_OFFSET_M, MIN_CLEARANCE_M, MIN_LAST_HEIGHT_M, STAND_S, LandingEnv,
                              ground_normal)
from envs.route_env import BASE_TIME_S, MAX_STEP_M, MAX_TURN_DEG, MIN_STEP_M, TARGETS, TIME_PER_METRE_S

FIRST_HEIGHT_M = 1.5  # the first checkpoint is straight above the drone
TOP_HEIGHT_M = 4.0
TOP_POINT = 3  # index of the highest checkpoint, the ground changes when the drone passes it


def clearance_m(points_m, ground_point_m, normal):
    return np.min((points_m - ground_point_m) @ normal)


def random_hop(rng, start_m, old_normal, slope_deg):
    """Checkpoints, the zone as the last point, and the direction of the next slope. Nothing comes too close to the ground."""
    while True:
        last_height_m = rng.uniform(MIN_LAST_HEIGHT_M, MAX_LAST_HEIGHT_M)
        heights_m = np.interp(np.arange(TARGETS), [0, TOP_POINT, TARGETS - 1], [FIRST_HEIGHT_M, TOP_HEIGHT_M, last_height_m])
        xy_m, route = np.array(start_m[:2]), []
        direction_rad = rng.uniform(-np.pi, np.pi)
        for number in range(TARGETS):
            if number > 0:
                step_m = rng.uniform(MIN_STEP_M, MAX_STEP_M)
                xy_m = xy_m + step_m * np.array([np.cos(direction_rad), np.sin(direction_rad)])
                direction_rad += np.radians(rng.uniform(-MAX_TURN_DEG, MAX_TURN_DEG))
            route.append([*xy_m, heights_m[number]])
        angle_rad, offset_m = rng.uniform(-np.pi, np.pi), rng.uniform(0.0, MAX_ZONE_OFFSET_M)
        zone_m = np.array([xy_m[0] + offset_m * np.cos(angle_rad), xy_m[1] + offset_m * np.sin(angle_rad), 0.0])
        route, uphill_rad = np.array(route), rng.uniform(-np.pi, np.pi)
        # The next point after the top belongs to the old ground too, because the drone may turn wide.
        if (clearance_m(route[:TOP_POINT + 2], start_m, old_normal) >= MIN_CLEARANCE_M
                and clearance_m(route[TOP_POINT:], zone_m, ground_normal(slope_deg, uphill_rad)) >= MIN_CLEARANCE_M):
            return np.vstack([route, zone_m]), uphill_rad


class HopsEnv(LandingEnv):
    def start_on_ground(self):
        """Put the drone on flat ground with the motors off."""
        self.start_route(np.zeros((1, 3)))
        self.data.qpos[2] = 0.2
        self.data.ctrl[:] = 0.0
        while self.data.time < STAND_S:
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def start_hop(self, route, slope_deg, uphill_rad):
        """Take off from where the drone stands. Its position, tilt and the clock are not reset."""
        self.route, self.reached = route, 0
        self.target_m = route[0].copy()
        self.next_ground = (route[-1], slope_deg, uphill_rad)
        self.touched, self.propeller_hit, self.taking_off = False, False, True
        self.last_action = np.zeros(4)
        self.passed_at_s = self.data.time
        points_m = np.vstack([self.position_m(), route])
        length_m = np.linalg.norm(np.diff(points_m, axis=0), axis=1).sum()
        self.limit_s = self.data.time + BASE_TIME_S + TIME_PER_METRE_S * float(length_m)

    def fly(self, action):
        result = super().fly(action)
        if self.next_ground is not None and self.reached > TOP_POINT:
            self.set_ground(*self.next_ground)
            self.next_ground = None
        return result
