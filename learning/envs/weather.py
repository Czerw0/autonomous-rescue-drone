"""Stage 5: wind, gusts and payload for any environment of the drone.

Karol's rules: wind in knots, in training a random steady wind of 0-20 knots and a random payload of 0-1 kg.
Gusts add 5 to 20 knots to the wind, depending on the scenario, in the same direction.
"""

import numpy as np

from envs.landing_env import LandingEnv
from envs.point_env import DECISION_EVERY_S
from envs.route_env import POINTS_SEEN, RouteEnv

M_S_PER_KNOT = 0.514444
MAX_WIND_KNOTS = 20.0
MAX_PAYLOAD_KG = 1.0
MAX_GUST_KNOTS = 20.0  # the strongest gusts in training, a new random strength for every flight
# Gusts, accepted by Karol. These are starting values, not measurements of real wind.
GUST_BREAK_S = (3.0, 8.0)  # calm time between two gusts, random
GUST_LENGTH_S = (1.0, 3.0)  # from the first change of the wind to the last, random
GUST_RISE_S = 0.5  # the wind grows and falls smoothly in this time
# Karol's rule: do not land in a gust and 0.5 s after it, wait above the zone instead.
WAIT_AFTER_GUST_S = 0.5
WAIT_HEIGHT_M = 1.0  # above the middle of the zone
NO_RETURN_HEIGHT_M = 0.4  # lower than this the drone finishes the landing
# The drone only measures the wind of this moment. It is a gust when it blows stronger than the calmest wind of the last seconds.
GUST_MEMORY_S = 5.0  # longer than any gust, so the calm wind is always in it
GUST_LIMIT_KNOTS = 3.0


def random_weather(rng):
    """Returns wind in knots, the direction it blows to and the payload in kg."""
    return rng.uniform(0.0, MAX_WIND_KNOTS), rng.uniform(-np.pi, np.pi), rng.uniform(0.0, MAX_PAYLOAD_KG)


def set_weather(env, wind_knots, direction_rad, payload_kg):
    """Call it before the start of a flight. It stays until the next call."""
    wind_m_s = wind_knots * M_S_PER_KNOT
    env.model.opt.wind[:] = [wind_m_s * np.cos(direction_rad), wind_m_s * np.sin(direction_rad), 0.0]
    body = env.model.body("x2")
    if not hasattr(env, "empty_drone"):
        env.empty_drone = float(body.mass[0]), body.inertia.copy()
    empty_mass_kg, empty_inertia = env.empty_drone
    scale = 1.0 + payload_kg / empty_mass_kg
    body.mass[0] = empty_mass_kg * scale
    # MuJoCo works out the push of the wind from inertia / mass, so a larger mass alone would make the wind weaker.
    body.inertia[:] = empty_inertia * scale


class WeatherRouteEnv(RouteEnv):
    """Routes from stage 4, each with its own random wind and payload. The network is not told about them."""

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # sets self.np_random and starts a random route
        set_weather(self, *random_weather(self.np_random))
        return self.start_route(self.route), {}


class WeatherLandingEnv(LandingEnv):
    """Routes that end with a landing on flat ground, each with its own random wind and payload."""

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # sets self.np_random and starts a random route with a landing
        set_weather(self, *random_weather(self.np_random))
        return self.start_route(self.route), {}


def random_gusts(rng, flight_s=30.0):
    """Start and end of every gust in a flight, in seconds. Longer than any flight, so the gusts never run out."""
    gusts, time_s = [], 0.0
    while time_s < flight_s:
        start_s = time_s + rng.uniform(*GUST_BREAK_S)
        time_s = start_s + rng.uniform(*GUST_LENGTH_S)
        gusts.append((start_s, time_s))
    return gusts


def gust_part(gusts, time_s):
    """0 = no gust, 1 = full gust, in between while it grows or falls."""
    for start_s, end_s in gusts:
        if start_s < time_s < end_s:
            return min(1.0, (time_s - start_s) / GUST_RISE_S, (end_s - time_s) / GUST_RISE_S)
    return 0.0


class GustLandingEnv(LandingEnv):
    """A flight with a landing in which the wind changes. Call set_gusts() before the start of every flight."""

    def __init__(self, wait_in_gusts=False, **settings):
        self.wait_in_gusts = wait_in_gusts  # False in s5_04 and s5_05, which were made before the rule
        self.measured_knots = []  # wind measured in every decision of this flight, no noise yet
        self.last_gust_s = -np.inf
        super().__init__(**settings)

    def start_route(self, *settings):
        self.measured_knots, self.last_gust_s = [], -np.inf
        return super().start_route(*settings)

    def measure_wind(self):
        self.measured_knots.append(float(np.linalg.norm(self.model.opt.wind)) / M_S_PER_KNOT)
        recent = self.measured_knots[-round(GUST_MEMORY_S / DECISION_EVERY_S):]
        if recent[-1] > min(recent) + GUST_LIMIT_KNOTS:
            self.last_gust_s = self.data.time

    def waiting(self):
        gust = self.data.time - self.last_gust_s <= WAIT_AFTER_GUST_S
        return self.wait_in_gusts and gust and self.over_zone() and self.height_above_ground_m() > NO_RETURN_HEIGHT_M

    def points_ahead_m(self):
        """While waiting, the network is told to hover above the zone. It does not know about the rule."""
        if self.waiting():
            return np.tile(self.route[-1] + [0.0, 0.0, WAIT_HEIGHT_M] - self.position_m(), (POINTS_SEEN, 1))
        return super().points_ahead_m()

    def set_gusts(self, wind_knots, direction_rad, payload_kg, gust_knots, gusts):
        self.wind_knots, self.direction_rad, self.payload_kg = wind_knots, direction_rad, payload_kg
        self.gust_knots, self.gusts = gust_knots, gusts
        set_weather(self, wind_knots, direction_rad, payload_kg)

    def move(self, action):
        wind_knots = self.wind_knots + self.gust_knots * gust_part(self.gusts, self.data.time)
        set_weather(self, wind_knots, self.direction_rad, self.payload_kg)
        crashed = super().move(action)
        self.measure_wind()
        return crashed

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)  # sets self.np_random and starts a random route with a landing
        rng = self.np_random
        self.set_gusts(*random_weather(rng), rng.uniform(0.0, MAX_GUST_KNOTS), random_gusts(rng))
        return self.start_route(self.route), {}
