# Learning (stage 3 and later)

| Folder or file | What is inside |
|---|---|
| `envs/altitude_env.py` | the environment: observation, action, reward |
| `envs/point_env.py` | stage 4 environment: four motors, flight to a point |
| `envs/route_env.py` | stage 4 environment: a smooth route of many points, 3 points visible |
| `envs/landing_env.py` | stage 4 environment: a route of 8 points and a landing in a zone, on flat ground or on a slope |
| `envs/hops_env.py` | stage 4 environment: take-off, 8 points, landing, and again from the place where it landed |
| `envs/weather.py` | stage 5: wind and payload, and the routes of stage 4 with random weather |
| `envs/world.py` | stage 5: a generated world: a town with the hospital, meadows, hills with forest and rocks |
| `envs/glide_env.py` | stage 5: a target that glides in front of the drone, practice of fast flight, rewards for fast flight and landing |
| `envs/planner.py`, `envs/world_env.py` | stage 5: map, laser scanner and search for a way; the flight through a world |
| `live_preview.py` | progress messages, the live 3D window for trainings in other processes, drawing of routes |
| `s3/` | scripts of stage 3, in the order they were made |
| `s4/` | scripts of stage 4 |
| `s5/` | scripts of stage 5 |
| `results/<experiment>/` | numbers and plots of every run |
| `models/<experiment>/` | saved networks (`.zip`), the start point for exams and fine-tuning |
| `runs/` | TensorBoard logs, only on this computer (not in git) |

Stage 4 trainings continue the best earlier run by default (`START_FROM = "best"`), chosen by successful validation flights.

One run has the same name everywhere: `<experiment>_<date>_<time>`.
