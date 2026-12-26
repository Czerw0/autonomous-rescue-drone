# Learning (stage 3 and later)

| Folder or file | What is inside |
|---|---|
| `altitude_env.py` | the environment: observation, action, reward |
| `point_env.py` | stage 4 environment: four motors, flight to a point |
| `route_env.py` | stage 4 environment: a smooth route of many points, 3 points visible |
| `landing_env.py` | stage 4 environment: a route of 8 points and a landing in a zone on flat ground |
| `hops_env.py` | stage 4 environment: take-off, 8 points, landing, and again from the place where it landed |
| `live_preview.py` | progress messages, the live 3D window for trainings in other processes, drawing of routes |
| `s3/` | scripts of stage 3, in the order they were made; stage 4 gets `s4/` |
| `results/<experiment>/` | numbers and plots of every run |
| `models/<experiment>/` | saved networks (`.zip`), the start point for exams and fine-tuning |
| `runs/` | TensorBoard logs, only on this computer (not in git) |

Stage 4 trainings continue the best earlier run by default (`START_FROM = "best"`), chosen by successful validation flights.

One run has the same name everywhere: `<experiment>_<date>_<time>`.
