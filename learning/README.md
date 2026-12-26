# Learning (stage 3 and later)

| Folder or file | What is inside |
|---|---|
| `altitude_env.py` | the environment: observation, action, reward |
| `live_preview.py` | progress messages and the live 3D window for trainings in other processes |
| `s3/` | scripts of stage 3, in the order they were made; stage 4 gets `s4/` |
| `results/<experiment>/` | numbers and plots of every run |
| `models/<experiment>/` | saved networks (`.zip`), the start point for exams and fine-tuning |
| `runs/` | TensorBoard logs, only on this computer (not in git) |

One run has the same name everywhere: `<experiment>_<date>_<time>`.
