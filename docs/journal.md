# Project log

## Current state

- **Stage:** 1, world and physics
- **Status:** done, confirmed by Karol 2026-12-25
- **Next step:** open stage 2, a pilot without AI, with `/start-stage 2`.

### Stage 0 checklist

- [x] Repo created and cloned to the laptop
- [x] `CLAUDE.md`, plan and log added
- [x] `.claude/` folder unpacked into the repo folder (local only)
- [x] Git, uv, VS Code and the Claude Code extension checked
- [x] Project card in `README.md` approved by Karol (drafted by Claude at his request)
- [x] Empty uv project runs on the laptop
- [x] First commit and push

## Log

Newest entry first.

### 2026-12-25: Stage 1 done, world and physics

- MuJoCo 4.2 or newer added through uv. The Skydio X2 model from MuJoCo Menagerie is in `assets/skydio_x2/` (Apache 2.0, source commit in its README).
- Five scripts in `experiments/`, from a falling box to the exam. All of them run. Theory notes started in `docs/theory.md`.
- The physics has no randomness, so the flights need no seed. Only the exam uses one (seed 1, order of the flights).

| Experiment | Karol's prediction | Result |
|---|---|---|
| `s1_01_falling_box`, mass 1.3 kg against 13 kg | both fall equally fast | agrees with theory; only the 1.3 kg run is recorded |
| `s1_02_hover`, 3.188 N per motor | stays at 5 m | sank to 2.87 m in 5 s, because the plan gave 1.3 kg and the model weighs 1.325 kg |
| `s1_02_hover`, 3.2495625 N per motor | none recorded | Karol reported that it works; no numbers noted |
| `s1_03_tilt`, rear +0.01 N, front -0.01 N | tilts and flies forward, loses height | correct: 3.56 m after 3 s, tilt 56 degrees |
| `s1_03_tilt`, motors equal again after 1 s | keeps flying the same way, does not lose height | direction correct; height fell to 4.25 m, because the tilt kept growing |
| `s1_04_stop_rotation`, strength 2.0 | the opposite push must be stronger than the first | rotation stopped, then reversed |
| `s1_04_stop_rotation`, strength 1.0 | same hypothesis: equal is not enough | wrong: equal is enough to stop the rotation, but the tilt stays at 12.5 degrees (run by Claude) |
| `s1_05_exam`, seed 1 | 10 flights | 5 of 10, below the pass mark of 8 |

- Exam misses: 1, 2 and 10 came from predicting further ahead than 2 s, where the drone does fall. 4 (all motors weakened unequally) and 5 (diagonal) were real gaps. One new setting covering both gaps was fully right.
- Karol closed the stage on that basis. The exam itself was not repeated. Result: `experiments/results/s1_05_exam_20261225_220344.json`.
- Karol's decisions: pass mark 8 of 10; the time step topic moves to stage 3; the X2 stays for stages 1-4 and is reviewed before stage 5.

### 2026-12-25: Empty project runs, stage 0 closed

- Empty uv package created. `uv run autonomous-rescue-drone` prints its greeting and exits without errors. It has no dependencies yet.
- Checked versions: Git 2.56.1, uv 0.13.17, Python 3.12.16, VS Code 1.151.1, Claude Code extension 2.1.358.
- Karol's decision: `CLAUDE.md` and `.claude/` stay local. Both are in `.gitignore`, and the plan says so. They therefore have no backup on GitHub.
- No experiments in this stage.

### 2026-12-25: Project card approved and new repo name

- Repo and folder renamed to `autonomous-rescue-drone`.
- Progress log renamed to `docs/journal.md`, so that everything in the repo is in English.
- Claude drafted the project card in `README.md` from the decisions in the plan. Karol pointed out that evacuation must be part of the goal, so the card now covers both versions.
- Karol approved the card, the light and heavy drone split, and the order: version 1 first, then version 2.

### 2026-12-25: Claude Code structure

- Added `CLAUDE.md`. Prepared `.claude/` with settings, one Python rule and two skills: `/start-stage` and `/end-session`.
- Moved the plan (version 10) into the repo and translated it into English. From now on `docs/plan.md` is the main version.
