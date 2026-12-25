# Project log

## Current state

- **Stage:** 0, definition and setup
- **Status:** done (card approved, empty project runs); only the first commit and push remain
- **Next step:** open stage 1, world and physics, with `/start-stage 1`.

### Stage 0 checklist

- [x] Repo created and cloned to the laptop
- [x] `CLAUDE.md`, plan and log added
- [x] `.claude/` folder unpacked into the repo folder (local only)
- [x] Git, uv, VS Code and the Claude Code extension checked
- [x] Project card in `README.md` approved by Karol (drafted by Claude at his request)
- [x] Empty uv project runs on the laptop
- [ ] First commit and push

## Log

Newest entry first.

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
