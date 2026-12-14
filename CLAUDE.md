@AGENTS.md

## Optimization runs

When a directory above the working directory holds `optimize/task.yaml`, an
optimization run is active and the project hooks in `.claude/settings.json`
enforce its workflow:

- Run `flagmega opt brief` at the start of every turn and do what its last line says.
- Change the run only through `flagmega opt` commands; never edit
  `optimize/state/`, `optimize/jobs/`, or the frozen task.
- Start long work with `flagmega opt dispatch`, then `flagmega opt wait --any`
  in the background, and end the turn. Never poll.
- Follow [`skills/flagmega-developer/SKILL.md`](skills/flagmega-developer/SKILL.md).
