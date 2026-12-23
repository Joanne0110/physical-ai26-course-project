# Cup Stacking experiments (Entry Level)

| Round | Pose randomization in `cup_stacking_env_cfg.py` (offsets, m) | Dataset (HF) | Episodes | Eval success (50 runs) |
|---|---|---|---|---|
| v1 | default: blue x,y ±0.05; pink x,y +0.02..+0.05 | Joanne0110/cup_stacking_v1 | 72 | 0/50 |
| v2 | blue x −0.15..+0.05, y −0.14..+0.06; pink x −0.07..+0.13, y −0.05..+0.15 (this commit) | Joanne0110/cup_stacking_v2 | 51 | 20/50 |
| v3 | v2 + extra recording with blue x −0.15..−0.05 (targeted at uncovered cells), merged with `lerobot-edit-dataset --operation.type merge` | Joanne0110/cup_stacking_v3 (extra: cup_stacking_v3_extra) | 85 | 26/50 |

Policies: ACT, chunk_size = n_action_steps = 100, 100k steps, batch 8, lr 1e-5
(`--dataset.video_backend=pyav`). Checkpoints: Joanne0110/act_cupstacking_v1, _v2, _v3 (best).

Spec: `my_specs/object_pose.ttl` (Object Poses axis, 4x4 grid over the eval ranges, >= 3 episodes per cell).

`scripts/rollout_snap.py` = `scripts/rollout.py` plus saving the camera observations to
`outputs/snapshots/` every 30 policy steps (used for the report's rollout screenshots).
