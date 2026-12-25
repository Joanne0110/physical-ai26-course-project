# Cup Stacking experiments (Entry Level)

| Round | Pose randomization in `cup_stacking_env_cfg.py` (offsets, m) | Dataset (HF) | Episodes | Eval success (50 runs) |
|---|---|---|---|---|
| v1 | default: blue x,y ±0.05; pink x,y +0.02..+0.05 | Joanne0110/cup_stacking_v1 | 72 | 0/50 |
| v2 | blue x −0.15..+0.05, y −0.14..+0.06; pink x −0.07..+0.13, y −0.05..+0.15 (this commit) | Joanne0110/cup_stacking_v2 | 51 | 20/50 |
| v3 | v2 + extra recording with blue x −0.15..−0.05 (targeted at uncovered cells), merged with `lerobot-edit-dataset --operation.type merge` | Joanne0110/cup_stacking_v3 (extra: cup_stacking_v3_extra) | 85 | 26/50 (H=100), 31/50 (H=50) |
| v4 | v3 + v4_extra (meant for the far rows, but recorded with the default ranges; see report) | Joanne0110/cup_stacking_v4 (extra: cup_stacking_v4_extra) | 189 | 66/100 (H=50, seeds 42 + 7) |
| v5 | v3 + v5_extra (blue x −0.15..+0.05, y −0.04..+0.06: far rows) | Joanne0110/cup_stacking_v5 (extra: cup_stacking_v5_extra) | 137 | 58/100 (H=50, seeds 42 + 7) |
| v6 | v4 + v6_extra (default ranges) | Joanne0110/cup_stacking_v6 (extra: cup_stacking_v6_extra) | 303 | 65/100 (H=50, seeds 42 + 7) |

Policies: ACT, chunk_size = n_action_steps = 100, 100k steps, batch 8, lr 1e-5
(`--dataset.video_backend=pyav`). Checkpoints: Joanne0110/act_cupstacking_v1 … _v6 (best: _v4, evaluated with `--policy_action_horizon=50`).

Spec: `my_specs/object_pose.ttl` (Object Poses axis, 4x4 grid over the eval ranges, >= 3 episodes per cell).

`scripts/rollout_snap.py` = `scripts/rollout.py` plus saving the camera observations to
`outputs/snapshots/` every 30 policy steps (used for the report's rollout screenshots).

`eval/cup_stacking_eval_dim.py` and `eval/cup_stacking_eval_bright.py` are copies of the evaluation file that differ
only in the light intensity range (800–1200 and 12000–16000). They were used only for the lighting stress test.

`my_specs/pipeline/` holds the background scripts that chained recording, merging, verification, upload, training
and evaluation on the cloud GPU (rounds v4–v6). They assume the cloud instance's paths and an existing
`huggingface-cli` / `wandb` login; no credentials are stored in them.

`my_specs/lighting.ttl` (Image Augmentations axis): rect_light intensity 2500–8000 and colour temperature
3000–6500 K (the evaluation ranges), 3x3 bins, >= 3 episodes per cell. Added after the lighting stress test and
checked on the saved stores (no new data): v1–v6 cover only 1–2 of the 9 cells; spec not met.
