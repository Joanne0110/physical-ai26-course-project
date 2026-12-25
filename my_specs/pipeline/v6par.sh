#!/bin/bash
# Run the seed-7 v6 eval in parallel with seed 42 (to save time), and stop phase4's later sequential copy.
cd ~/physical-ai26-course-project
unset CONDA_PREFIX CONDA_DEFAULT_ENV; export PATH=$HOME/.local/bin:$PATH
p(){ echo "[$(TZ=Asia/Taipei date '+%m/%d %H:%M')] $*" >> ~/progress.log; }
CK6=outputs/train/act_cupstacking_v6/checkpoints/last/pretrained_model
until grep -q "訓練 v6 結束" ~/progress.log && [ -f ~/evalB.done ]; do sleep 30; done
sleep 20
( source scripts/sim_env.sh
  PYTHONUNBUFFERED=1 python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=$CK6 --policy_action_horizon=50 --seed=7 --device=cuda --enable_cameras --headless --eval_rounds=50 > ~/rollout_v6_h50_s7p.log 2>&1 )
p "v6_h50_s7（同時跑）：$(grep 'Final success rate' ~/rollout_v6_h50_s7p.log | tail -1)"
LOG=$(grep -o "outputs/rollout/[0-9-]*.jsonl" ~/rollout_v6_h50_s7p.log | tail -1)
uv run python scripts/store.py compare --store stores/cup_stacking_v6 --spec my_specs/object_pose.ttl --rollout-log $LOG > ~/compare_v6_h50_s7p.log 2>&1
echo DONE > ~/v6par.done
