#!/bin/bash
# Phase 3: v5 = v3 + correct gap-fill data; train, then evaluate v4 and v5 at horizon 50 (and v5 at 100).
cd ~/physical-ai26-course-project
unset CONDA_PREFIX CONDA_DEFAULT_ENV; export PATH=$HOME/.local/bin:$PATH
p(){ echo "[$(TZ=Asia/Taipei date '+%m/%d %H:%M')] $*" >> ~/progress.log; }
H=$HOME/.cache/huggingface/lerobot/Joanne0110
CK4=outputs/train/act_cupstacking_v4/checkpoints/last/pretrained_model
CK5=outputs/train/act_cupstacking_v5/checkpoints/last/pretrained_model
until [ -f ~/fix_record.done ]; do sleep 30; done

p "合併 v3 + 正確補錄 → v5，檢查覆蓋率（詳細：~/verify_v5.log）"
ln -sfn $PWD/datasets/Joanne0110/cup_stacking_v5_extra $H/cup_stacking_v5_extra
.venv/bin/lerobot-edit-dataset --repo_id Joanne0110/cup_stacking_v5 --operation.type merge --operation.repo_ids '["Joanne0110/cup_stacking_v3", "Joanne0110/cup_stacking_v5_extra"]' > ~/merge_v5.log 2>&1
ln -sfn $H/cup_stacking_v5 datasets/Joanne0110/cup_stacking_v5
uv run python scripts/store.py ingest --dataset datasets/Joanne0110/cup_stacking_v5 > ~/verify_v5.log 2>&1
uv run python scripts/store.py verify --store stores/cup_stacking_v5 --spec my_specs/object_pose.ttl --format text >> ~/verify_v5.log 2>&1
p "v5 覆蓋率：$(grep -E '^\[(blue|pink)_cup\]' ~/verify_v5.log | sed 's/.*covered/覆蓋/' | tr '\n' ' ')"
( .venv/bin/hf upload Joanne0110/cup_stacking_v5 $H/cup_stacking_v5 --repo-type dataset > ~/upload_v5.log 2>&1 ) &

p "開始訓練 v5（100000 步，約 3 小時；詳細：~/train_v5.log，也可看 W&B）"
( source .venv/bin/activate
  PYTHONUNBUFFERED=1 lerobot-train --dataset.repo_id=Joanne0110/cup_stacking_v5 --dataset.root=$H/cup_stacking_v5 --dataset.video_backend=pyav --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false --steps=100000 --output_dir=outputs/train/act_cupstacking_v5 --job_name=act_cupstacking_v5 --wandb.enable=true > ~/train_v5.log 2>&1; echo TRAIN_EXIT=$? >> ~/train_v5.log ) &
TRAIN_PID=$!

# while v5 trains: once phase2 (v4 train + v4 eval at 100) is done, evaluate v4 at horizon 50
until [ -f ~/phase2.done ]; do sleep 30; done
( source scripts/sim_env.sh
  p "評估 v4，每 50 步重新規劃，50 回合（詳細：~/rollout_v4_h50.log）"
  PYTHONUNBUFFERED=1 python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=$CK4 --policy_action_horizon=50 --device=cuda --enable_cameras --headless --eval_rounds=50 > ~/rollout_v4_h50.log 2>&1 )
p "v4 每 50 步：$(grep 'Final success rate' ~/rollout_v4_h50.log | tail -1)"
LOG=$(grep -o "outputs/rollout/[0-9-]*.jsonl" ~/rollout_v4_h50.log | tail -1)
uv run python scripts/store.py compare --store stores/cup_stacking_v4 --spec my_specs/object_pose.ttl --rollout-log $LOG > ~/compare_v4_h50.log 2>&1

wait $TRAIN_PID
p "訓練 v5 結束（$(tail -1 ~/train_v5.log)）"
( .venv/bin/hf upload Joanne0110/act_cupstacking_v5 $CK5 --repo-type model > ~/upload_model_v5.log 2>&1 ) &
for h in 100 50; do
  ( source scripts/sim_env.sh
    p "評估 v5，每 $h 步重新規劃，50 回合（詳細：~/rollout_v5_h$h.log）"
    PYTHONUNBUFFERED=1 python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=$CK5 --policy_action_horizon=$h --device=cuda --enable_cameras --headless --eval_rounds=50 > ~/rollout_v5_h$h.log 2>&1 )
  p "v5 每 $h 步：$(grep 'Final success rate' ~/rollout_v5_h$h.log | tail -1)"
  LOG=$(grep -o "outputs/rollout/[0-9-]*.jsonl" ~/rollout_v5_h$h.log | tail -1)
  uv run python scripts/store.py compare --store stores/cup_stacking_v5 --spec my_specs/object_pose.ttl --rollout-log $LOG > ~/compare_v5_h$h.log 2>&1
done
wait
p "第三階段自動流程全部完成，Claude 會接手看結果"
echo DONE > ~/phase3.done
