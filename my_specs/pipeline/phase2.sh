#!/bin/bash
# Phase 2: re-planning test on v3, gap-fill recording, v4 training and evaluation.
cd ~/physical-ai26-course-project
unset CONDA_PREFIX CONDA_DEFAULT_ENV; export PATH=$HOME/.local/bin:$PATH
p(){ echo "[$(TZ=Asia/Taipei date '+%m/%d %H:%M')] $*" >> ~/progress.log; }
H=$HOME/.cache/huggingface/lerobot/Joanne0110; mkdir -p $H datasets/Joanne0110
CK3=outputs/train/act_cupstacking_v3/checkpoints/last/pretrained_model
CK4=outputs/train/act_cupstacking_v4/checkpoints/last/pretrained_model

p "下載 v3 資料集和 v3 模型（從 HF）"
.venv/bin/hf download Joanne0110/cup_stacking_v3 --repo-type dataset --local-dir $H/cup_stacking_v3 > ~/dl.log 2>&1
.venv/bin/hf download Joanne0110/act_cupstacking_v3 --repo-type model --local-dir $CK3 >> ~/dl.log 2>&1
ln -sfn $H/cup_stacking_v3 datasets/Joanne0110/cup_stacking_v3
uv run python scripts/store.py ingest --dataset datasets/Joanne0110/cup_stacking_v3 > ~/ingest_v3.log 2>&1
p "下載完成；接下來兩件事同時跑：(A) v3 重新規劃測試  (B) 補錄資料"

# (A) re-planning test on v3: action horizon 50 and 25
(
  source scripts/sim_env.sh
  for h in 50 25; do
    p "(A) 開始評估 v3，每 $h 步重新規劃，50 回合（詳細：~/rollout_v3_h$h.log）"
    PYTHONUNBUFFERED=1 python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=$CK3 --policy_action_horizon=$h --device=cuda --enable_cameras --headless --eval_rounds=50 > ~/rollout_v3_h$h.log 2>&1
    p "(A) v3 每 $h 步：$(grep 'Final success rate' ~/rollout_v3_h$h.log | tail -1)"
    LOG=$(grep -o "outputs/rollout/[0-9-]*.jsonl" ~/rollout_v3_h$h.log | tail -1)
    uv run python scripts/store.py compare --store stores/cup_stacking_v3 --spec my_specs/object_pose.ttl --rollout-log $LOG > ~/compare_v3_h$h.log 2>&1
  done
  echo DONE > ~/evalA.done
) &

# (B) gap-fill recording: blue cup in the top two rows (y 6.48-6.58), full x; pink as in v3
python ~/setrange.py "-0.15,0.05" "-0.04,0.06" "-0.07,0.13" "-0.05,0.15" > ~/setrange_v4.log 2>&1
p "(B) 開始補錄：藍杯放在上面兩排（含最左邊），嘗試 150 次，只保留成功的（詳細：~/record_v4.log）"
( source scripts/sim_env.sh; export HF_USER=Joanne0110
  PYTHONUNBUFFERED=1 python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 150 --device cuda --enable_cameras --headless --seed 5 --record --use_lerobot_recorder --lerobot_dataset_repo_id Joanne0110/cup_stacking_v4_extra > ~/record_v4.log 2>&1 )
p "(B) 補錄完成：$(grep -c 'success\.' ~/record_v4.log) 次成功 / 150 次"
.venv/bin/hf upload Joanne0110/cup_stacking_v4_extra datasets/Joanne0110/cup_stacking_v4_extra --repo-type dataset > ~/upload_v4x.log 2>&1

p "合併 v3 + 補錄資料 → v4，檢查覆蓋率（詳細：~/verify_v4.log）"
ln -sfn $PWD/datasets/Joanne0110/cup_stacking_v4_extra $H/cup_stacking_v4_extra
.venv/bin/lerobot-edit-dataset --repo_id Joanne0110/cup_stacking_v4 --operation.type merge --operation.repo_ids '["Joanne0110/cup_stacking_v3", "Joanne0110/cup_stacking_v4_extra"]' > ~/merge_v4.log 2>&1
ln -sfn $H/cup_stacking_v4 datasets/Joanne0110/cup_stacking_v4
uv run python scripts/store.py ingest --dataset datasets/Joanne0110/cup_stacking_v4 > ~/verify_v4.log 2>&1
uv run python scripts/store.py verify --store stores/cup_stacking_v4 --spec my_specs/object_pose.ttl --format text >> ~/verify_v4.log 2>&1
p "v4 覆蓋率：$(grep -E '^\[(blue|pink)_cup\]' ~/verify_v4.log | sed 's/.*covered/覆蓋/' | tr '\n' ' ')"
( .venv/bin/hf upload Joanne0110/cup_stacking_v4 $H/cup_stacking_v4 --repo-type dataset > ~/upload_v4.log 2>&1 ) &

.venv/bin/python -c "import wandb; wandb.Api().default_entity" >/dev/null 2>&1 || { WANDB_ON=false; p "（W&B 沒登入，這次訓練不上傳 W&B）"; }
p "開始訓練 v4（100000 步，約 2.5–3 小時；詳細：~/train_v4.log，也可看 W&B）"
( source .venv/bin/activate
  PYTHONUNBUFFERED=1 lerobot-train --dataset.repo_id=Joanne0110/cup_stacking_v4 --dataset.root=$H/cup_stacking_v4 --dataset.video_backend=pyav --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false --steps=100000 --output_dir=outputs/train/act_cupstacking_v4 --job_name=act_cupstacking_v4 --wandb.enable=${WANDB_ON:-true} > ~/train_v4.log 2>&1; echo TRAIN_EXIT=$? >> ~/train_v4.log )
p "訓練 v4 結束（$(tail -1 ~/train_v4.log)）"
( .venv/bin/hf upload Joanne0110/act_cupstacking_v4 $CK4 --repo-type model > ~/upload_model_v4.log 2>&1 ) &

until [ -f ~/evalA.done ]; do sleep 30; done
( source scripts/sim_env.sh
  p "評估 v4，預設設定，50 回合（詳細：~/rollout_v4.log）"
  PYTHONUNBUFFERED=1 python scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act --policy_checkpoint_path=$CK4 --device=cuda --enable_cameras --headless --eval_rounds=50 > ~/rollout_v4.log 2>&1 )
p "v4 預設：$(grep 'Final success rate' ~/rollout_v4.log | tail -1)"
LOG=$(grep -o "outputs/rollout/[0-9-]*.jsonl" ~/rollout_v4.log | tail -1)
uv run python scripts/store.py compare --store stores/cup_stacking_v4 --spec my_specs/object_pose.ttl --rollout-log $LOG > ~/compare_v4.log 2>&1
wait
p "第二階段自動流程全部完成，Claude 會接手看結果"
echo DONE > ~/phase2.done
