#!/bin/bash
# Phase 4: (A) more data at the original (v4_extra) distribution -> v6 = v4 + v6_extra; train; eval.
#          (B) meanwhile: eval-seed repeat for v4/v5 at horizon 50, and lighting stress tests on v4.
cd ~/physical-ai26-course-project
unset CONDA_PREFIX CONDA_DEFAULT_ENV; export PATH=$HOME/.local/bin:$PATH
p(){ echo "[$(TZ=Asia/Taipei date '+%m/%d %H:%M')] $*" >> ~/progress.log; }
H=$HOME/.cache/huggingface/lerobot/Joanne0110
CK4=outputs/train/act_cupstacking_v4/checkpoints/last/pretrained_model
CK5=outputs/train/act_cupstacking_v5/checkpoints/last/pretrained_model
CK6=outputs/train/act_cupstacking_v6/checkpoints/last/pretrained_model

ev(){ # name ckpt task seed store
  ( source scripts/sim_env.sh
    PYTHONUNBUFFERED=1 python scripts/rollout.py --task=$3 --policy_type=lerobot-act --policy_checkpoint_path=$2 --policy_action_horizon=50 --seed=$4 --device=cuda --enable_cameras --headless --eval_rounds=50 > ~/rollout_$1.log 2>&1 )
  p "$1：$(grep 'Final success rate' ~/rollout_$1.log | tail -1)"
  LOG=$(grep -o "outputs/rollout/[0-9-]*.jsonl" ~/rollout_$1.log | tail -1)
  uv run python scripts/store.py compare --store $5 --spec my_specs/object_pose.ttl --rollout-log $LOG > ~/compare_$1.log 2>&1
}

# lighting stress-test copies of the eval file (only the light intensity range and task id differ)
sed -e 's/intensity_range=(2500.0, 8000.0)/intensity_range=(800.0, 1200.0)/' -e 's/Public-CupStacking-Eval-v0/Public-CupStacking-EvalDim-v0/' eval/cup_stacking_eval.py > eval/cup_stacking_eval_dim.py
sed -e 's/intensity_range=(2500.0, 8000.0)/intensity_range=(12000.0, 16000.0)/' -e 's/Public-CupStacking-Eval-v0/Public-CupStacking-EvalBright-v0/' eval/cup_stacking_eval.py > eval/cup_stacking_eval_bright.py
grep -q "800.0, 1200.0" eval/cup_stacking_eval_dim.py && grep -q "12000.0, 16000.0" eval/cup_stacking_eval_bright.py || p "燈光檔建立失敗"

# restore the original generator ranges (the ones v4_extra was recorded with)
git checkout packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py

(
  p "第四輪：用原始範圍再錄 150 次（v6_extra，seed 8；詳細：~/record_v6.log）"
  ( source scripts/sim_env.sh; export HF_USER=Joanne0110
    PYTHONUNBUFFERED=1 python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 150 --device cuda --enable_cameras --headless --seed 8 --record --use_lerobot_recorder --lerobot_dataset_repo_id Joanne0110/cup_stacking_v6_extra > ~/record_v6.log 2>&1 )
  p "v6_extra 錄完：$(grep -c 'success\.' ~/record_v6.log) 次成功 / 150 次"
  ( .venv/bin/hf upload Joanne0110/cup_stacking_v6_extra datasets/Joanne0110/cup_stacking_v6_extra --repo-type dataset > ~/upload_v6x.log 2>&1 ) &
  ln -sfn $PWD/datasets/Joanne0110/cup_stacking_v6_extra $H/cup_stacking_v6_extra
  .venv/bin/lerobot-edit-dataset --repo_id Joanne0110/cup_stacking_v6 --operation.type merge --operation.repo_ids '["Joanne0110/cup_stacking_v4", "Joanne0110/cup_stacking_v6_extra"]' > ~/merge_v6.log 2>&1
  ln -sfn $H/cup_stacking_v6 datasets/Joanne0110/cup_stacking_v6
  uv run python scripts/store.py ingest --dataset datasets/Joanne0110/cup_stacking_v6 > ~/verify_v6.log 2>&1
  uv run python scripts/store.py verify --store stores/cup_stacking_v6 --spec my_specs/object_pose.ttl --format text >> ~/verify_v6.log 2>&1
  p "v6 合併完成（$(grep -m1 '^Episodes' ~/verify_v6.log)）覆蓋率：$(grep -E '^\[(blue|pink)_cup\]' ~/verify_v6.log | sed 's/.*covered/覆蓋/' | tr '\n' ' ')"
  ( .venv/bin/hf upload Joanne0110/cup_stacking_v6 $H/cup_stacking_v6 --repo-type dataset > ~/upload_v6.log 2>&1 ) &
  p "開始訓練 v6（100000 步，約 3 小時；詳細：~/train_v6.log）"
  ( source .venv/bin/activate
    PYTHONUNBUFFERED=1 lerobot-train --dataset.repo_id=Joanne0110/cup_stacking_v6 --dataset.root=$H/cup_stacking_v6 --dataset.video_backend=pyav --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 --policy.push_to_hub=false --steps=100000 --output_dir=outputs/train/act_cupstacking_v6 --job_name=act_cupstacking_v6 --wandb.enable=true > ~/train_v6.log 2>&1; echo TRAIN_EXIT=$? >> ~/train_v6.log )
  p "訓練 v6 結束（$(tail -1 ~/train_v6.log)）"
  ( .venv/bin/hf upload Joanne0110/act_cupstacking_v6 $CK6 --repo-type model > ~/upload_model_v6.log 2>&1 ) &
  until [ -f ~/evalB.done ]; do sleep 30; done
  ev v6_h50_s42 $CK6 eval/cup_stacking_eval.py 42 stores/cup_stacking_v6
  ev v6_h50_s7  $CK6 eval/cup_stacking_eval.py 7  stores/cup_stacking_v6
  wait
) &
A=$!

(
  p "第四輪評估：換一組隨機種子（seed 7）重測 v4、v5，看結果穩不穩定"
  ev v4_h50_s7 $CK4 eval/cup_stacking_eval.py 7 stores/cup_stacking_v4
  ev v5_h50_s7 $CK5 eval/cup_stacking_eval.py 7 stores/cup_stacking_v5
  p "燈光測試：v4，燈光很暗（800–1200，評估檔原本是 2500–8000）"
  ev v4_h50_dim    $CK4 eval/cup_stacking_eval_dim.py    42 stores/cup_stacking_v4
  p "燈光測試：v4，燈光很亮（12000–16000）"
  ev v4_h50_bright $CK4 eval/cup_stacking_eval_bright.py 42 stores/cup_stacking_v4
  echo DONE > ~/evalB.done
) &

wait
p "第四輪自動流程全部完成，Claude 會接手看結果"
echo DONE > ~/phase4.done
