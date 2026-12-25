cd ~/physical-ai26-course-project
unset CONDA_PREFIX CONDA_DEFAULT_ENV; export PATH=$HOME/.local/bin:$PATH
p(){ echo "[$(TZ=Asia/Taipei date '+%m/%d %H:%M')] $*" >> ~/progress.log; }
PY=.venv/bin/python
p "發現錯誤：補錄時改範圍的指令沒有執行（找不到 python），v4 補錄其實用的是原始範圍。修正後重新做：先測左上角，再重新補錄"
$PY ~/setrange.py "-0.15,-0.10" "-0.04,0.06" "-0.07,0.13" "-0.05,0.15" > ~/setrange_probe2.log 2>&1 || { p "改範圍失敗，停止"; exit 1; }
p "（重做）左上角測試：藍杯只放左上角兩格，20 次（詳細：~/probe_topleft2.log）"
( source scripts/sim_env.sh; PYTHONUNBUFFERED=1 python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 20 --device cuda --enable_cameras --headless --seed 6 > ~/probe_topleft2.log 2>&1 )
p "（重做）左上角測試：$(grep -c 'success\.' ~/probe_topleft2.log) / 20 成功"
$PY ~/setrange.py "-0.15,0.05" "-0.04,0.06" "-0.07,0.13" "-0.05,0.15" > ~/setrange_v5.log 2>&1 || { p "改範圍失敗，停止"; exit 1; }
p "（重做）補錄：藍杯放上面兩排、橫向全範圍，粉杯照 v3 範圍，150 次（詳細：~/record_v5.log）"
( source scripts/sim_env.sh; export HF_USER=Joanne0110
  PYTHONUNBUFFERED=1 python scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 150 --device cuda --enable_cameras --headless --seed 7 --record --use_lerobot_recorder --lerobot_dataset_repo_id Joanne0110/cup_stacking_v5_extra > ~/record_v5.log 2>&1 )
p "（重做）補錄完成：$(grep -c 'success\.' ~/record_v5.log) 次成功 / 150 次"
.venv/bin/hf upload Joanne0110/cup_stacking_v5_extra datasets/Joanne0110/cup_stacking_v5_extra --repo-type dataset > ~/upload_v5x.log 2>&1
echo DONE > ~/fix_record.done
