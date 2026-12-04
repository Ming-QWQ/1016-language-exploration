@echo off
cd /d "C:\Users\11709\OneDrive\Desktop\1016proj"
.venv\Scripts\python.exe -m langexp.tangram_queue --agents B C Cp D --conds none 0:0.1 0:0.3 0:1 1:1 --n-actions 4 --seeds 0 1 --max-procs 14 --out C:\Users\11709\1016runs\runs_tangram_kc_main --suffix _kcS5R3 --extra "--layout corridor --room-size 5 --rows 3 --max-steps 200 --total-steps 1000000 --eval-every 25000 --eval-episodes 40" >> C:\Users\11709\1016runs\runs_tangram_kc_main\queue_win_2.log 2>&1
