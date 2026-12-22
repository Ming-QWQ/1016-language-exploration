@echo off
cd /d "%~dp0\.."
.venv\Scripts\python.exe -m langexp.tangram_queue --agents A B E2 --conds none --n-actions 4 --seeds 0 1 --max-procs 12 --out runs_tangram_kc --suffix _kcS5R3 --extra "--layout corridor --room-size 5 --rows 3 --max-steps 200 --total-steps 500000 --eval-every 20000 --eval-episodes 40" > runs_tangram_kc\queue_S5R3.log 2>&1
