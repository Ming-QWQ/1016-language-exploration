@echo off
cd /d "C:\Users\11709\OneDrive\Desktop\1016proj"
.venv\Scripts\python.exe -m langexp.tangram --agent BE --lang keyfeas_out\tangram\tangram_rooms_lang.npz --layout rooms --room-size 7 --rows 2 --cols 2 --distractors 6 --max-steps 240 --total-steps 500000 --eval-every 25000 --n-actions 4 --recurrent --seed 0 --out C:\Users\11709\1016runs\runs_tangram_complex --center-events > C:\Users\11709\1016runs\runs_tangram_complex\log_BE.txt 2>&1
