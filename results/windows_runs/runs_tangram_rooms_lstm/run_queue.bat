@echo off
cd /d "C:\Users\11709\OneDrive\Desktop\1016proj"
.venv\Scripts\python.exe -m langexp.tangram_queue --agents A B C Cp D E2 --conds none --n-actions 4 --seeds 0 1 --max-procs 14 --out C:\Users\11709\1016runs\runs_tangram_rooms_lstm --suffix _rmS5R2C2D6_lstm --extra "--recurrent --layout rooms --room-size 5 --rows 2 --cols 2 --distractors 6 --max-steps 120 --total-steps 300000 --eval-every 25000 --eval-episodes 40 --lang keyfeas_out/tangram/tangram_rooms_lang.npz --ckpt-every 50000" >> C:\Users\11709\1016runs\runs_tangram_rooms_lstm\queue_win.log 2>&1
