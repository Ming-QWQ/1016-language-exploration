# langexp: how language shapes exploration (NYU 1016 project)

Double DQN agents in a MiniGrid DoorKey task with distractor objects. Seven
agents, ten configurations, as in the plan doc:

| Agent | Exploration bonus | State input | Vocab runs |
|---|---|---|---|
| A  | none | spatial | once (`none`) |
| B  | NovelD on CLIP embeddings of event descriptions | spatial | easy, hard |
| C  | none | spatial + frozen CLIP scene embedding | easy, hard |
| Cp (C′) | none | spatial + fixed random vector per phrase | once |
| D  | as B | as C | easy, hard |
| E  | NovelD on one-hot symbolic state | spatial | once |
| E2 | NovelD on one-hot event id (no language) | spatial | once |

Compute split: **all DQN training runs on the CPU, one thread per run**; the GPU
(RTX 3070 / Apple MPS) is used only once, to precompute the CLIP embeddings.

## Code layout

```
langexp/
  vocab.py       easy / hard / nonce vocabularies, all event and scene descriptions
  env.py         DoorKey + distractors, event detector, symbolic state features
  precompute.py  CLIP embeddings + nameability manipulation check (GPU if available)
  models.py      Q network (+ language branch), RND networks
  intrinsic.py   NovelD reward shared by B, D, E, E2, with running-std scale matching
  configs.py     the 7 agents and 10 configurations
  train.py       one training run, writes the per-run log folder
  batch.py       resumable runner (skips runs that have a `done` marker)
  summarize.py   per-run metrics (AUC etc.) into one CSV
```

## 1. Install (once per machine, Python 3.10–3.12)

**Windows (PowerShell), in this folder:**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# requirements pull in the CPU build of torch; replace it with the CUDA build:
pip install --force-reinstall --no-deps torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install sympy==1.13.1
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

**Mac (Terminal), in this folder:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch
pip install -r requirements.txt
```

## 2. CLIP embeddings and manipulation check (once, on Windows)

```powershell
python -m langexp.precompute --out runs\shared --device cuda
```

Downloads CLIP ViT-B/32 (about 600 MB, once), writes `runs\shared\`
(`descriptions.csv`, `clip_easy.npy`, `clip_hard.npy`, `clip_nonce.npy`,
`clip_random.npy`, `nameability_check.csv`) and prints a PASS/FAIL summary.
Read `runs\shared\nameability_summary.txt` before any RL run: hard words must
have clearly higher CLIP entropy than easy words. If not, edit the hard words in
`langexp/vocab.py` (or switch to the `nonce` vocab) and rerun.

**Copy the whole `runs\shared` folder to the Mac** (same place, `runs/shared`),
so both machines use identical embeddings.

## 3. Smoke test (2 minutes)

```powershell
python -m langexp.batch --seeds 0 --workers 6 --out runs_smoke -- --total-steps 20000 --learning-starts 2000 --eval-every 10000 --eval-episodes 5
python -m langexp.summarize --runs runs_smoke
```

All 10 configurations should finish and print a table (success will be 0 at
this length; this only checks that everything runs).

## 4. Pilot (decide β and training length)

Defaults are already a 6×6 grid with 1 distractor, 200 steps per episode and
500k training steps. In a cloud pilot, baseline A on this setting reached about
60% training success and 28% evaluation success at 500k steps (8×8 never
succeeded within 150k steps). The pilot below picks β from two values:

```powershell
python -m langexp.batch --seeds 0-1 --workers 6 --agents A,B,E,E2 --vocabs easy --out runs_pilot_b005 -- --beta 0.05
python -m langexp.batch --seeds 0-1 --workers 6 --agents B,E,E2 --vocabs easy --out runs_pilot_b02 -- --beta 0.2
python -m langexp.summarize --runs runs_pilot_b005
python -m langexp.summarize --runs runs_pilot_b02
```

Pick the β where the bonus agents are not below baseline A (a bonus that hurts
means it drowns out the task reward). `int_ret_scaled` should be similar for B,
E and E2: the default `--int-norm episode` divides each agent's bonus by its
own mean bonus per episode, so all agents get the same bonus budget. Then fix
the settings for the main run and do not change them again.

## 5. Main experiment

Windows (seeds 0–5, 6 parallel runs):

```powershell
python -m langexp.batch --seeds 0 --machine win --workers 6 -- <pilot settings, e.g. --total-steps 500000 --beta 0.05>
```

Mac (seeds 6–9, 4 parallel runs):

```bash
python -m langexp.batch --seeds 6-9 --workers 4 -- <same pilot settings>
```

Ctrl+C stops everything; run the same command again to continue (finished runs
are skipped, unfinished ones restart). Jobs go seed by seed, so if time runs out
you still have every configuration for the lower seeds. Logs of each run are in
`runs/logs/`.

Afterwards copy the Mac's `runs/*_seed6..9` folders next to the Windows ones and run

```bash
python -m langexp.summarize --runs runs
```

## Per-run output (`runs/<agent>_<easy|hard|none>_seed<k>/`)

| File | Written | Contents |
|---|---|---|
| config.json | start, completed at end | all hyperparameters, agent spec, machine, torch version, start/end time |
| train_episodes.csv | every episode | step, extrinsic return, raw and scaled intrinsic return, length, success, ε, events this episode, new events |
| train_stats.csv | every 1000 steps | TD loss, mean Q, RND loss, raw intrinsic mean/std/max, normalisation scale, steps/s |
| eval.csv | every 10k steps | success rate, mean return, mean length over 20 greedy episodes (ε=0.05, no bonus, fixed layouts) |
| coverage.csv | every 10k steps | distinct states, events, scene descriptions, cell-visit entropy |
| events_first_seen.csv | each new event | event id, key, description in this run's vocab, step, episode |
| visit_counts.npy | every 100k + end | (snapshots, W, H) cell visit counts; steps in visit_counts_steps.npy |
| model_final.pt | end | Q and RND weights |
| done | end | empty marker used by the batch runner |

## Design choices to know about (marked GUESS in the code)

- Scene descriptions are built from per-object phrases ("a red key near, ahead")
  and the scene embedding is the mean of their CLIP embeddings plus a
  "carrying …" phrase, so every embedding comes from a 242-row lookup table.
- NovelD with several events in one step sums the bonus over events first seen
  in the episode and uses the max novelty as the "previous" novelty.
- Intrinsic reward = β · raw / (mean raw bonus per episode so far), clipped at 10
  (`--int-norm episode`). The plan's first idea, dividing by the running std
  (`--int-norm std`), gave E about 15× more bonus per episode than B in the
  smoke test, so per-episode matching is the default. β = 0.05, α = 0.5,
  RND lr 1e-4 until the pilot says otherwise.
- DQN: Double DQN, Huber loss, Adam 2.5e-4, buffer 100k, batch 64, train every
  4 steps after 10k warm-up steps, target update every 1000 steps, ε 1 → 0.05
  over the first 20% of steps, γ = 0.99.
- CLIP is loaded as `ViT-B-32-quickgelu` with the OpenAI weights (the
  architecture those weights were trained with).
- The door is always yellow (as in DoorKey); distractors are keys, balls or boxes
  in the other five colours and are never placed next to the door or the goal.
