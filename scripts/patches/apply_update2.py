# apply_update2.py -- run once from the 1016proj folder
import io
def rep(p, pairs):
    s = io.open(p, encoding="utf-8").read()
    for o, n in pairs:
        assert s.count(o) == 1, (p, o[:60], s.count(o))
        s = s.replace(o, n)
    io.open(p, "w", encoding="utf-8", newline="\n").write(s); print("updated", p)
rep("langexp/train.py", [("eval_every=10_000,", "eval_every=25_000,")])
rep("langexp/batch.py", [
 ('    ap.add_argument("--vocabs", default="easy,hard")\n',
  '    ap.add_argument("--vocabs", default="easy,hard")\n'
  '    ap.add_argument("--only", default=None,\n'
  '                    help="comma list of configs to run, e.g. A_none,B_easy (overrides --agents/--vocabs)")\n'
  '    ap.add_argument("--machine", choices=["win", "mac"], default=None,\n'
  '                    help="preset split of the 10 configs between the two laptops")\n'),
 ('    configs = [(ag, v) for ag, v in main_configs(tuple(a.vocabs.split(","))) if ag in agents]\n',
  '    configs = [(ag, v) for ag, v in main_configs(tuple(a.vocabs.split(","))) if ag in agents]\n'
  '    only = a.only.split(",") if a.only else (MACHINE_SPLIT[a.machine] if a.machine else None)\n'
  '    if only:\n'
  '        configs = [(ag, v) for ag, v in main_configs() if f"{ag}_{v}" in only]\n'),
 ('def parse_seeds(s: str) -> list[int]:\n',
  '# One seed per config: the 10 configs are split so both laptops finish in one wave.\n'
  '# Windows (6 workers) takes the slower language-state agents; Mac (4 workers) the rest.\n'
  'MACHINE_SPLIT = {\n'
  '    "win": ["C_easy", "C_hard", "Cp_none", "D_easy", "D_hard", "A_none"],\n'
  '    "mac": ["B_easy", "B_hard", "E_none", "E2_none"],\n'
  '}\n\n\n'
  'def parse_seeds(s: str) -> list[int]:\n'),
])
rep("README.md", [
 ("python -m langexp.batch --seeds 0-5 --workers 6 -- <pilot settings, e.g. --size 6 --n-distractors 1 --total-steps 500000>",
  "python -m langexp.batch --seeds 0 --machine win --workers 6 -- <pilot settings, e.g. --total-steps 500000 --beta 0.05>"),
])
print("done")
