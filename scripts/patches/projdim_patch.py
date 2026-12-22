"""Add --proj-dim (default 32 = old behaviour, bit-identical). Run from the 1016proj root:
    python projdim_patch.py            (patches langexp/tangram.py in place, keeps tangram_u22_bak.py)
Text instruction and key image already share ONE projection matrix (Instructions.P); this only makes
its output size a flag. --proj-dim 128 -> run-name suffix _pd128; network input / replay buffer follow."""
import hashlib, os, shutil, sys
p = 'langexp/tangram.py'
s = open(p, encoding='utf-8').read()
if 'proj_dim' in s:
    sys.exit('already patched')
R = [
 ('                 frac: float = 1.0):\n        z = np.load(keys_npz, allow_pickle=True)',
  '                 frac: float = 1.0, proj_dim: int = PROJ_DIM):\n        z = np.load(keys_npz, allow_pickle=True)'),
 ('        P = np.random.default_rng(2022).normal(size=(d, PROJ_DIM)) / np.sqrt(PROJ_DIM)\n        self.P = P  # fixed for every run, so all conditions share the projection',
  '        P = np.random.default_rng(2022).normal(size=(d, proj_dim)) / np.sqrt(proj_dim)\n        self.P = P  # ONE matrix for instruction text and key images, fixed across runs (--proj-dim sets its width)'),
 ('        tab = torch.zeros(len(COLOR_NAMES), PROJ_DIM)\n',
  '        pd = int(np.asarray(key_proj).shape[1])  # projection width (PROJ_DIM unless --proj-dim)\n        tab = torch.zeros(len(COLOR_NAMES), pd)\n'),
 ('        in_ch = 11 + 3 + PROJ_DIM + PROJ_DIM + (6 if obj_color else 0)',
  '        in_ch = 11 + 3 + pd + pd + (6 if obj_color else 0)'),
 ("{'_lstm' if a.recurrent else ''}_seed{a.seed}\")",
  "{f'_pd{a.proj_dim}' if getattr(a, 'proj_dim', PROJ_DIM) != PROJ_DIM else ''}{'_lstm' if a.recurrent else ''}_seed{a.seed}\")"),
 ('    ins = Instructions(a.keys, a.alpha, a.iso, a.seed, a.noise_mode, a.noise_frac)\n',
  '    ins = Instructions(a.keys, a.alpha, a.iso, a.seed, a.noise_mode, a.noise_frac, getattr(a, "proj_dim", PROJ_DIM))\n'),
 ('ins=np.zeros((N, PROJ_DIM), np.float32)', 'ins=np.zeros((N, key_proj.shape[1]), np.float32)'),
 ('    ap.add_argument("--keys", default="keyfeas_out/tangram/tangram_keys.npz")\n',
  '    ap.add_argument("--keys", default="keyfeas_out/tangram/tangram_keys.npz")\n'
  '    ap.add_argument("--proj-dim", type=int, default=PROJ_DIM,\n'
  '                    help="width of the shared random projection for instruction text and key images (default 32)")\n'),
]
for old, new in R:
    n = s.count(old)
    if n != 1:
        sys.exit(f'expected 1 match, got {n}: {old[:70]!r}')
    s = s.replace(old, new)
shutil.copy(p, 'langexp/tangram_u22_bak.py')
open(p, 'w', encoding='utf-8', newline='').write(s)
print('patched', hashlib.sha256(open(p, 'rb').read()).hexdigest())
