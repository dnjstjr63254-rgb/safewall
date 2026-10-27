# -*- coding: utf-8 -*-
"""iTransformer · TimeMixer 시드 5개. 기존 PatchTST 결과는 그대로 두고 비교만 한다."""
import subprocess, sys, os
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))       # 저장소 루트
src = open(os.path.join(HERE, "train_hydro.py"), encoding="utf-8").read()
patched = src.replace('    args = ap.parse_args()\n\n    Z, RAW',
                      '    ap.add_argument("--seed", type=int, default=0)\n    args = ap.parse_args()\n'
                      '    torch.manual_seed(args.seed); np.random.seed(args.seed)\n\n    Z, RAW')
patched = patched.replace('torch.save(best_state, os.path.join(OUT, name + ".pt"))',
                          'torch.save(best_state, os.path.join(OUT, "%s_seed%d.pt" % (name, args.seed)))')
patched = patched.replace('json.dump(res, open(os.path.join(OUT, name + ".json"), "w"), indent=1)', 'pass')
tmp = os.path.join(HERE, "_train_hydro_new.py")
open(tmp, "w", encoding="utf-8").write(patched)
for s in range(5):
    r = subprocess.run([sys.executable, tmp, "--models", "itransformer,timemixer", "--seed", str(s),
                        "--tag", "_new_seed%d" % s],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print("seed %d 실패\n%s" % (s, r.stderr[-900:]), flush=True)
    else:
        print("seed %d 완료 | %s" % (s, " ".join(l.strip() for l in r.stdout.split("\n") if "완료  params" in l)), flush=True)
os.remove(tmp)
print("전체 완료", flush=True)
