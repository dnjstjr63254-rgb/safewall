# -*- coding: utf-8 -*-
"""시드 5개 반복 — 평균 ± 표준편차."""
import subprocess, sys, json, os, shutil
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))       # 저장소 루트
OUT = os.path.join(REPO, "실험결과", "hydro")
SEEDS = [0, 1, 2, 3, 4]
src = open(os.path.join(HERE, "train_hydro.py"), encoding="utf-8").read()
# 시드 인자 주입: main() 첫 줄에 torch.manual_seed 삽입
patched = src.replace('    args = ap.parse_args()\n\n    Z, RAW',
                      '    ap.add_argument("--seed", type=int, default=0)\n    args = ap.parse_args()\n'
                      '    torch.manual_seed(args.seed); np.random.seed(args.seed)\n\n    Z, RAW')
patched = patched.replace('json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)',
                          'json.dump(summary, open(os.path.join(OUT, "summary_seed%d.json" % args.seed), "w"), indent=1)')
patched = patched.replace('torch.save(best_state, os.path.join(OUT, name + ".pt"))',
                          'torch.save(best_state, os.path.join(OUT, "%s_seed%d.pt" % (name, args.seed)))')
patched = patched.replace('json.dump(res, open(os.path.join(OUT, name + ".json"), "w"), indent=1)',
                          'pass')
open(os.path.join(HERE, "_train_hydro_seed.py"), "w", encoding="utf-8").write(patched)
for s in SEEDS:
    print("=== seed %d ===" % s, flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, "_train_hydro_seed.py"), "--models", "dlinear,lstm,patchtst", "--seed", str(s)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    done = [l for l in r.stdout.split("\n") if "완료" in l]
    print("  " + " | ".join(l.split("  ")[0] for l in done), flush=True)
    if r.returncode != 0:
        print(r.stderr[-800:], flush=True)
os.remove(os.path.join(HERE, "_train_hydro_seed.py"))
print("\n전체 완료", flush=True)
