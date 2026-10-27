# -*- coding: utf-8 -*-
"""행주대교 수위 1/3/6h 예측 — PatchTST · LSTM · DLinear · Persistence 동일조건 비교.

입력  최근 96h × 4변수 (팔당 강수·수위, 잠수교 수위, 행주 수위)
출력  행주 수위 +1h, +3h, +6h
"""
import argparse, json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))       # 저장소 루트
H = os.path.join(REPO, "hydro"); OUT = os.path.join(REPO, "실험결과", "hydro")
os.makedirs(OUT, exist_ok=True)
COLS = ["paldang_rf", "paldang_wl", "jamsu_wl", "haengju_wl"]
TGT = 3                                     # haengju_wl 인덱스
HORIZONS = [1, 3, 6]
LOOK = 96
DEV = "cuda"


# ---------------- 데이터 ----------------
def load():
    df = pd.read_csv(os.path.join(H, "hydro_1H_processed.csv"), index_col="time", parse_dates=True)
    sc = json.load(open(os.path.join(H, "scaler.json")))
    Z = df[[c + "_z" for c in COLS]].values.astype(np.float32)       # 정규화 값
    RAW = df["haengju_wl"].values.astype(np.float32)                 # 원단위 (평가용)
    split = df["split"].values
    month = df.index.month.values
    return Z, RAW, split, month, sc


def windows(Z, split, name):
    """NaN 없는 구간만 윈도우로 만든다. 반환: 예측 기준 시각 t 의 배열."""
    n = len(Z); ok = ~np.isnan(Z).any(1)
    idx = []
    for t in range(LOOK, n - max(HORIZONS)):
        if split[t] != name:
            continue
        if ok[t - LOOK:t].all() and all(ok[t + h] for h in HORIZONS):
            idx.append(t)
    return np.array(idx)


class DS(torch.utils.data.Dataset):
    def __init__(self, Z, idx):
        self.Z, self.idx = torch.from_numpy(Z), idx
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        t = self.idx[i]
        x = self.Z[t - LOOK:t]                                     # (96, 4)
        y = torch.stack([self.Z[t + h, TGT] for h in HORIZONS])   # (3,)
        return x, y


# ---------------- 모델 ----------------
class Persistence(nn.Module):
    def forward(self, x):
        return x[:, -1, TGT:TGT + 1].repeat(1, len(HORIZONS))


class DLinear(nn.Module):
    """Zeng et al. 2023. 이동평균으로 추세/잔차 분해 후 각각 선형."""
    def __init__(self, k=25):
        super().__init__()
        self.k = k
        self.lt = nn.Linear(LOOK * len(COLS), len(HORIZONS))
        self.ls = nn.Linear(LOOK * len(COLS), len(HORIZONS))
    def forward(self, x):
        pad = self.k // 2
        xp = torch.cat([x[:, :1].repeat(1, pad, 1), x, x[:, -1:].repeat(1, pad, 1)], 1)
        trend = nn.functional.avg_pool1d(xp.transpose(1, 2), self.k, 1).transpose(1, 2)
        seas = x - trend
        return self.lt(trend.flatten(1)) + self.ls(seas.flatten(1))


class LSTM(nn.Module):
    def __init__(self, h=64, layers=2):
        super().__init__()
        self.rnn = nn.LSTM(len(COLS), h, layers, batch_first=True, dropout=0.1)
        self.head = nn.Linear(h, len(HORIZONS))
    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(o[:, -1])


class PatchTST(nn.Module):
    """Nie et al. 2023. 패치 임베딩 + 채널 독립 트랜스포머 인코더."""
    def __init__(self, patch=16, stride=8, d=64, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_patch = (LOOK - patch) // stride + 1
        self.embed = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, n_patch, d))
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(len(COLS) * n_patch * d, len(HORIZONS))
        self.drop = nn.Dropout(drop)
    def forward(self, x):                                    # (B, L, C)
        B, L, C = x.shape
        x = x.transpose(1, 2)                                # (B, C, L)
        x = x.unfold(2, self.patch, self.stride)             # (B, C, N, P)
        x = x.reshape(B * C, -1, self.patch)                 # 채널 독립
        z = self.drop(self.embed(x) + self.pos)
        z = self.enc(z)                                      # (B*C, N, d)
        z = z.reshape(B, -1)
        return self.head(z)



class RevIN(nn.Module):
    """Kim et al. 2022. 윈도우마다 자기 평균·분산으로 정규화하고 출력에서 되돌린다.

    수위는 갈수기와 홍수기의 기준선 자체가 달라 전역 통계 하나로는 맞지 않는다.
    윈도우별로 기준선을 떼어내면 모델은 '변화 모양'만 배우면 된다.
    """
    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(c))
        self.b = nn.Parameter(torch.zeros(c))
    def norm(self, x):                                   # (B, L, C)
        self.mu = x.mean(1, keepdim=True)
        self.sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + self.eps)
        return (x - self.mu) / self.sd * self.w + self.b
    def denorm(self, y, ch):                             # (B, H) — 대상 채널만 복원
        y = (y - self.b[ch]) / (self.w[ch] + self.eps)
        return y * self.sd[:, 0, ch:ch + 1] + self.mu[:, 0, ch:ch + 1]


class PatchTSTRevIN(PatchTST):
    """PatchTST + RevIN. 나머지 구조는 동일해 모듈 효과만 분리된다."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.rev = RevIN(len(COLS))
    def forward(self, x):
        x = self.rev.norm(x)
        return self.rev.denorm(super().forward(x), TGT)



class ITransformer(nn.Module):
    """Liu et al. 2024. 시각이 아니라 '변수' 하나를 토큰으로 두고 변수 간 어텐션을 건다.

    PatchTST 가 채널을 독립 처리하는 것과 정반대 설계다. 상류 수위·강수가
    하류 수위에 미치는 관계를 어텐션이 직접 학습한다는 것이 이 구조의 주장이다.
    """
    def __init__(self, d=64, heads=4, layers=2, drop=0.1):
        super().__init__()
        self.embed = nn.Linear(LOOK, d)
        enc = nn.TransformerEncoderLayer(d, heads, d * 2, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, len(HORIZONS))
        self.drop = nn.Dropout(drop)
    def forward(self, x):                                # (B, L, C)
        z = self.embed(x.transpose(1, 2))                # (B, C, d)  변수 = 토큰
        z = self.enc(self.drop(z))
        return self.head(z[:, TGT])                      # 대상 변수 토큰만 사용


class MovingAvg(nn.Module):
    def __init__(self, k):
        super().__init__(); self.k = k
    def forward(self, x):                                # (B, L, D)
        pad = self.k // 2
        xp = torch.cat([x[:, :1].repeat(1, pad, 1), x, x[:, -1:].repeat(1, pad, 1)], 1)
        return nn.functional.avg_pool1d(xp.transpose(1, 2), self.k, 1).transpose(1, 2)


class PDM(nn.Module):
    """Past-Decomposable-Mixing. 계절 성분은 미세→거친, 추세 성분은 거친→미세로 섞는다."""
    def __init__(self, Ls, d, k=25):
        super().__init__()
        self.dec = MovingAvg(k)
        self.season = nn.ModuleList([nn.Linear(Ls[i], Ls[i + 1]) for i in range(len(Ls) - 1)])
        self.trend = nn.ModuleList([nn.Linear(Ls[i + 1], Ls[i]) for i in range(len(Ls) - 1)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in Ls])
    def forward(self, xs):
        S, T = [], []
        for x in xs:
            t = self.dec(x); S.append(x - t); T.append(t)
        for i in range(len(S) - 1):                      # 계절: 짧은 주기가 긴 주기를 보정
            S[i + 1] = S[i + 1] + self.season[i](S[i].transpose(1, 2)).transpose(1, 2)
        for i in range(len(T) - 2, -1, -1):              # 추세: 큰 흐름이 세부를 보정
            T[i] = T[i] + self.trend[i](T[i + 1].transpose(1, 2)).transpose(1, 2)
        return [self.norm[i](xs[i] + S[i] + T[i]) for i in range(len(xs))]


class TimeMixer(nn.Module):
    """Wang et al. 2024. 96/48/24h 세 해상도로 나눠 섞고, 해상도별 예측을 합친다.

    수위는 시간 단위 변동과 며칠짜리 상승 추세가 겹쳐 있어 다중 해상도가 맞을 수 있다.
    """
    def __init__(self, scales=(1, 2, 4), d=64, layers=2, k=25, drop=0.1):
        super().__init__()
        self.scales = scales
        Ls = [LOOK // s for s in scales]
        self.embed = nn.Linear(len(COLS), d)
        self.blocks = nn.ModuleList([PDM(Ls, d, k) for _ in range(layers)])
        self.pred = nn.ModuleList([nn.Linear(L, len(HORIZONS)) for L in Ls])
        self.out = nn.ModuleList([nn.Linear(d, 1) for _ in Ls])
        self.drop = nn.Dropout(drop)
    def forward(self, x):                                # (B, L, C)
        xs = []
        for s in self.scales:
            xi = x if s == 1 else nn.functional.avg_pool1d(x.transpose(1, 2), s, s).transpose(1, 2)
            xs.append(self.drop(self.embed(xi)))         # (B, L/s, d)
        for b in self.blocks:
            xs = b(xs)
        y = 0
        for i, z in enumerate(xs):                       # Future-Multipredictor-Mixing
            h = self.pred[i](z.transpose(1, 2)).transpose(1, 2)
            y = y + self.out[i](h).squeeze(-1)
        return y / len(xs)


MODELS = {"persistence": Persistence, "dlinear": DLinear, "lstm": LSTM, "patchtst": PatchTST, "patchtst_revin": PatchTSTRevIN,
          "itransformer": ITransformer, "timemixer": TimeMixer}


# ---------------- 평가 ----------------
def evaluate(model, Z, idx, sc, month):
    mu, sd = sc["mean"]["haengju_wl"], sc["std"]["haengju_wl"]
    dl = torch.utils.data.DataLoader(DS(Z, idx), 1024, shuffle=False)
    P, T = [], []
    model.eval()
    with torch.no_grad():
        for x, y in dl:
            P.append(model(x.to(DEV)).cpu()); T.append(y)
    P = torch.cat(P).numpy() * sd + mu
    T = torch.cat(T).numpy() * sd + mu                        # 원단위 m
    flood = np.isin(month[idx], [6, 7, 8, 9])
    res = {}
    for j, h in enumerate(HORIZONS):
        p, t = P[:, j], T[:, j]
        def m(mask):
            e = p[mask] - t[mask]
            rmse = float(np.sqrt((e ** 2).mean())); mae = float(np.abs(e).mean())
            nse = float(1 - (e ** 2).sum() / ((t[mask] - t[mask].mean()) ** 2).sum())
            return dict(rmse=rmse, mae=mae, nse=nse, n=int(mask.sum()))
        res["%dh" % h] = dict(all=m(np.ones_like(flood, dtype=bool)), flood=m(flood), normal=m(~flood))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="persistence,dlinear,lstm,patchtst")
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    Z, RAW, split, month, sc = load()
    itr, iva, ite = windows(Z, split, "train"), windows(Z, split, "val"), windows(Z, split, "test")
    print("윈도우  train %d  val %d  test %d" % (len(itr), len(iva), len(ite)), flush=True)
    ltr = torch.utils.data.DataLoader(DS(Z, itr), args.batch, shuffle=True, drop_last=True)
    lva = torch.utils.data.DataLoader(DS(Z, iva), 1024, shuffle=False)

    summary = {}
    for name in args.models.split(","):
        model = MODELS[name]().to(DEV)
        npar = sum(p.numel() for p in model.parameters())
        t0 = time.time()
        if npar > 0:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
            best, bad, best_state = 1e9, 0, None
            for ep in range(args.epochs):
                model.train()
                for x, y in ltr:
                    x, y = x.to(DEV), y.to(DEV)
                    opt.zero_grad()
                    loss = nn.functional.mse_loss(model(x), y)
                    loss.backward(); opt.step()
                sch.step()
                model.eval(); se = n = 0
                with torch.no_grad():
                    for x, y in lva:
                        se += ((model(x.to(DEV)).cpu() - y) ** 2).sum().item(); n += y.numel()
                vr = (se / n) ** .5
                if vr < best:
                    best, bad = vr, 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                if ep % 10 == 0 or bad == 0:
                    print("  %-11s ep %3d  val RMSE(z) %.4f  (best %.4f)" % (name, ep + 1, vr, best), flush=True)
                if bad >= args.patience:
                    break
            model.load_state_dict(best_state)
            torch.save(best_state, os.path.join(OUT, name + ".pt"))
        res = evaluate(model, Z, ite, sc, month)
        res["params"] = npar; res["minutes"] = (time.time() - t0) / 60
        summary[name] = res
        json.dump(res, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
        print("%s 완료  params %s  %.1f분" % (name, format(npar, ","), res["minutes"]), flush=True)
        print("  %5s %8s %8s %8s | 홍수기 %8s | 평시 %8s" % ("", "RMSE", "MAE", "NSE", "RMSE", "RMSE"), flush=True)
        for h in HORIZONS:
            r = res["%dh" % h]
            print("  %4dh %8.3f %8.3f %8.3f | %14.3f | %12.3f" %
                  (h, r["all"]["rmse"], r["all"]["mae"], r["all"]["nse"],
                   r["flood"]["rmse"], r["normal"]["rmse"]), flush=True)
        print(flush=True)
    json.dump(summary, open(os.path.join(OUT, "summary%s.json" % args.tag), "w"), indent=1)
    print("저장:", OUT, flush=True)


if __name__ == "__main__":
    main()
