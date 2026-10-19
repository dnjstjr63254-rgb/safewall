# -*- coding: utf-8 -*-
"""SafeWall — 결함 진단 × 수위 예측 → 위험 판정 플랫폼 백엔드.

실행:  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
import os, shutil, sys, threading, time, uuid
from datetime import datetime
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db, hydro, risk
from models import Vision, Hydro

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD = os.path.join(ROOT, "app", "uploads"); os.makedirs(UPLOAD, exist_ok=True)
STATIC = os.path.join(ROOT, "app", "static")

app = FastAPI(title="SafeWall", version="0.3")
db.init()
vision, hyd = Vision(), Hydro()
_state = {"water_error": None}


# ---------- 수위 갱신 (매시간) ----------
def refresh_water():
    try:
        W, times, filled = hydro.fetch_window()
        h1, h3, h6 = hyd.forecast(W)
        db.put_water(times[-1], float(W[-1, 3]), h1, h3, h6, filled)
        _state["water_error"] = None
    except Exception as e:
        _state["water_error"] = str(e)


def _loop():
    while True:
        refresh_water()
        time.sleep(3600)


threading.Thread(target=_loop, daemon=True).start()


def _forecast_obj():
    w = db.latest_water()
    if not w: return None
    return risk.WaterForecast(w["current"], w["h1"], w["h3"], w["h6"], w["at"])


def _diag_obj(site_id):
    d = db.latest_diagnosis(site_id)
    return risk.Diagnosis(d["probs"], d["at"]) if d else None


# ---------- 라우트 ----------
@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/api/sites")
def sites():
    now = datetime.now()
    out = []
    for s in db.sites():
        d = db.latest_diagnosis(s["id"])
        out.append({**s, "last_diagnosis": d["at"].isoformat() if d else None,
                    "last_top": d["top"] if d else None})
    order = risk.reinspection_priority(
        [{"name": s["name"], "diagnosis": _diag_obj(s["id"])} for s in db.sites()], now)
    return {"sites": out, "reinspection": order}


@app.post("/api/diagnose")
async def diagnose(site: str = Form(...), image: UploadFile = File(...)):
    sid = db.add_site(site)
    ext = os.path.splitext(image.filename or "x.jpg")[1] or ".jpg"
    path = os.path.join(UPLOAD, "%s_%s%s" % (datetime.now().strftime("%Y%m%d_%H%M%S"), uuid.uuid4().hex[:6], ext))
    with open(path, "wb") as f:
        shutil.copyfileobj(image.file, f)
    probs, boxes, (W, H) = vision.diagnose(path)
    top = max(probs, key=probs.get)
    db.add_diagnosis(sid, os.path.basename(path), probs, boxes, top)
    res = risk.assess(risk.Diagnosis(probs, datetime.now()), _forecast_obj())
    db.add_assessment(sid, res)
    return {"site": site, "image": os.path.basename(path), "size": [W, H],
            "probs": {k: round(v, 4) for k, v in probs.items()}, "top": top, "top_ko": risk.KO[top],
            "boxes": boxes, "assessment": res}


@app.get("/api/water")
def water():
    w = db.latest_water()
    if not w:
        refresh_water(); w = db.latest_water()
    if not w:
        raise HTTPException(503, "수위 자료 없음: %s" % _state["water_error"])
    return {"latest": {**w, "at": w["at"].isoformat()}, "history": db.water_history(48),
            "levels": {"attn": risk.ATTN_LEVEL_M, "warn": risk.WARN_LEVEL_M, "alarm": risk.ALARM_LEVEL_M, "severe": risk.SEVERE_LEVEL_M}, "error": _state["water_error"]}


@app.get("/api/risk/{site_id}")
def site_risk(site_id: int):
    s = next((x for x in db.sites() if x["id"] == site_id), None)
    if not s: raise HTTPException(404, "시설물 없음")
    d = db.latest_diagnosis(site_id); w = db.latest_water()
    res = risk.assess(_diag_obj(site_id), _forecast_obj())
    return {"site": s, "assessment": res,
            "diagnosis": ({**d, "at": d["at"].isoformat()} if d else None),
            "water": ({**w, "at": w["at"].isoformat()} if w else None)}


@app.get("/api/history")
def history():
    return {"assessments": db.assessments(30)}


@app.get("/api/uploads/{name}")
def upload_file(name: str):
    p = os.path.join(UPLOAD, os.path.basename(name))
    if not os.path.exists(p): raise HTTPException(404)
    return FileResponse(p)


app.mount("/static", StaticFiles(directory=STATIC), name="static")
