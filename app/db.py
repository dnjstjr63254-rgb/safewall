# -*- coding: utf-8 -*-
"""SQLite — 시설물, 진단 이력, 수위 이력."""
import json, os, sqlite3
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "app", "safewall.db")


def conn():
    c = sqlite3.connect(PATH)
    c.row_factory = sqlite3.Row
    return c


def init():
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS sites (
            id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, kind TEXT, river TEXT, note TEXT);
        CREATE TABLE IF NOT EXISTS diagnoses (
            id INTEGER PRIMARY KEY, site_id INTEGER, at TEXT, image TEXT,
            probs TEXT, boxes TEXT, top TEXT, FOREIGN KEY(site_id) REFERENCES sites(id));
        CREATE TABLE IF NOT EXISTS water (
            at TEXT PRIMARY KEY, current REAL, h1 REAL, h3 REAL, h6 REAL, filled INTEGER);
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY, site_id INTEGER, at TEXT, grade INTEGER,
            vulnerability INTEGER, hazard INTEGER, detail TEXT);
        """)
        if c.execute("SELECT COUNT(*) FROM sites").fetchone()[0] == 0:
            c.executemany("INSERT INTO sites(name, kind, river) VALUES (?,?,?)", [
                ("석현북길 옹벽", "옹벽", "순천천 좌안"),
                ("조례동 옹벽", "옹벽", "동천 우안"),
                ("왕지동 옹벽", "옹벽", None),
                ("순천천 교량 교각", "교량", "순천천")])


def sites():
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM sites ORDER BY id")]


def add_site(name, kind="옹벽", river=None):
    with conn() as c:
        c.execute("INSERT OR IGNORE INTO sites(name, kind, river) VALUES (?,?,?)", (name, kind, river))
        return c.execute("SELECT id FROM sites WHERE name=?", (name,)).fetchone()[0]


def add_diagnosis(site_id, image, probs, boxes, top, at=None):
    with conn() as c:
        c.execute("INSERT INTO diagnoses(site_id, at, image, probs, boxes, top) VALUES (?,?,?,?,?,?)",
                  (site_id, (at or datetime.now()).isoformat(timespec="seconds"), image,
                   json.dumps(probs), json.dumps(boxes), top))


def latest_diagnosis(site_id):
    with conn() as c:
        r = c.execute("SELECT * FROM diagnoses WHERE site_id=? ORDER BY at DESC LIMIT 1", (site_id,)).fetchone()
        if not r: return None
        d = dict(r); d["probs"] = json.loads(d["probs"]); d["boxes"] = json.loads(d["boxes"])
        d["at"] = datetime.fromisoformat(d["at"]); return d


def diagnoses(site_id, limit=20):
    with conn() as c:
        rows = c.execute("SELECT id, at, top, probs FROM diagnoses WHERE site_id=? ORDER BY at DESC LIMIT ?",
                         (site_id, limit)).fetchall()
        out = []
        for r in rows:
            d = dict(r); d["probs"] = json.loads(d["probs"]); out.append(d)
        return out


def put_water(at, current, h1, h3, h6, filled):
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO water VALUES (?,?,?,?,?,?)",
                  (at.isoformat(timespec="seconds"), current, h1, h3, h6, filled))


def latest_water():
    with conn() as c:
        r = c.execute("SELECT * FROM water ORDER BY at DESC LIMIT 1").fetchone()
        if not r: return None
        d = dict(r); d["at"] = datetime.fromisoformat(d["at"]); return d


def water_history(hours=48):
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM water ORDER BY at DESC LIMIT ?", (hours,))][::-1]


def add_assessment(site_id, res, at=None):
    with conn() as c:
        c.execute("INSERT INTO assessments(site_id, at, grade, vulnerability, hazard, detail) VALUES (?,?,?,?,?,?)",
                  (site_id, (at or datetime.now()).isoformat(timespec="seconds"),
                   res["grade"], res["vulnerability"], res["hazard"], json.dumps(res, ensure_ascii=False)))


def assessments(limit=30):
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT a.at, s.name, a.grade, a.vulnerability, a.hazard FROM assessments a "
            "JOIN sites s ON s.id=a.site_id ORDER BY a.at DESC LIMIT ?", (limit,))]
