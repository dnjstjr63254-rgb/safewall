# -*- coding: utf-8 -*-
"""관측소 코드 조회 — 팔당대교/잠수교/행주대교를 이름으로 찾는다."""
import json, os, sys, urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KEY_FILE = os.path.join(REPO, "hydro", "key.txt")
TARGETS = ["팔당", "잠수", "행주"]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    if not os.path.exists(KEY_FILE):
        print("인증키 파일이 없습니다:", KEY_FILE)
        print("메모장으로 열어 인증키만 한 줄 붙여넣고 저장하세요.")
        return
    key = open(KEY_FILE, encoding="utf-8").read().strip()
    if not key:
        print("인증키가 비어 있습니다."); return

    for kind, code_field, name_fields in (
            ("waterlevel", "wlobscd", ("obsnm", "wlobsnm")),
            ("rainfall", "rfobscd", ("obsnm", "rfobsnm"))):
        url = "https://api.hrfco.go.kr/%s/%s/info.json" % (key, kind)
        try:
            d = get(url)
        except Exception as e:
            print("[%s] 요청 실패: %s" % (kind, e)); continue
        if "content" not in d:
            print("[%s] 응답 이상: %s" % (kind, str(d)[:200])); continue

        rows = d["content"]
        print("\n=== %s 관측소 %d개 중 검색 ===" % (kind, len(rows)))
        hit = 0
        for r in rows:
            nm = next((r[f] for f in name_fields if f in r), "")
            if any(t in str(nm) for t in TARGETS):
                code = r.get(code_field, "")
                addr = r.get("addr", "")
                print("  %-12s %-14s %s" % (code, nm, addr))
                hit += 1
        if hit == 0:
            print("  일치 없음 — 첫 행 필드 확인:")
            print("  ", json.dumps(rows[0], ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()
