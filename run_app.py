# -*- coding: utf-8 -*-
"""앱 실행기 — 전역 환경을 건드리지 않고 .deps 의 starlette 를 먼저 쓴다.

langgraph 가 starlette 1.7 을 올려 fastapi 0.117 이 깨지므로,
이 폴더 전용으로 starlette 0.48 을 .deps 에 두고 경로 앞에 끼운다.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".deps"))
os.chdir(HERE)

import starlette
print("starlette", starlette.__version__, "·", os.path.dirname(starlette.__file__), flush=True)

import uvicorn
uvicorn.run("app.main:app", host="127.0.0.1", port=8000, log_level="info")
