# app.py
import os
from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# .env 로드 — routes 아래 모듈들이 import 시점에 환경변수를 읽으므로 routes import보다 먼저 실행한다
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from routes import router

app = FastAPI()

# CORS (필요하면 origin 나중에 좁히기)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 라우터 등록
app.include_router(router)
