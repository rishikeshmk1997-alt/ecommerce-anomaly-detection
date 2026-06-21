from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import API_TITLE, API_VERSION, API_DESCRIPTION
from app.routers import health, predict, train


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[API] {API_TITLE} v{API_VERSION} starting up...")
    print(f"[API] Docs available at /docs")
    yield
    print("[API] Shutting down...")


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=API_DESCRIPTION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(predict.router)
app.include_router(train.router)
