"""FedVerify API -- FastAPI service wrapping the real SNARK prover,
on-chain bridge, FL security experiments, and gate-dominance audit tooling
so the React frontend can drive them live.

Run from the project root:
    python -m uvicorn backend.main:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import audit, chain, fl, pipeline, results, snark

app = FastAPI(title="FedVerify API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(snark.router)
app.include_router(chain.router)
app.include_router(fl.router)
app.include_router(pipeline.router)
app.include_router(results.router)
app.include_router(audit.router)


@app.get("/api/health")
def health():
    return {"status": "ok"}
