from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sys
from pathlib import Path

# Add src/ directory to Python path
API_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = API_DIR.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from api.routes import router

app = FastAPI(
    title="FedPhish API Adapter",
    description="A lightweight API adapter connecting the React UI with the FedPhish Python model and artifacts.",
    version="1.0.0"
)

# CORS configuration for React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=True)
