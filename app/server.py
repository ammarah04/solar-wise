from pathlib import Path
from fastapi.staticfiles import StaticFiles
from main import app

STATIC = Path(__file__).resolve().parent / "static"
STATIC.mkdir(exist_ok=True)
app.mount("/app", StaticFiles(directory=STATIC, html=True), name="static")
