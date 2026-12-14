import hashlib, json, math, secrets, sqlite3
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import requests
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from sizing import recommend, _features, SOLAR_MODEL, REF_OUTPUT, DEFAULTS, ORIENTATION, SHADING
from weather import geocode, get_year_weather, get_forecast

BASE = Path(__file__).resolve().parent
DB = BASE / "solarwise.db"

app = FastAPI(title="SolarWise API")
bearer = HTTPBearer()


# ---------------- database ----------------
def db():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    con = db()
    con.executescript("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE, salt TEXT, pw_hash TEXT);
    CREATE TABLE IF NOT EXISTS sessions(
        token TEXT PRIMARY KEY, user_id INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER,
        created TEXT DEFAULT CURRENT_TIMESTAMP, inputs TEXT, best TEXT);
    """)
    con.commit()
    con.close()


init_db()


def hash_pw(password, salt_hex):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 200_000).hex()


def jsonable(x):
    if isinstance(x, pd.DataFrame):
        return [jsonable(r) for r in x.to_dict("records")]
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (int, np.integer)):
        return int(x)
    return x


def current_user(cred: HTTPAuthorizationCredentials = Depends(bearer)):
    con = db()
    row = con.execute(
        "SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.token = ?",
        (cred.credentials,),
    ).fetchone()
    con.close()
    if not row:
        raise HTTPException(status_code=401, detail="Invalid or expired token. Please log in again.")
    return {"id": row["id"], "username": row["username"]}


# ---------------- request models (validation) ----------------
class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=30)
    password: str = Field(min_length=6, max_length=100)


class Inputs(BaseModel):
    city: str = Field(min_length=2, max_length=60)
    monthly_kwh: float = Field(gt=0, le=20000)
    roof_m2: float = Field(gt=0, le=5000)
    orientation: Literal["south", "east", "west", "north"] = "south"
    shading: Literal["none", "light", "heavy"] = "none"
    import_rate: Optional[float] = Field(default=None, gt=0)
    export_rate: Optional[float] = Field(default=None, ge=0)
    cost_per_kw: Optional[float] = Field(default=None, gt=0)


# ---------------- endpoints ----------------
@app.get("/")
def home():
    return {"app": "SolarWise API", "docs": "/docs", "web_app": "/app/"}


@app.post("/register", status_code=201)
def register(c: Credentials):
    salt = secrets.token_hex(16)
    con = db()
    try:
        con.execute("INSERT INTO users(username, salt, pw_hash) VALUES (?,?,?)",
                    (c.username, salt, hash_pw(c.password, salt)))
        con.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Username already taken.")
    finally:
        con.close()
    return {"message": "Account created. Now log in."}


@app.post("/login")
def login(c: Credentials):
    con = db()
    row = con.execute("SELECT * FROM users WHERE username = ?", (c.username,)).fetchone()
    if not row or not secrets.compare_digest(row["pw_hash"], hash_pw(c.password, row["salt"])):
        con.close()
        raise HTTPException(status_code=401, detail="Wrong username or password.")
    token = secrets.token_hex(32)
    con.execute("INSERT INTO sessions(token, user_id) VALUES (?,?)", (token, row["id"]))
    con.commit()
    con.close()
    return {"token": token, "username": row["username"]}


@app.post("/recommend")
def get_recommendation(inp: Inputs, user=Depends(current_user)):
    overrides = {k: v for k, v in {
        "import_rate": inp.import_rate,
        "export_rate": inp.export_rate,
        "cost_per_kw": inp.cost_per_kw,
    }.items() if v is not None}

    try:
        place = geocode(inp.city)
        weather, source = get_year_weather(place)
        out = recommend(city=place["name"], monthly_kwh=inp.monthly_kwh, roof_m2=inp.roof_m2,
                        orientation=inp.orientation, shading=inp.shading, weather=weather, **overrides)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    if "error" in out:
        raise HTTPException(status_code=422, detail=out["error"])

    result = jsonable(out)
    result["location"] = place
    result["weather_source"] = source
    if place["country"] != "Pakistan":
        result["warning"] = ("This location is outside Pakistan. The default tariffs and costs are "
                             "Pakistan placeholders in PKR, and the model was trained on limited data, "
                             "so treat the result as a rough estimate.")

    con = db()
    con.execute("INSERT INTO history(user_id, inputs, best) VALUES (?,?,?)",
                (user["id"], json.dumps(inp.model_dump()), json.dumps(result["best"])))
    con.commit()
    con.close()
    return result


@app.get("/forecast")
def forecast(city: str, size_kw: float = 3.0,
             orientation: Literal["south", "east", "west", "north"] = "south",
             shading: Literal["none", "light", "heavy"] = "none",
             user=Depends(current_user)):
    if not (0 < size_kw <= 100):
        raise HTTPException(status_code=422, detail="size_kw must be between 0 and 100.")
    try:
        place = geocode(city)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    try:
        w = get_forecast(place)
    except (requests.RequestException, KeyError, ValueError):
        raise HTTPException(status_code=503, detail="The live forecast is unavailable right now. Try again later.")

    rel = np.clip(SOLAR_MODEL.predict(_features(w)), 0, None) / REF_OUTPUT
    w["kwh"] = rel * DEFAULTS["performance_ratio"] * DEFAULTS["calibration"] * ORIENTATION[orientation] * SHADING[shading] * size_kw
    w["date"] = w["time"].dt.date.astype(str)
    daily = w.groupby("date")["kwh"].sum()
    return {"location": place, "size_kw": size_kw,
            "daily_kwh": [{"date": d, "kwh": round(float(v), 1)} for d, v in daily.items()]}


@app.get("/history")
def history(user=Depends(current_user)):
    con = db()
    rows = con.execute(
        "SELECT created, inputs, best FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 10",
        (user["id"],),
    ).fetchall()
    con.close()
    return [{"created": r["created"], "inputs": json.loads(r["inputs"]), "best": json.loads(r["best"])}
            for r in rows]


@app.get("/model-info")
def model_info():
    clean = BASE.parent / "data" / "clean"
    return {
        "solar": jsonable(pd.read_csv(clean / "solar_results.csv")),
        "demand": jsonable(pd.read_csv(clean / "demand_results.csv")),
    }
