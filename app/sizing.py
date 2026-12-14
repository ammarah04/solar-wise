import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

BASE = Path(__file__).resolve().parent.parent
SEL = json.load(open(BASE / "models" / "selected_features.json"))
SOLAR_MODEL = joblib.load(BASE / "models" / "solar_models.joblib")["ANN"]

# ---- Assumptions: all editable. Verify against official sources before the demo. ----
DEFAULTS = {
    "import_rate": 50.0,          # PKR per kWh   (PLACEHOLDER - verify)
    "export_rate": 11.0,          # PKR per kWh   (PLACEHOLDER - verify)
    "cost_per_kw": 140000.0,      # PKR per kW installed (PLACEHOLDER - verify)
    "calibration": 0.89,   # fitted on Islamabad, Lahore, Karachi vs PVGIS
    "performance_ratio": 0.80,    # inverter, wiring, soiling losses
    "maintenance_pct": 0.01,      # of system cost per year
    "roof_m2_per_kw": 6.0,        # roof area needed per kW
    "degradation_pct": 0.005,     # panel output loss per year
    "lifetime_years": 25,
    "max_marginal_payback": 6.0,  # years: each extra size step must pay back within this
}
ORIENTATION = {"south": 1.0, "east": 0.90, "west": 0.90, "north": 0.75}
SHADING = {"none": 1.0, "light": 0.90, "heavy": 0.75}
CANDIDATES_KW = [1, 2, 3, 5, 7, 10, 15, 20]


def _features(df):
    g = df["shortwave_radiation"].values / 1000.0
    t = df["temperature_2m"].values
    mod = t + 0.03 * df["shortwave_radiation"].values
    lag = np.r_[g[0], g[:-1]]
    out = pd.DataFrame({
        "IRRADIATION": g,
        "MODULE_TEMPERATURE": mod,
        "irr_lag_15min": lag,
        "irr_roll_1h": (g + lag) / 2,
        "irr_x_module_temp": g * mod,
        "time_of_day": pd.to_datetime(df["time"]).dt.hour.values - 0.5,
    })
    return out[SEL["solar"]]


def _reference_output():
    ref = pd.DataFrame([{
        "IRRADIATION": 1.0, "MODULE_TEMPERATURE": 55.0, "irr_lag_15min": 1.0,
        "irr_roll_1h": 1.0, "irr_x_module_temp": 55.0, "time_of_day": 12.0,
    }])[SEL["solar"]]
    return float(SOLAR_MODEL.predict(ref)[0])


def _rel_error():
    p = pd.read_csv(BASE / "data" / "clean" / "solar_predictions.csv")
    return float((p["actual"] - p["ANN"]).abs().sum() / p["actual"].sum())


REF_OUTPUT = _reference_output()
REL_ERR = _rel_error()


def load_weather(city, year=2023):
    df = pd.read_csv(BASE / "data" / "raw" / "openmeteo_pakistan_hourly.csv", parse_dates=["time"])
    df = df[(df["city"] == city) & (df["time"].dt.year == year)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No weather data for {city} in {year}")
    return df


def load_profile():
    h = pd.read_csv(BASE / "data" / "clean" / "household_features.csv", index_col=0, parse_dates=True)
    p = h.groupby("hour")["energy_kwh"].mean()
    return (p / p.sum()).values


def recommend(city, monthly_kwh, roof_m2, orientation="south", shading="none", year=2023, weather=None, **overrides):
    a = {**DEFAULTS, **overrides}
    w = weather if weather is not None else load_weather(city, year)

    rel = np.clip(SOLAR_MODEL.predict(_features(w)), 0, None) / REF_OUTPUT
    site = ORIENTATION[orientation] * SHADING[shading]
    gen_per_kw = rel * a["performance_ratio"] * a["calibration"] * site       # kWh per kW installed, per hour

    profile = load_profile()
    daily = monthly_kwh * 12 / 365
    load = daily * profile[w["time"].dt.hour.values]
    annual_load = float(load.sum())

    max_kw = roof_m2 / a["roof_m2_per_kw"]
    sizes = [k for k in CANDIDATES_KW if k <= max_kw]
    if not sizes:
        return {"error": f"Roof too small: only about {max_kw:.1f} kW fits."}

    def simulate(kw, scale=1.0):
        gen = gen_per_kw * kw * scale
        used = np.minimum(gen, load).sum()
        exported = np.maximum(gen - load, 0).sum()
        return gen.sum(), used, exported

    life_factor = sum((1 - a["degradation_pct"]) ** t for t in range(int(a["lifetime_years"])))

    rows = []
    prev_cost, prev_net = 0.0, 0.0
    for kw in sizes:
        gen, used, exported = simulate(kw)
        cost = kw * a["cost_per_kw"]
        maint = cost * a["maintenance_pct"]

        def net(scale):
            _, u, e = simulate(kw, scale)
            return u * a["import_rate"] + e * a["export_rate"] - maint

        net_mid, net_low, net_high = net(1.0), net(1 - REL_ERR), net(1 + REL_ERR)
        d_cost, d_net = cost - prev_cost, net_mid - prev_net
        marginal = d_cost / d_net if d_net > 0 else np.inf
        prev_cost, prev_net = cost, net_mid

        rows.append({
            "size_kw": kw,
            "annual_generation_kwh": gen,
            "self_used_kwh": used,
            "exported_kwh": exported,
            "bill_covered_pct": 100 * used / annual_load,
            "cost_pkr": cost,
            "net_savings_pkr": net_mid,
            "savings_low": net_low,
            "savings_high": net_high,
            "payback_years": cost / net_mid if net_mid > 0 else np.inf,
            "marginal_payback_years": marginal,
            "lifetime_net_pkr": net_mid * life_factor - cost,
        })

    table = pd.DataFrame(rows)

    # Recommendation rule: grow the system while each extra step still pays back
    # within max_marginal_payback years and generation does not exceed 110% of load.
    best_idx = 0
    reason = "Smallest size; larger sizes did not meet the marginal payback limit."
    for i in range(1, len(table)):
        r = table.iloc[i]
        if r["marginal_payback_years"] <= a["max_marginal_payback"] and r["annual_generation_kwh"] <= 1.1 * annual_load:
            best_idx = i
            reason = "Largest size where each extra step still pays back within the set limit."
        else:
            break
    best = table.iloc[best_idx].to_dict()
    best["reason"] = reason

    return {"table": table, "best": best, "annual_load_kwh": annual_load,
            "max_kw_roof": max_kw, "model_relative_error": REL_ERR,
            "assumptions": a, "orientation": orientation, "shading": shading}
