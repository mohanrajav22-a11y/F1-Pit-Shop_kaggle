import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

model = CatBoostClassifier()
model.load_model("models/catboost_submission_01.cbm")

CAT_COLS = ["Driver", "Compound", "Race"]
FEATURE_COLS = model.feature_names_

def predict_lap(lap_dict: dict) -> float:
    df = pd.DataFrame([lap_dict])[FEATURE_COLS]
    for c in CAT_COLS:
        df[c] = df[c].astype("string").fillna("Missing").astype(str)
    for c in FEATURE_COLS:
        if c not in CAT_COLS:
            df[c] = pd.to_numeric(df[c]).replace([np.inf, -np.inf], np.nan)
    return float(model.predict_proba(df)[0, 1])

# Example interactive loop
while True:
    driver = input("\nDriver (or 'q' to quit, e.g. VER): ").strip()
    if driver.lower() == "q":
        break
    lap = {
        "Driver": driver,
        "Compound": input("Compound (SOFT/MEDIUM/HARD): ").strip().upper(),
        "Race": input("Race (e.g. British Grand Prix): ").strip(),
        "Year": int(input("Year (e.g. 2024): ")),
        "PitStop": int(input("PitStop so far (0/1/2...): ")),
        "LapNumber": int(input("LapNumber: ")),
        "Stint": int(input("Stint (1/2/3...): ")),
        "TyreLife": float(input("TyreLife (laps on tyre): ")),
        "Position": int(input("Position: ")),
        "LapTime (s)": float(input("LapTime (s): ")),
        "LapTime_Delta": float(input("LapTime_Delta (s): ")),
        "Cumulative_Degradation": float(input("Cumulative_Degradation: ")),
        "RaceProgress": float(input("RaceProgress (0.0 to 1.0): ")),
        "Position_Change": float(input("Position_Change: ")),
    }
    t0 = time.perf_counter()
    prob = predict_lap(lap)
    ms = (time.perf_counter() - t0) * 1000
    decision = "PIT NEXT LAP" if prob >= 0.5 else "STAY OUT"
    print(f"-> {decision} | Pit probability: {prob:.2%} | Latency: {ms:.1f} ms")
    