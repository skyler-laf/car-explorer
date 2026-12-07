"""Build step for deployment: fetch the five ModelNet40 car meshes and the Kaggle CSV,
then write the same data/ files the Colab notebook produces."""
import datetime
import hashlib
import json
from pathlib import Path

import gdown
import numpy as np
import pandas as pd
import trimesh

BASE = Path(__file__).resolve().parent
RAW, DATA = BASE / "raw_meshes", BASE / "data"
RAW.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

MESHES = {
    "car_0156": "1KrC7K1-C9NNpyLAY1dFd1WJNjwy9gq9n",
    "car_0164": "1Q_DXnDRyWwYLS-xwRGLEqDrFVuCBREuy",
    "car_0168": "1uHfR4APR4MQyUsypBVrck_7AZcMXlvGm",
    "car_0175": "1jVB_i9IPyK3t52qjyQuF3MPKkkH6lNzn",
    "car_0193": "1G3uHexsfMZ5LaWUFuNJk_syhQzX8EMei",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


manifest = []
for model_id, drive_id in MESHES.items():
    path = RAW / f"{model_id}.off"
    if not path.exists():
        gdown.download(id=drive_id, output=str(path), quiet=True)
    if not path.is_file() or not path.read_bytes()[:3].upper() == b"OFF":
        raise SystemExit(f"Download failed for {model_id}")
    m = trimesh.load_mesh(path, file_type="off", process=False)
    ext = m.extents
    (DATA / f"mesh_{model_id}.json").write_text(json.dumps({
        "model_id": model_id,
        "vertices": np.round(m.vertices, 6).tolist(),
        "triangles": m.faces.tolist(),
    }))
    manifest.append({
        "model_id": model_id, "filename": path.name, "category": "car",
        "source_url": f"https://drive.google.com/file/d/{drive_id}/view",
        "sha256": sha256(path), "bytes": path.stat().st_size,
        "vertices": len(m.vertices), "triangles": len(m.faces),
        "extents": [round(float(e), 6) for e in ext],
        "bounds_min": np.round(m.bounds[0], 4).tolist(), "bounds_max": np.round(m.bounds[1], 4).tolist(),
        "surface_area": round(float(m.area), 6), "watertight": bool(m.is_watertight),
        "length_to_height": round(float(max(ext[0], ext[1]) / ext[2]), 4) if ext[2] > 0 else None,
        "units": "unspecified model units (physical scale not established)",
    })
    print(model_id, len(m.vertices), "vertices", len(m.faces), "triangles")
(DATA / "meshes.json").write_text(json.dumps(manifest, indent=2))

import kagglehub  # noqa: E402

csv_path = next(Path(kagglehub.dataset_download("hellbuoy/car-price-prediction")).rglob("CarPrice_Assignment.csv"))
raw = pd.read_csv(csv_path)
df = raw[["car_ID", "CarName", "carbody", "fueltype", "horsepower", "price"]].copy()
for col in ["CarName", "carbody", "fueltype"]:
    df[col] = df[col].astype(str).str.strip()
for col in ["horsepower", "price"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna()
df = df[(df.CarName != "") & (df.horsepower > 0) & (df.price > 0)].copy()
fixes = {"maxda": "mazda", "porcshce": "porsche", "toyouta": "toyota", "vokswagen": "volkswagen",
         "vw": "volkswagen", "alfa-romero": "alfa-romeo"}
df["brand"] = df.CarName.str.lower().str.split().str[0].replace(fixes)
df.to_csv(DATA / "cars_clean.csv", index=False)
(DATA / "cars.json").write_text(df.to_json(orient="records"))
(DATA / "metadata.json").write_text(json.dumps({
    "dataset": "Car Price Prediction Multiple Linear Regression",
    "url": "https://www.kaggle.com/datasets/hellbuoy/car-price-prediction",
    "author": "Manish Kumar (hellbuoy)",
    "license": "Unknown (as listed on Kaggle)",
    "version_note": "Kaggle page shows 'Updated 7 years ago'",
    "download_date": str(datetime.date.today()),
    "file": csv_path.name, "sha256": sha256(csv_path),
    "raw_rows": int(len(raw)), "raw_columns": list(raw.columns),
    "clean_rows": int(len(df)), "clean_columns": list(df.columns),
    "units": {"price": "USD (historical US market)", "horsepower": "hp", "CarName": "text",
              "carbody": "category", "fueltype": "category", "brand": "category"},
    "cleaning": "Kept needed columns; trimmed text; coerced numbers; dropped missing/non-positive "
                "horsepower or price; derived brand and corrected known misspellings; kept repeated records.",
    "matching": "No record-level matching to meshes (no shared identifier).",
}, indent=2))
print("cars:", len(df), "rows | data files:", sorted(p.name for p in DATA.iterdir()))
