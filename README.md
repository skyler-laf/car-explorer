# 3D Car Explorer (CPS 5745)

Flask app showing five ModelNet40 car meshes in a Three.js viewer beside two interactive D3 charts of a Kaggle car price dataset.

## Data sources
- Meshes: instructor ModelNet40 folder https://drive.google.com/drive/folders/1i8I1LW76CKk8ZkmxFJRdoC1e-qOMSxCi (`ModelNet40/car/train`: car_0156, car_0164, car_0168, car_0175, car_0193). Princeton ModelNet: https://modelnet.cs.princeton.edu/
- Car prices: https://www.kaggle.com/datasets/hellbuoy/car-price-prediction (license listed as Unknown). Columns used: CarName, carbody, fueltype, horsepower (hp), price (USD).
- Mesh coordinates are unitless model units. Meshes are not matched to individual price records.

## How it works
`build_data.py` downloads the five public mesh files and the Kaggle CSV, cleans the data and writes `data/` (mesh geometry JSON, measurements, cleaned records, provenance metadata). `app.py` serves the page and these JSON routes:
`/`, `/api/meshes`, `/api/mesh/<model_id>`, `/api/cars`, `/api/metadata`.

## Run locally
    pip install -r requirements.txt
    python build_data.py
    python app.py          # http://127.0.0.1:5000

## Deploy (Render, free CPU web service)
Build command: `pip install -r requirements.txt && python build_data.py`
Start command: `gunicorn app:app --bind 0.0.0.0:$PORT`
(also defined in `render.yaml`). No credentials are needed or stored.
