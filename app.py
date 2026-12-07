"""3D Car Explorer: Flask app serving ModelNet40 car geometry and cleaned Kaggle car-price data."""
import json
from pathlib import Path

from flask import Flask, abort, jsonify, render_template

app = Flask(__name__, template_folder=".")  # index.html sits next to app.py
DATA = Path(__file__).resolve().parent / "data"


def read_json(name):
    path = DATA / name
    if not path.is_file():
        abort(404)
    return json.loads(path.read_text())


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/meshes")
def mesh_list():
    """Measurements and source links for every exported mesh."""
    return jsonify(read_json("meshes.json"))


@app.get("/api/mesh/<model_id>")
def mesh_geometry(model_id):
    """Real vertices and triangles for one mesh."""
    known = {m["model_id"] for m in read_json("meshes.json")}
    if model_id not in known:
        abort(404)
    return jsonify(read_json(f"mesh_{model_id}.json"))


@app.get("/api/cars")
def cars():
    """Cleaned Kaggle car records."""
    return jsonify(read_json("cars.json"))


@app.get("/api/metadata")
def metadata():
    """Dataset provenance: URL, license, download date, columns, units, cleaning."""
    return jsonify(read_json("metadata.json"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
