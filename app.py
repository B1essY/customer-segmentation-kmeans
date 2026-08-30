"""
Interactive Local Web Server for Customer Segmentation
Provides a web-based dashboard and real-time prediction interface.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import json
import mimetypes
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
import pandas as pd
import numpy as np
import joblib

# Import predictor logic
sys.path.insert(0, os.path.dirname(__file__))
from src.predict import CustomerSegmentationPredictor

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")
DATA_PATH = os.path.join(BASE_DIR, "output", "clustered_customers.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

predictor = None
try:
    predictor = CustomerSegmentationPredictor(models_dir=os.path.join(BASE_DIR, "models"))
except Exception as e:
    print(f"Warning loading predictor: {e}")

# Load clustered dataset if present
clustered_df = None
if os.path.exists(DATA_PATH):
    clustered_df = pd.read_csv(DATA_PATH)


class SegmentationRequestHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler for serving web assets and ML APIs."""

    def _set_headers(self, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(200)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            file_path = os.path.join(WEB_DIR, "index.html")
            if os.path.exists(file_path):
                with open(file_path, "rb") as f:
                    content = f.read()
                self._set_headers(200, "text/html; charset=utf-8")
                self.wfile.write(content)
            else:
                self._set_headers(404, "text/plain")
                self.wfile.write(b"Frontend not found")

        elif path.startswith("/output/"):
            img_name = os.path.basename(path)
            img_path = os.path.join(OUTPUT_DIR, img_name)
            if os.path.exists(img_path) and img_name.endswith(".png"):
                with open(img_path, "rb") as f:
                    content = f.read()
                self._set_headers(200, "image/png")
                self.wfile.write(content)
            else:
                self._set_headers(404, "text/plain")
                self.wfile.write(b"Image not found")

        elif path == "/api/data":
            if clustered_df is not None:
                records = clustered_df.to_dict(orient="records")
                meta = predictor.metadata if predictor else {}
                centroids = []
                if predictor and hasattr(predictor, 'kmeans') and hasattr(predictor, 'scaler'):
                    c_scaled = predictor.kmeans.cluster_centers_
                    c_orig = predictor.scaler.inverse_transform(c_scaled)
                    for idx, c in enumerate(c_orig):
                        centroids.append({
                            "cluster_id": idx,
                            "income": round(float(c[0]), 2),
                            "spending": round(float(c[1]), 2),
                            "persona": predictor.persona_mapping.get(idx, f"Cluster {idx}")
                        })
                payload = {
                    "records": records,
                    "centroids": centroids,
                    "metadata": meta
                }
                self._set_headers(200, "application/json")
                self.wfile.write(json.dumps(payload).encode("utf-8"))
            else:
                self._set_headers(404, "application/json")
                self.wfile.write(json.dumps({"error": "Dataset not found"}).encode("utf-8"))

        else:
            self._set_headers(404, "text/plain")
            self.wfile.write(b"Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                data = json.loads(body)
                income = float(data.get("income", 50))
                spending = float(data.get("spending", 50))
                
                result = predictor.predict(income, spending)
                self._set_headers(200, "application/json")
                self.wfile.write(json.dumps(result).encode("utf-8"))
            except Exception as e:
                self._set_headers(400, "application/json")
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self._set_headers(404, "text/plain")
            self.wfile.write(b"Not Found")


def run_server(port=5000):
    os.makedirs(WEB_DIR, exist_ok=True)
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, SegmentationRequestHandler)
    print("\n=======================================================", flush=True)
    print(f"Customer Segmentation Web App running at:", flush=True)
    print(f"http://127.0.0.1:{port}", flush=True)
    print("=======================================================\n", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...", flush=True)
        httpd.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    run_server(port)
