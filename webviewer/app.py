from __future__ import annotations
"""
webviewer/app.py — Flask web app for A/B comparison of dehazing results.

Serves a browser-based slider that lets you drag to compare the original
foggy frame against the ClearSight-processed output, side-by-side or with
an overlay wipe.

Run:
    python webviewer/app.py
    open http://localhost:5000
"""

import os
import sys
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from flask import Flask, render_template, send_from_directory, jsonify, request

app = Flask(__name__)

BASE_DIR    = os.path.dirname(os.path.dirname(__file__))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUTS_DIR, filename)


@app.route("/api/files")
def list_files():
    pairs = []
    with_files    = glob.glob(os.path.join(OUTPUTS_DIR, "with_clearsight*.mp4"))
    without_files = glob.glob(os.path.join(OUTPUTS_DIR, "without_clearsight*.mp4"))
    if with_files and without_files:
        pairs.append({
            "label":   "ClearSight Demo",
            "with":    os.path.basename(with_files[0]),
            "without": os.path.basename(without_files[0]),
        })
    return jsonify(pairs)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
