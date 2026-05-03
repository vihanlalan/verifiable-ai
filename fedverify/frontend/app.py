"""fedverify/frontend/app.py

Minimal Flask dashboard for the FedVerify prototype.

Provides endpoints to view BMLP lineage and trigger the traceability audit.
This is a lightweight scaffold intended for local testing and demonstration.
"""

from flask import Flask, render_template, jsonify, request, redirect, url_for
import os
import json
import subprocess
import threading

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CHECKPOINT_DIR = os.path.join(ROOT, 'checkpoints', 'full_pipeline')

app = Flask(__name__, template_folder='templates', static_folder='static')


def _load_json_if_exists(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception:
        return None


@app.route('/')
def index():
    lineage_path = os.path.join(CHECKPOINT_DIR, 'lineage.json')
    audit_path = os.path.join(CHECKPOINT_DIR, 'traceability_audit.json')
    lineage = _load_json_if_exists(lineage_path)
    audit = _load_json_if_exists(audit_path)
    return render_template('index.html', lineage=lineage, audit=audit)


@app.route('/lineage')
def lineage():
    path = os.path.join(CHECKPOINT_DIR, 'lineage.json')
    data = _load_json_if_exists(path) or {"error": "No lineage file found"}
    return jsonify(data)


@app.route('/audit')
def audit():
    path = os.path.join(CHECKPOINT_DIR, 'traceability_audit.json')
    data = _load_json_if_exists(path) or {"error": "No audit file found"}
    return jsonify(data)


def _run_traceability_background():
    # Run the traceability audit using the experiments helper in-process
    # (avoids subprocess environment issues and writes JSON to checkpoints)
    try:
        from fedverify.experiments.run_full_pipeline import run_traceability_audit
        run_traceability_audit()
    except Exception as e:
        # If the audit fails, write a small error file so the frontend can show feedback
        error_path = os.path.join(CHECKPOINT_DIR, 'traceability_error.txt')
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        with open(error_path, 'w') as f:
            f.write(str(e))


@app.route('/run_traceability', methods=['POST'])
def run_traceability():
    # Start the audit in a background thread/process and return immediately
    thread = threading.Thread(target=_run_traceability_background, daemon=True)
    thread.start()
    return redirect(url_for('index'))


if __name__ == '__main__':
    # When run as a module: python -m fedverify.frontend.app
    app.run(host='127.0.0.1', port=5000, debug=True)
