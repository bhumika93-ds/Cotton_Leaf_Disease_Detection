"""
Cotton Leaf Disease Detection System - Root Application Entry Point.
Allows running the Flask server directly from the workspace root directory:
    python app.py
or via the virtual environment:
    .\.venv\Scripts\python.exe app.py
"""

import os
import sys
import tempfile

# Set KERAS_HOME in system temporary directory to avoid Windows access denied permissions on ~/.keras
if 'KERAS_HOME' not in os.environ:
    os.environ['KERAS_HOME'] = os.path.join(tempfile.gettempdir(), 'keras')

# Ensure backend package directory is on Python search path
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
BACKEND_DIR = os.path.join(ROOT_DIR, 'backend')

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# Change working directory to backend so relative paths in submodules resolve
os.chdir(BACKEND_DIR)

from config import Config
# pyrefly: ignore[missing-module-attribute]
from app import run_server

if __name__ == '__main__':
    print("=" * 65)
    print("  COTTON LEAF DISEASE DETECTION - FLASK SERVER (ROOT ENTRYPOINT)")
    print(f"  Running on: http://localhost:{Config.PORT} (and http://127.0.0.1:{Config.PORT})")
    print(f"  Database:   {Config.DATABASE_PATH}")
    print(f"  Model File: {Config.MODEL_PATH}")
    print("=" * 65)
    # CNN model loads lazily on first prediction so port 5000 binds immediately
    run_server(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
