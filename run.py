"""
run.py
One-command startup script.
  • Creates required directories
  • Downloads / generates the dataset
  • Starts the Flask development server

Usage:
    python run.py
    python run.py --port 8080
    python run.py --eval          # run evaluation first, then start server
"""

import os
import sys
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def ensure_dirs():
    for d in ["data", "models", "static/css", "static/js", "static/images"]:
        os.makedirs(os.path.join(BASE_DIR, d), exist_ok=True)

def main():
    parser = argparse.ArgumentParser(description="Fuzzy Sentiment Analysis Server")
    parser.add_argument("--port",  type=int, default=5000,  help="Port (default 5000)")
    parser.add_argument("--host",  type=str, default="0.0.0.0", help="Host")
    parser.add_argument("--eval",  action="store_true",
                        help="Run model evaluation before starting server")
    parser.add_argument("--debug", action="store_true", default=True,
                        help="Enable Flask debug mode (default: on)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Fuzzy Logic-Based Sentiment Analysis System")
    print("  Samuel Emeka Ogbonna | FUNAAB Computer Science")
    print("=" * 60)

    # 1. Ensure directory structure
    ensure_dirs()
    print("[1/3] Directory structure: OK")

    # 2. Ensure dataset exists
    sys.path.insert(0, BASE_DIR)
    from download_dataset import ensure_dataset
    csv_path = ensure_dataset()
    print(f"[2/3] Dataset: {csv_path}")

    # 3. Optionally run evaluation
    if args.eval:
        print("[3/3] Running model evaluation …")
        from evaluate_model import run_evaluation
        run_evaluation(sample_size=500)
    else:
        print("[3/3] Skipping evaluation (run with --eval to evaluate)")

    # 4. Start Flask
    print(f"\n  Server starting at http://{args.host}:{args.port}")
    print("  Press Ctrl+C to stop\n")

    from app import app
    app.run(host=args.host, port=args.port, debug=args.debug)

if __name__ == "__main__":
    main()
