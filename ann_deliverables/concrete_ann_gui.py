#!/usr/bin/env python3
"""Launch the browser-based concrete ANN form."""

import argparse
from pathlib import Path

from concrete_ann_web import start_web_gui


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Open the browser-based concrete ANN input and prediction window."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "ann_results_gui",
        help="Directory for model, metrics, and prediction outputs",
    )
    args = parser.parse_args()
    start_web_gui(args.output, args.host, args.port)


if __name__ == "__main__":
    main()
