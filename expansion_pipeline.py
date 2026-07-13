"""
expansion_pipeline.py
======================
Legacy entry point — delegates to the `researcher` package.

Usage (unchanged):
    python expansion_pipeline.py runs/20260503_191211/synthesis.md
    python expansion_pipeline.py runs/20260503_191211/synthesis.md --top-k 5

Preferred, after `pip install -e .`:
    researcher expand runs/20260503_191211/synthesis.md
"""
import sys

from researcher.cli import main

if __name__ == "__main__":
    sys.exit(main(["expand", *sys.argv[1:]]))
