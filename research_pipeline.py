"""
research_pipeline.py
=====================
Legacy entry point — delegates to the `researcher` package (see researcher/
for the full implementation: packaging, external config, provider
abstraction, tests).

Usage (unchanged):
    python research_pipeline.py "the impact of language models on human learning"
    python research_pipeline.py --reflect "some topic"
    python research_pipeline.py --list

Preferred, after `pip install -e .`:
    researcher run "the impact of language models on human learning"
    researcher list
"""
import sys

from researcher.cli import main


def _translate_argv(argv: list[str]) -> list[str]:
    if "--list" in argv:
        return ["list"]
    return ["run", *argv]


if __name__ == "__main__":
    sys.exit(main(_translate_argv(sys.argv[1:])))
