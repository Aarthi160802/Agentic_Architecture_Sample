"""
run_query.py — Convenience CLI runner for the four target queries.

Usage:
    uv run python run_query.py A           # run Query A
    uv run python run_query.py B           # run Query B
    uv run python run_query.py C1          # run Query C Run 1 (memory write)
    uv run python run_query.py C2          # run Query C Run 2 (memory read)
    uv run python run_query.py D           # run Query D
    uv run python run_query.py --list      # list all queries
    uv run python run_query.py --clear A   # clear memory then run A

This module is a thin wrapper around agent6.main() that ensures
logging is initialised before the query runs.
"""

import asyncio
import sys

from agent6 import main

if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
