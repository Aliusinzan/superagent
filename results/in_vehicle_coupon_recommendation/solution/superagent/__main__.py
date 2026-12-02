"""`python -m superagent ...` (used by the watchdog to re-issue a run)."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
