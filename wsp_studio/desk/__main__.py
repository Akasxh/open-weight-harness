"""Allow python -m wsp_studio.desk in a Open Weight Harness environment."""

from . import main


if __name__ == "__main__":
    raise SystemExit(main())
