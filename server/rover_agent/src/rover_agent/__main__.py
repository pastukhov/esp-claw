"""Allow running the installed package with python -m rover_agent."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
