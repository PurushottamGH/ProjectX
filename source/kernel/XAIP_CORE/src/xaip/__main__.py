"""Enable ``python -m xaip`` without import-time side effects."""
from xaip.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
