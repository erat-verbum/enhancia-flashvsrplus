"""``python -m enhancia_flashvsrplus`` entry point."""
from .cli import main, maybe_reexec

if __name__ == "__main__":
    maybe_reexec()
    raise SystemExit(main())
