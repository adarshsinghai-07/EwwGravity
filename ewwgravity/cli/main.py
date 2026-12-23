"""Command-line entry point for EWW Gravity."""

import sys

from ewwgravity.core.context import create_app_context
from ewwgravity.interface.app import EWWGravityApp


def main() -> None:
    """Detect active workspace context and launch the EWW Gravity TUI."""
    context = create_app_context()
    app = EWWGravityApp(context=context)
    try:
        app.run()
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as exc:  # noqa: BLE001
        print(f"Error running EWW Gravity: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
