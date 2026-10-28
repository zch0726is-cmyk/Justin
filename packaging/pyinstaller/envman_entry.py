"""PyInstaller entry point for the standalone envman binary."""
import sys

from envman.cli import main

if __name__ == "__main__":
    sys.exit(main())
