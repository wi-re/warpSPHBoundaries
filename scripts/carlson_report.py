"""Build the elliptic-only view of the standalone evaluation report."""

from special_function_report import RESULTS, main


if __name__ == "__main__":
    main((RESULTS / "carlson" / "isolated",), RESULTS / "carlson" / "elliptic-report.html")
