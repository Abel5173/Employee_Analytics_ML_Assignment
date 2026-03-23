"""
Download the IBM HR Analytics Employee Attrition dataset from Kaggle.

Requires:
  - pip install kaggle
  - One of:
      * ``KAGGLE_API_TOKEN`` (new default on Kaggle: Settings → API → token starting with ``KGAT_``)
      * ``export KAGGLE_USERNAME=...`` and ``export KAGGLE_KEY=...`` (legacy)
      * ``~/.kaggle/kaggle.json`` with ``username`` + ``key`` (legacy download)
      * ``~/.kaggle/access_token`` file containing the token on a single line

Raw data is written to data/raw/employee_data.csv (Kaggle’s CSV is renamed for this project).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

KAGGLE_DATASET = "pavansubhasht/ibm-hr-analytics-attrition-dataset"
SOURCE_CSV_NAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
TARGET_CSV_NAME = "employee_data.csv"


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def download_ibm_hr_dataset(
    *,
    root: Path | None = None,
    force: bool = False,
    quiet: bool = False,
) -> Path:
    """
    Download and unzip the dataset under ``data/raw/``, then rename the CSV to
    ``employee_data.csv``.

    Returns the path to ``employee_data.csv``.

    Raises:
        FileNotFoundError: if Kaggle did not produce the expected CSV.
        RuntimeError: if the ``kaggle`` package is not installed.
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as e:
        raise RuntimeError(
            "Missing the Kaggle client. Install with: pip install kaggle"
        ) from e

    root = root or project_root()
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    dest = raw_dir / TARGET_CSV_NAME
    if dest.exists() and not force:
        if not quiet:
            print(f"Already exists (use --force to re-download): {dest}")
        return dest.resolve()

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(
        KAGGLE_DATASET,
        path=str(raw_dir),
        unzip=True,
        quiet=quiet,
        force=force,
    )

    src = raw_dir / SOURCE_CSV_NAME
    if not src.is_file():
        found = list(raw_dir.glob("*.csv"))
        raise FileNotFoundError(
            f"Expected {src} after Kaggle download. Found CSV files: {found!r}. "
            "Check dataset contents on Kaggle."
        )

    if dest.exists():
        dest.unlink()
    src.replace(dest)
    if not quiet:
        print(f"Dataset ready: {dest}")
    return dest.resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download IBM HR attrition data from Kaggle into data/raw/employee_data.csv"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if employee_data.csv already exists",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Less console output from Kaggle client",
    )
    args = parser.parse_args(argv)

    try:
        download_ibm_hr_dataset(force=args.force, quiet=args.quiet)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        print(
            "\nIf download failed: check KAGGLE_API_TOKEN, ~/.kaggle/access_token, or ~/.kaggle/kaggle.json.",
            file=sys.stderr,
        )
        return 1
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    except (OSError, ValueError) as e:
        # Missing ~/.kaggle/kaggle.json, bad permissions, or invalid token
        print(f"Kaggle authentication or download error: {e}", file=sys.stderr)
        print(
            "Authenticate: export KAGGLE_API_TOKEN='KGAT_...' (same terminal), or put the token in "
            "~/.kaggle/access_token, or use legacy ~/.kaggle/kaggle.json. "
            "See https://www.kaggle.com/settings → API.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
