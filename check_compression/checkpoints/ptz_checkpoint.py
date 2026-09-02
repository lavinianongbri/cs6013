from pathlib import Path
import zipfile


def is_valid_ptz(
    checkpoint_path: Path,
) -> bool:
    """Return whether a PTZ file is a valid ZIP archive."""

    return zipfile.is_zipfile(
        checkpoint_path
    )


def compute_ptz_bytes(
    checkpoint_path: Path,
) -> int:
    """
    Return the on-disk PTZ size.

    Print a warning if the PTZ is not a valid ZIP archive,
    but continue processing.
    """

    if not is_valid_ptz(checkpoint_path):
        print(
            f"WARNING: {checkpoint_path} is not a valid ZIP archive. "
            f"Continuing with its on-disk file size."
        )

    return checkpoint_path.stat().st_size