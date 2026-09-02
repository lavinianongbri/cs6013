from pathlib import Path

from config import supported_extensions
from checkpoints.ptz_checkpoint import compute_ptz_bytes
from checkpoints.pytorch_checkpoint import compute_pytorch_bytes
from checkpoints.safetensors_checkpoint import (
    compute_safetensors_bytes,
)


def compute_file_bytes(
    checkpoint_path: Path,
) -> int:
    """Calculate the size of a single checkpoint file."""

    suffix = checkpoint_path.suffix.lower()

    if suffix == ".ptz":
        return compute_ptz_bytes(
            checkpoint_path
        )

    if suffix == ".safetensors":
        return compute_safetensors_bytes(
            checkpoint_path
        )

    if suffix in {".pt", ".pth", ".bin"}:
        return compute_pytorch_bytes(
            checkpoint_path
        )

    raise ValueError(
        f"Unsupported checkpoint format: {checkpoint_path}"
    )


def compute_directory_bytes(
    directory: Path,
) -> int:
    """Calculate the combined size of supported checkpoint files."""

    total_bytes = 0

    for path in directory.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in supported_extensions:
            continue

        total_bytes += compute_file_bytes(
            path
        )

    return total_bytes


def compute_stored_bytes(
    checkpoint_path: str | Path,
) -> int:
    """Calculate checkpoint storage size."""

    checkpoint_path = Path(
        checkpoint_path
    ).expanduser()

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if checkpoint_path.is_dir():
        return compute_directory_bytes(
            checkpoint_path
        )

    return compute_file_bytes(
        checkpoint_path
    )