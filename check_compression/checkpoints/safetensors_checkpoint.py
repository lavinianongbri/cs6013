from pathlib import Path

from safetensors import safe_open

from tensor_utils import tensor_bytes
from vision import is_vision_weight


def compute_safetensors_bytes(
    checkpoint_path: Path,
) -> int:
    """Calculate safetensors size excluding vision weights."""

    total_bytes = 0
    excluded_bytes = 0
    excluded_count = 0

    with safe_open(
        str(checkpoint_path),
        framework="pt",
        device="cpu",
    ) as checkpoint:

        for key in checkpoint.keys():

            tensor = checkpoint.get_tensor(key)
            size = tensor_bytes(tensor)

            if is_vision_weight(key):
                excluded_bytes += size
                excluded_count += 1
            else:
                total_bytes += size

    if excluded_count:
        print(
            f"Excluded {excluded_count:,} vision tensors "
            f"({excluded_bytes / 2**30:.2f} GiB)."
        )

    return total_bytes


def compute_directory_safetensors_bytes(
    directory: Path,
) -> int:
    """Calculate size of all safetensors shards in a directory."""

    files = sorted(
        directory.rglob("*.safetensors")
    )

    if not files:
        raise FileNotFoundError(
            f"No .safetensors files found in: {directory}"
        )

    return sum(
        compute_safetensors_bytes(path)
        for path in files
    )


def compute_base_safetensors_bytes(
    checkpoint_path: str | Path,
) -> int:
    """
    Calculate base model size from safetensors only.

    Vision weights are excluded.
    """

    checkpoint_path = Path(
        checkpoint_path
    ).expanduser()

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Base checkpoint not found: {checkpoint_path}"
        )

    if checkpoint_path.is_dir():
        return compute_directory_safetensors_bytes(
            checkpoint_path
        )

    if checkpoint_path.suffix.lower() != ".safetensors":
        raise ValueError(
            "Base checkpoint must be a .safetensors file "
            "or a directory containing .safetensors files."
        )

    return compute_safetensors_bytes(
        checkpoint_path
    )