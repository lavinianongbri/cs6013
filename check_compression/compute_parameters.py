from pathlib import Path

import torch
from safetensors import safe_open

from vision import is_vision_weight


def count_safetensors_parameters(
    checkpoint_path: Path,
) -> int:
    """Count non-vision parameters in a safetensors checkpoint."""

    total_parameters = 0

    with safe_open(
        str(checkpoint_path),
        framework="pt",
        device="cpu",
    ) as checkpoint:

        for key in checkpoint.keys():

            if is_vision_weight(key):
                continue

            tensor = checkpoint.get_tensor(key)
            total_parameters += tensor.numel()

    return total_parameters


def count_pytorch_parameters(
    checkpoint_path: Path,
) -> int:
    """Count non-vision parameters in a PyTorch checkpoint."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get(
            "state_dict",
            checkpoint,
        )
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        return 0

    total_parameters = 0

    for name, tensor in state_dict.items():

        if not isinstance(tensor, torch.Tensor):
            continue

        if is_vision_weight(str(name)):
            continue

        total_parameters += tensor.numel()

    return total_parameters


def compute_parameter_count(
    checkpoint_path: str | Path,
) -> int | None:
    """
    Calculate the number of non-vision parameters.

    Returns None for .ptz because its archive contents
    are not inspected.
    """

    checkpoint_path = Path(
        checkpoint_path
    ).expanduser()

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if checkpoint_path.is_dir():

        files = sorted(
            checkpoint_path.rglob("*.safetensors")
        )

        if not files:
            raise FileNotFoundError(
                f"No .safetensors files found in: "
                f"{checkpoint_path}"
            )

        return sum(
            count_safetensors_parameters(path)
            for path in files
        )

    suffix = checkpoint_path.suffix.lower()

    if suffix == ".safetensors":
        return count_safetensors_parameters(
            checkpoint_path
        )

    if suffix in {".pt", ".pth", ".bin"}:
        return count_pytorch_parameters(
            checkpoint_path
        )

    if suffix == ".ptz":
        print(
            "Parameter count: not calculated for .ptz "
            "(archive contents are not inspected)."
        )
        return None

    raise ValueError(
        f"Unsupported checkpoint format: {checkpoint_path}"
    )