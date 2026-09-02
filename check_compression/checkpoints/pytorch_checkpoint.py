from pathlib import Path

import torch

from tensor_utils import state_dict_bytes


def load_state_dict(
    checkpoint_path: Path,
) -> dict:
    """Load a PyTorch checkpoint and extract its state dict."""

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
        return {}

    return state_dict


def compute_pytorch_bytes(
    checkpoint_path: Path,
) -> int:
    """Calculate tensor storage size for a PyTorch checkpoint."""

    state_dict = load_state_dict(
        checkpoint_path
    )

    return state_dict_bytes(
        state_dict
    )