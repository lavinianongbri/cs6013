import torch

from vision import is_vision_weight


def tensor_bytes(tensor: torch.Tensor) -> int:
    """Return the storage size of a tensor in bytes."""

    return tensor.numel() * tensor.element_size()


def state_dict_bytes(state_dict: dict) -> int:
    """Calculate tensor storage size excluding vision weights."""

    total_bytes = 0
    excluded_bytes = 0
    excluded_count = 0

    for name, tensor in state_dict.items():

        if not isinstance(tensor, torch.Tensor):
            continue

        size = tensor_bytes(tensor)

        if is_vision_weight(str(name)):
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