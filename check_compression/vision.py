from config import vision_prefixes


def is_vision_weight(name: str) -> bool:
    """Return whether a parameter belongs to the vision encoder."""

    return name.lower().startswith(vision_prefixes)