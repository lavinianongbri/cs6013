from pathlib import Path

import yaml


config_file = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    """Load configuration from YAML."""

    if not config_file.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_file}"
        )

    with config_file.open("r") as file:
        return yaml.safe_load(file)


config = load_config()


base_size_file = Path(
    config["base"]["size_file"]
)

supported_extensions = set(
    config["checkpoint"]["supported_extensions"]
)

vision_prefixes = tuple(
    config["vision"]["prefixes"]
)