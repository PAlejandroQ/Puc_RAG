from pathlib import Path
import yaml


def load_yaml_config(config_path: str | Path) -> dict:
    """
    Load a YAML configuration file safely.

    Example:
        config = load_yaml_config("cluster.yaml")
    """

    config_path = Path(config_path).expanduser().resolve()

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        return {}

    return config