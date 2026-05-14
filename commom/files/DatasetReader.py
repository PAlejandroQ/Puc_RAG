from pathlib import Path
import json
import logging
import re
from typing import Dict, Any, Union

logger = logging.getLogger(__name__)


class DatasetReader:

    @classmethod
    def from_folder(cls, path: Union[Path, str]) -> Dict[str, Any]:

        if path is None:
            raise ValueError("Invalid path: None")

        path = Path(path)
        if not path.exists() or not path.is_dir():
            raise ValueError(f"Invalid directory: {path}")

        data = {}
        for file_path in sorted(path.glob("*.json")):

            match = re.match(r"q(\d+)$", file_path.stem)
            if not match:
                logger.warning(f"Invalid filename format: {file_path.name}")
                continue
            key = match.group(1)

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = json.load(f)
                    data[key] = content

            except Exception as e:
                logger.warning(f"Error reading {file_path}: {e}")

        if not data:
            logger.warning("No JSON files loaded from directory")

        return data