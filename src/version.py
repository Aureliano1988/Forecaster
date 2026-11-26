"""Application release version (independent of the project file format)."""

import json
import sys
from pathlib import Path

RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
APP_VERSION = json.loads((RESOURCE_ROOT / "app_version.json").read_text("utf-8"))["version"]
