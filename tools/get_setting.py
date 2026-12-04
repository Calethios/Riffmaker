"""Prints one Riffmaker setting (used by .bat files):  python get_setting.py forge_dir"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from riffmaker import settings  # noqa: E402

print(settings.get(sys.argv[1]))
