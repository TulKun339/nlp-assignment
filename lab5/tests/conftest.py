"""让 `pytest tests` 能直接 import 项目根目录下的 nmt 包（不必写成 python -m pytest）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
