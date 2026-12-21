"""Windows 工作排程器每日自動執行入口（靜默背景執行，記錄日誌於 data/auto_runner.log）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar_3a.auto_runner import run_daily_automation


def main() -> None:
    res = run_daily_automation(auto_init_if_missing=True)
    if not res.get("ok", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
