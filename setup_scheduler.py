"""
管理 Windows 工作排程器（Task Scheduler）每日自動模擬交易排程：
- 任務名稱：3A_PaperTrader_Daily
- 排程時間：每週一至週五 15:30（台股收盤後 + Yahoo 日線結算完畢）
- 補跑機制：StartWhenAvailable=True（若 15:30 電腦關機，下次開機自動補跑，並自動補齊所有遺漏交易日淨值！）
- 靜默執行：使用 pythonw.exe，完全在背景執行不跳出擾人黑視窗；所有紀錄寫入 data/auto_runner.log 並顯示於網頁儀表板。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TASK_NAME = "3A_PaperTrader_Daily"
CODE2_ROOT = Path(__file__).resolve().parent


def _find_pythonw() -> Path:
    candidates = [
        CODE2_ROOT / ".venv" / "Scripts" / "pythonw.exe",
        Path(sys.executable).with_name("pythonw.exe"),
        Path(sys.executable),
    ]
    for p in candidates:
        if p.exists():
            return p
    return Path(sys.executable)


def install_task(run_time: str = "15:30") -> None:
    pyw = _find_pythonw()
    script = CODE2_ROOT / "auto_daily_runner.py"
    if not script.exists():
        raise FileNotFoundError(f"找不到 {script}")

    ps_script = f"""
$ErrorActionPreference = 'Stop'
$taskName = '{TASK_NAME}'
$action = New-ScheduledTaskAction -Execute '{str(pyw)}' -Argument '"{str(script)}"' -WorkingDirectory '{str(CODE2_ROOT)}'
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At '{run_time}'
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 10) `
    -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings `
    -Description '路線 3A (50% 0050 + 50% F2c 月營收創高動能) 每日收盤自動盯市、自動除息與每月 15 日隔日開盤自動模擬換股' -Force | Out-Null
$info = Get-ScheduledTaskInfo -TaskName $taskName
Write-Output ("INSTALLED|" + $info.NextRunTime.ToString("yyyy-MM-dd HH:mm"))
"""
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        print("❌ 建立 Windows 自動排程失敗：")
        print(proc.stderr.strip() or proc.stdout.strip())
        sys.exit(1)

    next_run = ""
    for line in proc.stdout.splitlines():
        if line.startswith("INSTALLED|"):
            next_run = line.split("|", 1)[1]
    print("=" * 72)
    print(f"  ✅ Windows 每日自動模擬交易排程已成功啟用！")
    print(f"  任務名稱   ：{TASK_NAME}")
    print(f"  執行頻率   ：每週一～週五 {run_time}（若電腦關機，開機自動補跑）")
    print(f"  下次執行   ：{next_run}")
    print(f"  背景執行檔 ：{pyw}")
    print(f"  自動內容   ：每日收盤更新淨值與除息｜每月 15 日後自動隔日開盤換股｜每年 1 月 50/50 再平衡")
    print("=" * 72)


def uninstall_task() -> None:
    ps = f"Unregister-ScheduledTask -TaskName '{TASK_NAME}' -Confirm:$false -ErrorAction SilentlyContinue"
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)
    print(f"✅ 已停用並移除 Windows 自動排程：{TASK_NAME}（不會刪除模擬盤帳本資料）。")


def status_task() -> None:
    ps = (
        f"$t = Get-ScheduledTask -TaskName '{TASK_NAME}' -ErrorAction SilentlyContinue; "
        f"if (-not $t) {{ Write-Output '未安裝' }} else {{ "
        f"$i = Get-ScheduledTaskInfo -TaskName '{TASK_NAME}'; "
        f"Write-Output ('狀態=' + $t.State + ' | 下次執行=' + $i.NextRunTime.ToString('yyyy-MM-dd HH:mm')) }}"
    )
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, encoding="utf-8")
    print(f"[{TASK_NAME}] {proc.stdout.strip()}")


def main() -> None:
    p = argparse.ArgumentParser(description="管理 3A 每日自動模擬交易 Windows 排程")
    p.add_argument("action", choices=["install", "uninstall", "status"])
    p.add_argument("--time", default="15:30", help="每日觸發時間（HH:MM，預設 15:30）")
    args = p.parse_args()
    if args.action == "install":
        install_task(args.time)
    elif args.action == "uninstall":
        uninstall_task()
    else:
        status_task()


if __name__ == "__main__":
    main()
