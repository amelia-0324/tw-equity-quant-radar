# Taiwan Equity 3A Quant Radar & Paper Trading System

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Data](https://img.shields.io/badge/Data-TWSE%20%7C%20TPEx%20%7C%20MOPS%20%7C%20Yahoo-blue)

一套 **零付費 API、嚴格防前視偏差（Look-ahead Bias）、具互動式網頁儀表板與無人值守自動排程** 的台股全市場量化選股與即時模擬盤（Forward Paper Trading）系統。

採用 **路線 3A（核心衛星零槓桿雙引擎）** 架構：**50% 持有台灣大型權值指數（`0050.TW`）＋ 50% 執行全市場月營收創高與動能波段策略（`F2c`）**，每年 1 月執行一次 50/50 再平衡，並於同日、同本金平行維護一組「100% 死抱含息 0050」虛擬對照組，用於長期追蹤真實未知未來行情之超額報酬（Alpha）。

> **⚠️ 免責聲明（Disclaimer）**
> 本專案僅供量化投資研究、統計驗證方法論與全端軟體工程實作展示，**不構成任何形式之證券投資建議、邀約或獲利保證**。所有歷史回測結果皆不代表未來績效；使用者應自行承擔任何決策與交易風險。

---

## 一、系統架構與資料流（Architecture）

```mermaid
flowchart LR
    subgraph Sources["公開免費資料源 (Zero Paid API)"]
        A1["TWSE / TPEx OpenAPI<br/>全市場上市櫃清單 (~2,000 檔)"]
        A2["MOPS 公開資訊觀測站<br/>每月營收彙總表 (單月永久快取)"]
        A3["Yahoo Finance<br/>還原日線 OHLCV 與除息紀錄"]
    end

    subgraph Engine["量化核心引擎 (radar_3a/)"]
        B1["data_fetcher.py<br/>營收前置過濾 + 批次日線抓取"]
        B2["strategy_3a.py<br/>F2c 6 條鎖定規則 + 異常跳空防堵"]
        B3["paper_ledger.py<br/>零股帳本 + 費稅滑價 + 除息入帳"]
        B4["auto_runner.py<br/>T日掛單 → T+1真實開盤價成交"]
    end

    subgraph UI["互動介面與自動化"]
        C1["FastAPI + 純 SVG 互動儀表板<br/>(dashboard_server.py)"]
        C2["CLI 命令列工具 (cli.py)"]
        C3["Windows 排程器 (15:30 靜默執行)"]
    end

    A1 & A2 --> B1
    A3 --> B1
    B1 --> B2 --> B3
    B2 & B3 --> B4
    B3 & B4 --> C1 & C2
    C3 --> B4
```

### 核心工程亮點
- **兩階段極速漏斗掃描**：先以 MOPS 全市場月營收（15 個月增量快取，第二次起僅需 2 秒）預篩出約 250～350 檔營收達標股，再針對該子集抓取 Yahoo Finance 日線——與全掃 2,000 檔在數學上 **100% 等價**，同時將執行時間從 5 分鐘壓縮至 **~15 秒**並避免 API 限流。
- **杜絕同日收盤偷看（`T` → `T+1` 真實開盤執行）**：自動排程於每月 15 日後收盤產生預約單（`pending_orders.json`），嚴格等到 **下一個真實交易日 (`T+1`)** 才以該日 **真實開盤價** 模擬成交；開盤漲停鎖死（`≥ +9.5%`）自動跳過並以備補名單 `#11～#15` 遞補，一字跌停鎖死（`≤ -9.5%` 且 `H == L`）自動順延至開鎖日。
- **零外部前端依賴**：互動式深色金融儀表板（`static/index.html`）以原生 HTML5 + 高解析度互動 SVG 繪製走勢曲線、環形配置圖與 8 年對照柱狀圖，無須 Node.js / npm 建置步驟。
- **斷點補算機制**：若本機多日未開機，下次啟動排程時會自動補齊期間每一個遺漏交易日的逐日盯市（Mark-to-Market）淨值與除息現金流。

---

## 二、路線 3A 策略規格（鎖定版 `v1.0`）

策略規則於上線模擬盤起鎖定，避免即時過擬合（Live Overfitting）：

| 模組 | 權重 | 規則細節 |
| :--- | :---: | :--- |
| **核心引擎** | `50%` | 長期持有 **`0050.TW`**（元大台灣 50），享受大型權值股護城河並鎖定下檔底氣。 |
| **衛星引擎 (`F2c`)** | `50%` | 全上市櫃普通股依以下 6 條鎖定條件篩選，**每月 15 日盤後** 換股一次（續留股不動以省 0.3% 證交稅）：<br>1. **流動性**：近 20 日均量 `≥ 500 張` 且 均成交額 `≥ 2,000 萬台幣`<br>2. **多頭排列**：最新收盤價同時站上 `MA20`、`MA60`、`MA120`<br>3. **乾淨價量**：最新日成交量 `> 0`，且近 65 交易日無單日超過 `±10.5%` 之未還原減資／錯誤跳空<br>4. **營收創高**：最新完整月份月營收創近 12 個月新高（`≥ 99.9%` 最大值）<br>5. **成長動能**：月營收 `YoY ≥ +15%` 且 `近 3 月均營收 / 近 12 月均營收 > 1.0`<br>6. **排序公式**：`rank_pct(近3月/近12月均營收) + rank_pct(近60日報酬率)` 取前 `N` 檔（預設 `10` 檔，可設 `10～15` 檔） |
| **年度再平衡** | 每年 1 月 | 每年 1 月首次換股時將核心與衛星總資金調回 `50% / 50%`。 |
| **交易摩擦模擬** | 嚴苛標準 | 手續費 `0.1425%`（低消 20 元）＋ 賣出證交稅 `0.3%`（ETF `0.1%`）＋ **個股單邊滑價 `0.15%`**（來回合約 `0.885%`）。 |

---

## 三、歷史研究方法論與防作弊驗證（2019/07 ～ 2026/11）

在投入即時模擬盤前，本策略經過嚴格的零灌水研究檢驗：

- **正確基準選擇**：採用**含息還原 `0050.TW`** 而非不含息價格指數 `^TWII`，避免高估主動策略超額報酬。
- **防公告時間前視偏差**：刻意將換股日從每月 11 日延後至 **13 / 15 / 18 日**（徹底跨過週末與春節法定順延），年化皆維持在 `+40.2% ~ +45.2%`，證實超額來自營收動能漂移（PEAD）而非偷跑。
- **參數高原檢驗（反過擬合）**：變動持股數（`6 / 8 / 10 / 12 / 15 / 20` 檔）與 `YoY` 門檻（`0% / 10% / 15% / 20% / 30%`），11 組鄰近參數皆勝過 0050（區塊重抽樣勝率 `86.8% ~ 95.9%`）。
- **誠實揭露限制**：免費公開資料母體僅包含現行上市櫃股票（具潛在倖存者偏差），且歷史挑選過程存在多重測試偏差。即使在額外硬扣「每年 `2%～4%` 下市懲罰＋最高 `1.385%` 滑價」後策略仍具正超額，**唯一零洩漏的終極檢驗仍是本專案所建置的即時前瞻模擬盤（Paper Trading）**。

| 期間 (2019/07 – 2026/11，扣 0.885% 摩擦) | 年化報酬 (CAGR) | 最大回撤 (MDD) | 日夏普比率 | 區塊重抽樣勝 0050 機率 |
| :--- | :---: | :---: | :---: | :---: |
| **100% 死抱含息 `0050.TW`** | `+27.5%` | `-33.8%` | `1.23` | 基準 |
| **路線 3A（50% 0050 + 50% F2c，年再平衡）** | **`+40.2%`** | **`-32.2%`** | **`1.39`** | **`92.9%`** |

*(8 個年度中 3A 勝 4 年、負 4 年；遇到如 2025 年營收動能冷冬可能單年落後 0050 約 20%，但核心 50% 0050 仍守住正報酬。)*

---

## 四、快速安裝與啟動（Quick Start）

### 1. 環境安裝（適用 Windows / macOS / Linux）

```bash
git clone https://github.com/amelia-0324/tw-equity-quant-radar.git
cd tw-equity-quant-radar

# 建立獨立虛擬環境並安裝依賴
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 啟動互動式網頁儀表板（推薦）

```bash
python dashboard_server.py --open-browser
```

瀏覽器將自動開啟 **`http://127.0.0.1:8530`**，可於網頁上完成：
- 一鍵初始化模擬盤（自訂本金、持股檔數 `10/12/15`、滑價率）
- 一鍵掃描全市場最新名單、勾選跳過漲停股、填入真實開盤價並預覽試算
- 即時查看 **3A vs 100% 0050** 累積報酬曲線、資產配置環形圖與持股明細
- 一鍵匯出 Excel 友善之 `trade_log.csv` 與 `nav_history.csv`

### 3. 命令列模式（CLI）

```bash
# 掃描本月 F2c 候選清單（唯讀，不更動帳本）
python cli.py scan

# 初始化全新模擬盤
python cli.py init --capital 1000000 --slots 10

# 更新最新收盤價、檢查除息並顯示 0050 對照戰績
python cli.py status

# 執行每月換股（先 --dry-run 預覽；遇漲停可用 --skip 自動由備補遞補）
python cli.py rebalance --dry-run
python cli.py rebalance --skip 2395

# 每年 1 月執行 50/50 年度再平衡
python cli.py annual-rebalance --dry-run
python cli.py annual-rebalance
```

### 4. Windows 一鍵批次檔與無人值守每日排程

在 Windows 環境下完成 `pip install -r requirements.txt` 後，可直接雙擊專案根目錄之 `.bat` 檔：
- `0_啟動3A網頁儀表板.bat`：一鍵啟動本機網頁儀表板
- `6_啟用每日自動模擬交易排程.bat`：註冊 Windows 工作排程器（每週一～五 `15:30` 以 `pythonw.exe` 靜默背景更新淨值與除息，每月 15 日後自動掛單並於隔日開盤價成交，電腦關機則開機自動補跑）
- `7_停用每日自動排程.bat`：一鍵移除排程（不刪除帳本資料）

### 5. 執行自動化測試

```bash
pytest -q
```

---

## 五、專案結構

```text
.
├── cli.py                        # CLI 命令列入口
├── dashboard_server.py           # FastAPI 儀表板後端 API
├── auto_daily_runner.py          # 無人值守每日自動盯市與換股入口
├── setup_scheduler.py            # Windows 工作排程器安裝/移除工具
├── radar_3a/
│   ├── config.py                 # 鎖定策略參數、交易費率與 SSL 環境處理
│   ├── data_fetcher.py           # TWSE/TPEx 清單、MOPS 月營收快取、Yahoo 日線抓取
│   ├── strategy_3a.py            # F2c 選股篩選、異常跳空防堵與買賣比對
│   ├── paper_ledger.py           # 模擬盤帳本、零股試算、自動除息與戰報輸出
│   └── auto_runner.py            # T日預約 → T+1真實開盤價成交與多日補跑引擎
├── static/
│   └── index.html                # 深色金融風格單頁互動式網頁儀表板（純 SVG）
├── tests/
│   └── test_radar_3a.py          # 策略篩選、帳本費稅、漲跌停遞補與 API 單元測試
├── data/                         # 執行期快取與模擬盤帳本（已加入 .gitignore）
├── reports/                      # 每次掃描輸出之 Markdown 戰報（已加入 .gitignore）
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## 六、License

本專案採用 [MIT License](LICENSE) 授權。
