from __future__ import annotations

import datetime
import html as html_lib
import logging
import re
import time
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

# 關閉非關鍵警告與 yfinance 冗餘日誌，保持終端機與畫面乾淨
warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# =========================================================
# 頁面基本設定與深藍科技質感 CSS（高仿行動版台股籌碼儀表板 v15.0）
# =========================================================
st.set_page_config(
    page_title="台股全方位籌碼與量化選股儀表板 v15.0",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def _render_html(html: str) -> None:
    """移除每行前導空白與空行，徹底避免 Streamlit Markdown 將 HTML 誤判為縮排程式碼區塊"""
    clean = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


# 深藍行動優先樣式（台股紅漲綠跌配色、2欄迷你折線圖卡、3欄熱力圖、膠囊導覽列）
_render_html(
    """
    <style>
    .stApp { background-color: #0a101d; color: #e6edf3; }
    .block-container { padding-top: 1.1rem; padding-bottom: 2.5rem; max-width: 780px; }

    /* 頂部 2x5 導覽按鈕客製化 */
    div[data-testid="stButton"] > button[kind="secondary"] {
        background-color: #131d2e;
        color: #9fb0c7;
        border: 1px solid #223149;
        border-radius: 10px;
        font-size: 0.84rem;
        font-weight: 600;
        padding: 0.35rem 0.25rem;
        transition: all 0.15s ease;
    }
    div[data-testid="stButton"] > button[kind="secondary"]:hover {
        border-color: #38bdf8;
        color: #f0f6fc;
        background-color: #19263c;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(135deg, #0ea5e9 0%, #2563eb 100%);
        color: #ffffff;
        border: 1px solid #38bdf8;
        border-radius: 10px;
        font-size: 0.84rem;
        font-weight: 700;
        padding: 0.35rem 0.25rem;
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.25);
    }

    /* 台股標準紅漲綠跌 */
    .tw-up { color: #ff5c5c !important; }
    .tw-down { color: #2ecc71 !important; }
    .tw-flat { color: #94a3b8 !important; }

    /* 基礎卡片 */
    .dash-panel {
        background-color: #111a2a;
        border: 1px solid #223149;
        border-radius: 14px;
        padding: 16px 16px 14px 16px;
        margin-bottom: 14px;
    }
    .panel-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
        flex-wrap: wrap;
        gap: 6px;
    }
    .panel-title { font-size: 1.05rem; font-weight: 700; color: #f0f6fc; }
    .date-pill {
        background: rgba(56, 189, 248, 0.14);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .mkt-pill {
        background: rgba(99, 102, 241, 0.22);
        color: #a5b4fc;
        border-radius: 8px;
        padding: 2px 8px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-left: 6px;
    }

    /* 首頁：2 欄即時行情 & 國際指標（含迷你 SVG 折線圖） */
    .spark-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 10px;
        margin-top: 8px;
        margin-bottom: 14px;
    }
    .spark-card {
        background-color: #131d2e;
        border: 1px solid #223149;
        border-radius: 12px;
        padding: 12px 13px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .spark-card-hl {
        border-color: rgba(46, 204, 113, 0.45);
        background: linear-gradient(155deg, #131d2e 0%, #11222a 100%);
    }
    .spark-top {
        font-size: 0.76rem;
        color: #9fb0c7;
        margin-bottom: 6px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .spark-body {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 6px;
    }
    .spark-price { font-size: 1.18rem; font-weight: 800; color: #f8fafc; line-height: 1.15; }
    .spark-chg { font-size: 0.78rem; font-weight: 700; margin-top: 3px; }
    .spark-svg { width: 76px; height: 34px; flex-shrink: 0; }

    /* 2 欄數據瓷磚（法人 / 融資 / 期貨） */
    .stat-grid-2 {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 10px;
        margin-bottom: 10px;
    }
    .stat-tile {
        background-color: #172336;
        border: 1px solid #253650;
        border-radius: 12px;
        padding: 13px 14px;
    }
    .stat-tile-focus {
        border-color: #38bdf8;
        box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.25);
    }
    .st-lbl { font-size: 0.78rem; color: #9fb0c7; margin-bottom: 5px; }
    .st-val { font-size: 1.38rem; font-weight: 800; line-height: 1.2; }
    .st-sub { font-size: 0.74rem; color: #8b9bb4; margin-top: 5px; line-height: 1.45; }

    /* 法人橫向比例條 */
    .bar-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 8px 0;
        font-size: 0.82rem;
    }
    .bar-name { width: 84px; color: #cbd5e1; flex-shrink: 0; }
    .bar-track {
        flex: 1;
        height: 8px;
        background-color: #0b111c;
        border-radius: 999px;
        overflow: hidden;
    }
    .bar-fill { height: 100%; border-radius: 999px; }
    .bar-num { width: 92px; text-align: right; font-weight: 700; flex-shrink: 0; }

    /* 熱力圖 3 欄方塊 */
    .heat-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 8px;
        margin-top: 10px;
        margin-bottom: 12px;
    }
    .heat-tile {
        border-radius: 10px;
        padding: 14px 8px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .heat-name { font-size: 0.84rem; font-weight: 700; color: #ffffff; }
    .heat-pct { font-size: 0.90rem; font-weight: 800; color: #ffffff; margin-top: 4px; }
    .heat-sub { font-size: 0.68rem; color: rgba(255,255,255,0.78); margin-top: 2px; }

    /* 主動式 ETF 2x3 卡片 */
    .etf-mini-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 9px;
        margin-bottom: 12px;
    }
    .etf-mini-card {
        background-color: #131d2e;
        border: 1px solid #24344d;
        border-radius: 12px;
        padding: 11px 13px;
    }
    .etf-mini-card-active {
        border-color: #38bdf8;
        background: linear-gradient(145deg, #132238 0%, #101b2c 100%);
    }
    .etf-code { font-size: 0.92rem; font-weight: 700; color: #38bdf8; }
    .etf-meta { font-size: 0.74rem; color: #9fb0c7; margin-top: 3px; }

    /* 沿用並美化 v14.0 選股與體質卡片 */
    .risk-card {
        background-color: #131d2e;
        border: 1px solid #223149;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .hero-card {
        background: linear-gradient(145deg, #131d2e 0%, #0f1a2d 100%);
        border: 1px solid #38bdf866;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .etf-pick-card {
        background: linear-gradient(145deg, #131d2e 0%, #12212d 100%);
        border: 1px solid #2ecc7166;
        border-radius: 12px;
        padding: 15px 18px;
        margin-bottom: 12px;
    }
    .value-top-card {
        background: linear-gradient(145deg, #131d2e 0%, #112036 100%);
        border: 1px solid #38bdf866;
        border-radius: 12px;
        padding: 15px 18px;
        margin-bottom: 12px;
    }
    .advice-card {
        background: linear-gradient(145deg, #131d2e 0%, #162238 100%);
        border-left: 4px solid #38bdf8;
        border-top: 1px solid #223149;
        border-right: 1px solid #223149;
        border-bottom: 1px solid #223149;
        border-radius: 10px;
        padding: 15px 18px;
        margin-bottom: 12px;
    }
    .card-title { font-size: 0.85rem; color: #9fb0c7; margin-bottom: 4px; }
    .card-value { font-size: 1.85rem; font-weight: 700; line-height: 1.2; }
    .card-sub { font-size: 0.82rem; color: #9fb0c7; margin-top: 6px; line-height: 1.5; }
    .badge-red { background: rgba(255,92,92,0.18); color: #ff6b6b; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; display: inline-block; margin: 2px 4px 2px 0; }
    .badge-yellow { background: rgba(245,158,11,0.20); color: #fbbf24; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; display: inline-block; margin: 2px 4px 2px 0; }
    .badge-green { background: rgba(46,204,113,0.18); color: #2ecc71; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; display: inline-block; margin: 2px 4px 2px 0; }
    .badge-blue { background: rgba(56,189,248,0.18); color: #38bdf8; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; display: inline-block; margin: 2px 4px 2px 0; }
    .badge-purple { background: rgba(192,132,252,0.18); color: #c084fc; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; display: inline-block; margin: 2px 4px 2px 0; }
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(105px, 1fr));
        gap: 8px;
        margin-top: 12px;
        margin-bottom: 10px;
    }
    .outlook-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
        gap: 8px;
        margin-top: 12px;
        margin-bottom: 10px;
    }
    .metric-box {
        background-color: #0c1322;
        border: 1px solid #1e2d45;
        border-radius: 8px;
        padding: 9px 10px;
        text-align: center;
    }
    .m-label { font-size: 0.72rem; color: #9fb0c7; }
    .m-val { font-size: 1.05rem; font-weight: 700; color: #f0f6fc; margin: 2px 0; }
    .m-note { font-size: 0.68rem; color: #8b9bb4; margin-bottom: 2px; }
    .m-tag { font-size: 0.7rem; font-weight: 600; }
    .tag-good { color: #2ecc71; }
    .tag-mid { color: #fbbf24; }
    .tag-bad { color: #ff6b6b; }
    .health-list { font-size: 0.84rem; color: #cbd5e1; margin-top: 6px; line-height: 1.6; }
    </style>
    """
)

# 內建熱門台股中文名稱備援表
FALLBACK_STOCK_NAMES: Dict[str, str] = {
    "2330": "台積電", "2454": "聯發科", "2317": "鴻海", "2382": "廣達", "2308": "台達電",
    "2303": "聯電", "3711": "日月光投控", "2881": "富邦金", "2882": "國泰金", "2891": "中信金",
    "2886": "兆豐金", "2884": "玉山金", "2383": "台光電", "6274": "台燿", "8046": "南電",
    "1815": "富喬", "3231": "緯創", "6669": "緯穎", "2357": "華碩", "2376": "技嘉",
    "3017": "奇鋐", "3324": "雙鴻", "2603": "長榮", "2609": "陽明", "2615": "萬海",
    "0050": "元大台灣50", "0056": "元大高股息", "00878": "國泰永續高股息", "00919": "群益台灣精選高息",
    "2345": "智邦", "2301": "光寶科", "2327": "國巨", "2379": "瑞昱", "3034": "聯詠",
    "3661": "世芯-KY", "5274": "信驊", "3008": "大立光", "2412": "中華電", "3045": "台灣大",
    "4904": "遠傳", "2885": "元大金", "2890": "永豐金", "2892": "第一金", "2880": "華南金",
    "2883": "凱基金", "5871": "中租-KY", "5880": "合庫金", "2887": "台新金", "2801": "彰銀",
    "2618": "長榮航", "2610": "華航", "2395": "研華", "2059": "川湖", "3653": "健策",
    "2449": "京元電子", "3037": "欣興", "2368": "金像電", "2313": "華通", "6239": "力成",
    "2347": "聯強", "3702": "大聯大", "3036": "文曄", "2404": "漢唐", "6196": "帆宣",
    "6139": "亞翔", "1519": "華城", "1513": "中興電", "1504": "東元", "1503": "士電",
    "2324": "仁寶", "4938": "和碩", "2356": "英業達", "2353": "宏碁", "2377": "微星",
    "3293": "鈊象", "6415": "矽力*-KY", "3529": "力旺", "3443": "創意", "2458": "義隆",
    "6488": "環球晶", "5483": "中美晶", "6182": "合晶", "8299": "群聯", "2344": "華邦電",
    "2408": "南亞科", "2337": "旺宏", "2360": "致茂", "6223": "旺矽", "6515": "穎崴",
    "3131": "弘塑", "3583": "辛耘", "6187": "萬潤", "3376": "新日興", "6805": "富世達",
    "2316": "楠梓電", "3044": "健鼎", "2354": "鴻準", "2385": "群光", "3005": "神基",
    "2474": "可成", "2392": "正崴", "4958": "臻鼎-KY", "6176": "瑞儀", "2371": "大同",
    "1101": "台泥", "1102": "亞泥", "1216": "統一", "2912": "統一超", "2207": "和泰車",
    "9910": "豐泰", "1476": "儒鴻", "1477": "聚陽", "9904": "寶成", "2105": "正新",
    "2002": "中鋼", "1301": "台塑", "1303": "南亞", "1326": "台化", "6505": "台塑化",
}

# 當證交所/櫃買中心 OpenAPI 暫時無法連線時的備援核心候選股池（涵蓋市值前 150 大與主流成長/高息股）
FALLBACK_MARKET_UNIVERSE: List[str] = [
    "2330", "2454", "2317", "2382", "2308", "2303", "3711", "2881", "2882", "2891",
    "2886", "2884", "2383", "6274", "8046", "3231", "6669", "2357", "2376", "3017",
    "3324", "2603", "2609", "2615", "2345", "2301", "2327", "2379", "3034", "3661",
    "5274", "3008", "2412", "3045", "4904", "2885", "2890", "2892", "2880", "2883",
    "5871", "5880", "2887", "2801", "2618", "2610", "2395", "2059", "3653", "2449",
    "3037", "2368", "2313", "6239", "2347", "3702", "3036", "2404", "6196", "6139",
    "1519", "1513", "1504", "1503", "2324", "4938", "2356", "2353", "2377", "3293",
    "3529", "3443", "2458", "6488", "5483", "8299", "2360", "6223", "6515", "3131",
    "3583", "6187", "3376", "6805", "3044", "2385", "3005", "2474", "4958", "6176",
    "1216", "2912", "2207", "1476", "1477", "9904", "2105", "1102", "2002", "6505",
    "2352", "2351", "2451", "2439", "3023", "3042", "3264", "3374", "3533", "3665",
    "3706", "4915", "5347", "5434", "6121", "6269", "6285", "6409", "6531", "8069",
]

# 各目標 ETF 預設配置與參考現有成分股（使用者可於介面直接修改更新）
ETF_PRESETS: Dict[str, Dict] = {
    "0056 元大高股息（被動規則模擬）": {
        "mode": "passive_0056",
        "desc": "模擬台灣高股息指數編製規則：鎖定高流動性中大型股，排除現有成分股後，依『預估未來一年現金殖利率』、獲利穩健度與前瞻成長篩選下季（6月／12月）潛力新兵。",
        "default_holdings": (
            "2603, 2303, 2379, 3034, 2357, 2382, 3231, 2301, 2356, 4938, "
            "2324, 2353, 2376, 2377, 2454, 3711, 2891, 2886, 2885, 2890, "
            "2884, 2882, 2881, 2880, 2892, 2618, 2609, 2615, 2347, 3702, "
            "3036, 2449, 6239, 2385, 3005, 2474, 6176, 2317, 1102, 1216, "
            "2404, 3044, 5871, 6139, 3293"
        ),
        "horizon": "未來 3～6 個月（瞄準 6 月／12 月換股審核）",
    },
    "00981A 主動式科技成長 ETF（DNA 逆向模仿）": {
        "mode": "active_dna",
        "style_bias": "growth_tech",
        "desc": "針對主動式成長／科技動能 ETF：自動萃取下方『現有核心持股』的 6 維量化 DNA（體質、RS動能、營收加速、本益比、殖利率、Beta），在未持有股票中尋找 DNA 最吻合且『投信近期開始潛伏建倉』的候選股。",
        "default_holdings": "2330, 2454, 2382, 2308, 6669, 3017, 2383, 2345, 2059, 3653, 2368, 6223",
        "horizon": "未來 3～6 個月（主動型動態換股與投信作帳潛力）",
    },
    "00403A / 自訂主動式 ETF（均衡成長＋高息 DNA 模仿）": {
        "mode": "active_dna",
        "style_bias": "balanced_alpha",
        "desc": "針對均衡型／自訂主動式 ETF（如 00403A 或其他主動基金）：直接貼上該 ETF 官網最新公布的前 10～15 大持股，引擎將即時逆向學習其選股偏好，結合未來前瞻成長與投信買盤推薦最像下一個目標的 1～5 檔個股。",
        "default_holdings": "2330, 2317, 2454, 2308, 2881, 2891, 2383, 3017, 2345, 2404, 3044, 2449",
        "horizon": "未來 3～6 個月（依貼上持股自動學習風格）",
    },
}


# =========================================================
# 工具函式與資料結構
# =========================================================
def get_finmind_token() -> str:
    """優先讀取側邊欄手動輸入的 Token，其次讀取 Streamlit Secrets 中的 FINMIND_TOKEN"""
    if st.session_state.get("user_finmind_token"):
        return str(st.session_state["user_finmind_token"]).strip()
    try:
        return str(st.secrets.get("FINMIND_TOKEN", "")).strip()
    except Exception:
        return ""


def _safe_float(val) -> Optional[float]:
    """安全轉換為有限浮點數"""
    try:
        if val is None:
            return None
        if isinstance(val, str):
            v = val.replace(",", "").replace("%", "").strip()
            if v in ("", "-", "--", "N/A", "nan", "None"):
                return None
            f = float(v)
        else:
            f = float(val)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def _safe_pct_change(series: pd.Series, periods: int = 1) -> pd.Series:
    """百分比變化計算（避免停牌日產生假性 0% 漲跌）"""
    s = pd.to_numeric(series, errors="coerce")
    prev = s.shift(periods)
    return s / prev.where(prev != 0.0) - 1.0


def _dedup_sort_index(df: pd.DataFrame) -> pd.DataFrame:
    """移除重複日期索引並按時間排序"""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def round_tw_tick(price: float) -> float:
    """依台股證券交易升降單位規則四捨五入"""
    if pd.isna(price) or price <= 0:
        return 0.0
    if price < 10:
        tick = 0.01
    elif price < 50:
        tick = 0.05
    elif price < 100:
        tick = 0.1
    elif price < 500:
        tick = 0.5
    elif price < 1000:
        tick = 1.0
    else:
        tick = 5.0
    return round(round(price / tick) * tick, 2)


def _fmt_num(val: Optional[float], suffix: str = "", signed: bool = False) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{val:+.1f}{suffix}" if signed else f"{val:.1f}{suffix}"


def rolling_zscore(
    series: pd.Series,
    window: int = 60,
    min_periods: int = 20,
    clip_val: float = 4.0,
) -> pd.Series:
    """逐日滾動 Z-Score（無前視偏誤）"""
    s = pd.to_numeric(series, errors="coerce")
    roll = s.rolling(window=window, min_periods=min_periods)
    mean = roll.mean()
    std = roll.std(ddof=0)

    valid_obs = s.notna() & mean.notna() & std.notna()
    safe_std = std.where(std >= 1e-8)
    z = (s - mean) / safe_std
    z = z.where(~(valid_obs & (std < 1e-8)), 0.0)
    return z.clip(-clip_val, clip_val)


def get_selection_grade(score: int) -> Tuple[str, str, str, str]:
    """依選股綜合總分（0~100，越高越佳）回傳 (燈號圖示, 評級文字, 文字色碼, 徽章 CSS 類別)"""
    if score >= 78:
        return "🔥", "強力首選 (S級)", "#3fb950", "badge-green"
    elif score >= 65:
        return "🚀", "優質偏多 (A級)", "#58a6ff", "badge-blue"
    elif score >= 52:
        return "⚖️", "中性觀察 (B級)", "#e3b341", "badge-yellow"
    return "❄️", "動能偏弱 (C級)", "#ff7b72", "badge-red"


def get_risk_light(risk_score: int) -> Tuple[str, str, str, str]:
    """依風控風險分（0~100，越低越安全）回傳燈號"""
    if risk_score >= 65:
        return "🔴", "警戒", "#ff7b72", "badge-red"
    elif risk_score >= 48:
        return "🟡", "留意", "#e3b341", "badge-yellow"
    return "🟢", "安全", "#3fb950", "badge-green"


@dataclass
class StockSelectionWeights:
    """
    選股與體質優先核心權重架構（合計 100%）：
    1. 靜態體質因子 (Static Quality): 25%
    2. 動態動能因子 (Dynamic Alpha):  30%
    3. 未來前瞻因子 (Forward Outlook):25%
    4. 風控安全邊際 (Risk Control):   20%
    """
    w_static_quality: float = 0.25
    w_dynamic_alpha: float = 0.30
    w_forward_outlook: float = 0.25
    w_risk_control: float = 0.20

    w_us_tech: float = 0.24
    w_rates_fx: float = 0.18
    w_tw_market: float = 0.22
    w_commodities: float = 0.12
    w_btc_liquidity: float = 0.10
    w_vix_news: float = 0.14


@dataclass
class ModelConfig:
    window_days: int = 10
    chip_smooth_days: int = 5
    weights: StockSelectionWeights = field(default_factory=StockSelectionWeights)


@dataclass
class StaticQualityReport:
    """【靜態體質因子】歷史財報護城河與估值品質報告"""
    quality_score: int
    rating: str
    pe: Optional[float] = None
    pb: Optional[float] = None
    roe_pct: Optional[float] = None
    op_margin_pct: Optional[float] = None
    rev_growth_pct: Optional[float] = None
    div_yield_pct: Optional[float] = None
    source_note: str = "Yahoo"
    strengths: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class ForwardOutlookReport:
    """【未來前瞻因子】個股前瞻預估 + 全球總經領先景氣預期報告"""
    outlook_score: int
    stock_forward_score: int
    macro_forward_score: int
    rating: str
    trailing_pe: Optional[float] = None
    forward_pe: Optional[float] = None
    implied_eps_growth_pct: Optional[float] = None
    target_mean_price: Optional[float] = None
    target_upside_pct: Optional[float] = None
    analyst_count: Optional[int] = None
    rev_accel_pct: Optional[float] = None
    macro_highlights: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class DynamicMomentumReport:
    """【動態因子】相對強弱 RS、波動率壓縮突破、法人資金流向與籌碼痛點"""
    dynamic_score: int
    rating: str
    rs_vs_ma20_pct: Optional[float] = None
    rs_new_high_60d: bool = False
    vol_squeeze_ratio: Optional[float] = None
    is_squeeze_breakout: bool = False
    stealth_accum_pct: Optional[float] = None
    is_stealth_accum: bool = False
    trust_consec_buy: int = 0
    trust_5d_net_lots: Optional[float] = None
    rolling_beta_60d: float = 1.0
    pain_status: str = "中性正常"
    pain_note: str = ""
    downside_has_badge: bool = False
    downside_note: str = ""
    signals: List[str] = field(default_factory=list)


@dataclass
class RiskControlReport:
    """【風控因子 (佔比 20%)】大盤系統風險 (MRI) 與個股下行風險 (SRI)"""
    sri_risk: int
    mri_risk: int
    risk_safety_score: int
    sri_velocity_3d: float
    velocity_tag: str
    regime_name: str
    divergence_warning: Optional[str] = None
    macro_snapshot: Dict[str, Optional[float]] = field(default_factory=dict)


@dataclass
class TenDayWindowMetrics:
    """【前 10 個交易日整體評估】聚合近 10 日價格走勢、風控穩定度與籌碼動向（取代單日雜訊）"""
    ret_10d_pct: Optional[float] = None
    avg_select_score_10d: float = 50.0
    avg_sri_risk_10d: float = 50.0
    above_vwap_days_10d: int = 0
    smart_10d_vol_ratio: Optional[float] = None
    trust_10d_net_lots: Optional[float] = None
    trust_10d_buy_days: int = 0
    margin_10d_chg_pct: Optional[float] = None
    cmf_10d: Optional[float] = None
    chip_10d_score: int = 50
    trend_10d_score: int = 50
    summary_note: str = ""


@dataclass
class BriefDiagnosisAdvice:
    """單股體質診斷之個人化簡短建議（依該股情境劇本與真實數據動態生成，避免千篇一律）"""
    archetype_title: str
    accent_color: str
    one_liner: str
    key_edge: str
    main_bottleneck: str
    action_playbook: str


@dataclass
class ComprehensiveStockResult:
    """綜合選股診斷完整輸出"""
    symbol: str
    display_name: str
    date: str
    close: float
    total_score: int
    action_tag: str
    action_badge_cls: str
    action_desc: str
    static_quality: StaticQualityReport
    dynamic_momentum: DynamicMomentumReport
    forward_outlook: ForwardOutlookReport
    risk_control: RiskControlReport
    ten_day_metrics: TenDayWindowMetrics
    brief_advice: BriefDiagnosisAdvice
    entry_zone_low: float
    entry_zone_high: float
    target_p: float
    stop_p: float
    stk_note: str
    hist_df: pd.DataFrame


@dataclass
class ETFDnaProfile:
    """從主動式 ETF 現有持股逆向萃取出的 6 維選股 DNA 畫像"""
    sample_count: int
    avg_quality: float
    avg_dynamic: float
    avg_outlook: float
    median_pe: float
    median_yield: float
    median_beta: float
    style_summary: str


@dataclass
class ETFPredictionCandidate:
    """ETF 未來 3～6 個月潛力入選候選股結果"""
    stock_id: str
    display_name: str
    match_score: int                # 綜合入選契合度 (0~100)
    primary_metric_label: str       # 主指標名稱（預估未來殖利率 / DNA 相似度）
    primary_metric_val: str         # 主指標數值
    est_forward_yield: Optional[float]
    dna_similarity_pct: Optional[float]
    trust_signal: str
    reasons: List[str]
    analysis: ComprehensiveStockResult


@dataclass
class ValueTopPick:
    """近 10 日多維評估｜績優價值佈局 Top 10 候選結果"""
    stock_id: str
    display_name: str
    is_strict_qualified: bool       # 是否嚴格符合「10日多維績優價值」全條件
    tier_badge: str                 # 狀態徽章文字
    tier_badge_cls: str             # 徽章 CSS 類別
    value_10d_score: int            # 10日多維綜合評分（體質30% + 10日籌碼25% + 未來前瞻25% + 10日趨勢風控20%）
    quality_score: int              # 靜態體質分數
    chip_10d_score: int             # 近 10 日籌碼健康分
    outlook_score: int              # 未來前瞻因子分
    trend_10d_score: int            # 近 10 日整體趨勢與穩健度分
    total_score: int                # 當日綜合選股總分
    highlights: List[str]           # 10日數據、籌碼與未來因子亮點摘要
    analysis: ComprehensiveStockResult


# =========================================================
# 無前視偏誤向量化因子演算法
# =========================================================
def compute_rolling_beta_series(
    stock_close: pd.Series,
    mkt_close: pd.Series,
    window: int = 60,
    min_periods: int = 20,
    clip_bounds: Tuple[float, float] = (0.25, 2.20),
    default_beta: float = 1.0,
) -> pd.Series:
    aligned_stk = pd.to_numeric(stock_close, errors="coerce").reindex(mkt_close.index)
    s_ret = _safe_pct_change(aligned_stk, periods=1)
    m_ret = _safe_pct_change(pd.to_numeric(mkt_close, errors="coerce"), periods=1)

    both_valid = s_ret.notna() & m_ret.notna()
    s_clean = s_ret.where(both_valid)
    m_clean = m_ret.where(both_valid)

    cov_sm = s_clean.rolling(window=window, min_periods=min_periods).cov(m_clean)
    var_m = m_clean.rolling(window=window, min_periods=min_periods).var()

    beta = cov_sm / var_m.where(var_m >= 1e-10)
    beta = beta.replace([np.inf, -np.inf], np.nan).fillna(default_beta)
    return beta.clip(lower=clip_bounds[0], upper=clip_bounds[1]).round(2).rename("rolling_beta_60d")


def compute_chip_pain_series(
    stock_df: pd.DataFrame,
    margin_series: Optional[pd.Series] = None,
    vwap_window: int = 20,
    z_window: int = 60,
    z_min_periods: int = 20,
) -> pd.DataFrame:
    """向量化自適應籌碼痛點指數（20日典型價 VWAP + 融資變化 Z-Score）"""
    idx = stock_df.index
    high = pd.to_numeric(stock_df["High"], errors="coerce")
    low = pd.to_numeric(stock_df["Low"], errors="coerce")
    close = pd.to_numeric(stock_df["Close"], errors="coerce")
    vol = pd.to_numeric(stock_df["Volume"], errors="coerce").fillna(0.0)

    tp = (high + low + close) / 3.0
    vol_sum = vol.rolling(vwap_window, min_periods=vwap_window).sum()
    pv_sum = (tp * vol).rolling(vwap_window, min_periods=vwap_window).sum()
    roll_vwap = (pv_sum / vol_sum.replace(0.0, np.nan)).fillna(
        close.rolling(vwap_window, min_periods=vwap_window).mean()
    )

    price_vs_vwap_pct = (close / roll_vwap.where(roll_vwap > 0.0) - 1.0) * 100.0
    vwap_z = rolling_zscore(price_vs_vwap_pct, window=z_window, min_periods=z_min_periods)

    if margin_series is not None and not margin_series.empty:
        margin_raw = pd.to_numeric(margin_series, errors="coerce")
        margin_raw = margin_raw[~margin_raw.index.duplicated(keep="last")].sort_index()
        margin = margin_raw.reindex(idx)
        prev_margin = margin.shift(vwap_window)
        margin_chg_pct = (margin / prev_margin.where(prev_margin > 0.0) - 1.0) * 100.0
        margin_z = rolling_zscore(margin_chg_pct, window=z_window, min_periods=z_min_periods)
    else:
        margin_chg_pct = pd.Series(np.nan, index=idx, dtype=float)
        margin_z = pd.Series(np.nan, index=idx, dtype=float)

    has_data = price_vs_vwap_pct.notna() & margin_chg_pct.notna()
    z_ready = vwap_z.notna() & margin_z.notna()

    is_classic_squeeze = (margin_chg_pct >= 10.0) & (price_vs_vwap_pct <= -8.0)
    is_adaptive_squeeze = z_ready & (margin_z >= 1.5) & (vwap_z <= -1.5) & (price_vs_vwap_pct <= -2.5)
    is_squeeze = has_data & (is_classic_squeeze | is_adaptive_squeeze)

    is_classic_clean = (margin_chg_pct <= -5.0) & (price_vs_vwap_pct >= 0.0)
    is_adaptive_clean = z_ready & (margin_z <= -1.0) & (vwap_z >= 0.5) & (price_vs_vwap_pct >= 0.0)
    is_clean = has_data & (~is_squeeze) & (is_classic_clean | is_adaptive_clean)

    risk_adj = np.select([is_squeeze, is_clean], [14.0, -9.0], default=0.0)
    status = np.select(
        [~has_data, is_squeeze, is_clean],
        ["暫無融資資料", "籌碼擁擠預警", "籌碼乾淨浮額少"],
        default="籌碼中性",
    )

    return pd.DataFrame(
        {
            "vwap_20": roll_vwap.round(2),
            "price_vs_vwap_pct": price_vs_vwap_pct.round(2),
            "vwap_zscore_60d": vwap_z.round(2),
            "margin_chg_20d_pct": margin_chg_pct.round(1),
            "margin_zscore_60d": margin_z.round(2),
            "pain_status": status,
            "pain_risk_adj": risk_adj.astype(float),
        },
        index=idx,
    )


def compute_downside_alpha_series(
    stock_df: pd.DataFrame,
    twii_df: pd.DataFrame,
    inst_net_shares_series: Optional[pd.Series] = None,
    lookback_days: int = 60,
) -> pd.DataFrame:
    """向量化逐日逆風韌性係數"""
    idx = twii_df.index
    if stock_df is None or twii_df is None or stock_df.empty or twii_df.empty:
        return pd.DataFrame(
            {"down_days_count": 0, "avg_stock_ret_pct": np.nan, "avg_twii_ret_pct": np.nan,
             "avg_inst_net_lots": np.nan, "has_badge": 0, "resilience_bonus": 0.0},
            index=idx,
        )

    s_close = pd.to_numeric(stock_df["Close"], errors="coerce").reindex(idx)
    m_close = pd.to_numeric(twii_df["Close"], errors="coerce")
    s_ret = _safe_pct_change(s_close, periods=1) * 100.0
    m_ret = _safe_pct_change(m_close, periods=1) * 100.0

    is_down = ((m_ret <= -1.0) & s_ret.notna() & m_ret.notna()).astype(float)
    down_cnt = is_down.rolling(lookback_days, min_periods=1).sum()
    safe_cnt = down_cnt.where(down_cnt > 0.0)

    avg_s = (s_ret.where(is_down == 1.0, 0.0)).rolling(lookback_days, min_periods=1).sum() / safe_cnt
    avg_m = (m_ret.where(is_down == 1.0, 0.0)).rolling(lookback_days, min_periods=1).sum() / safe_cnt

    if inst_net_shares_series is not None and not inst_net_shares_series.empty:
        inst_raw = pd.to_numeric(inst_net_shares_series, errors="coerce")
        inst_raw = inst_raw[~inst_raw.index.duplicated(keep="last")].sort_index()
        inst_lots = inst_raw.reindex(idx) / 1000.0
        inst_valid_down = ((is_down == 1.0) & inst_lots.notna()).astype(float)
        inst_cnt = inst_valid_down.rolling(lookback_days, min_periods=1).sum()
        avg_inst = (
            inst_lots.where(inst_valid_down == 1.0, 0.0).rolling(lookback_days, min_periods=1).sum()
            / inst_cnt.where(inst_cnt > 0.0)
        )
    else:
        avg_inst = pd.Series(np.nan, index=idx, dtype=float)

    cond_pos_ret = avg_s > 0.0
    cond_inst_defend = avg_inst.notna() & (avg_inst > 0.0) & ((avg_s - avg_m) >= 1.0)
    has_badge = ((down_cnt >= 2.0) & (cond_pos_ret | cond_inst_defend)).astype(int)
    resilience_bonus = np.where(has_badge == 1, -5.0, 0.0)

    return pd.DataFrame(
        {
            "down_days_count": down_cnt.fillna(0).astype(int),
            "avg_stock_ret_pct": avg_s.round(2),
            "avg_twii_ret_pct": avg_m.round(2),
            "avg_inst_net_lots": avg_inst.round(1),
            "has_badge": has_badge,
            "resilience_bonus": resilience_bonus.astype(float),
        },
        index=idx,
    )


# =========================================================
# 後台資料擷取層（含快取＋兩階段漏斗全市場快篩 API）
# =========================================================
BEARISH_KW: Dict[str, float] = {
    "升息": 3.0, "通膨": 2.5, "關稅": 3.0, "制裁": 2.5, "禁令": 2.5,
    "重挫": 3.0, "崩跌": 3.5, "暴跌": 3.5, "斷頭": 3.5, "衰退": 3.0,
    "停滯": 2.5, "戰爭": 3.0, "衝突": 2.5, "賣超": 2.0, "提款": 2.0,
    "緊縮": 2.5, "鷹派": 2.5, "下修": 2.0, "恐慌": 2.5, "破底": 2.5,
}
BULLISH_KW: Dict[str, float] = {
    "降息": 3.0, "鴿派": 2.5, "寬鬆": 2.5, "創高": 2.0, "買超": 2.0,
    "回補": 2.0, "強彈": 2.0, "大漲": 2.0, "利多": 2.0, "資本支出": 2.0,
    "擴產": 2.0, "和談": 2.5, "停火": 3.0, "上修": 2.0, "優於預期": 2.5,
    "護盤": 2.0, "景氣回溫": 2.0, "AI": 1.5, "訂單": 1.5,
}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_tw_stock_name_map(token: str) -> Dict[str, str]:
    name_map = dict(FALLBACK_STOCK_NAMES)
    params = {"dataset": "TaiwanStockInfo"}
    if token:
        params["token"] = token
    try:
        r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=10)
        if r.status_code == 200:
            j = r.json()
            if j.get("status") == 200 and j.get("data"):
                for item in j["data"]:
                    sid = str(item.get("stock_id", "")).strip()
                    sname = str(item.get("stock_name", "")).strip()
                    if sid and sname:
                        name_map[sid] = sname
    except Exception:
        pass
    return name_map


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_tw_market_snapshot() -> Tuple[pd.DataFrame, str]:
    """
    【第一階段漏斗】批次向證交所 (TWSE) 與櫃買中心 (TPEX) OpenAPI 取得全台股當日估價與成交值快照。
    僅需 2~4 次 HTTP 請求，完全不觸發限流；若伺服器無法連線，自動降級為內建 120 檔台股核心池。
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    records: Dict[str, Dict] = {}
    sources_ok: List[str] = []

    # 1. 證交所上市個股本益比、殖利率、股價淨值比
    try:
        r_pe = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL",
            timeout=10,
            headers=headers,
        )
        if r_pe.status_code == 200:
            for item in r_pe.json():
                code = str(item.get("Code", "")).strip()
                if not re.fullmatch(r"[1-9]\d{3}", code):
                    continue
                records[code] = {
                    "stock_id": code,
                    "stock_name": str(item.get("Name", "")).strip(),
                    "market": "上市",
                    "pe": _safe_float(item.get("PEratio")),
                    "div_yield": _safe_float(item.get("DividendYield")),
                    "pb": _safe_float(item.get("PBratio")),
                    "close": None,
                    "trade_value": 0.0,
                }
            sources_ok.append("TWSE估值")
    except Exception:
        pass

    # 2. 證交所上市每日收盤與成交金額（衡量流動性）
    try:
        r_day = requests.get(
            "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL",
            timeout=10,
            headers=headers,
        )
        if r_day.status_code == 200:
            for item in r_day.json():
                code = str(item.get("Code", "")).strip()
                if not re.fullmatch(r"[1-9]\d{3}", code):
                    continue
                close_v = _safe_float(item.get("ClosingPrice"))
                val_v = _safe_float(item.get("TradeValue")) or 0.0
                if code not in records:
                    records[code] = {
                        "stock_id": code,
                        "stock_name": str(item.get("Name", "")).strip(),
                        "market": "上市",
                        "pe": None,
                        "div_yield": None,
                        "pb": None,
                        "close": close_v,
                        "trade_value": val_v,
                    }
                else:
                    records[code]["close"] = close_v
                    records[code]["trade_value"] = val_v
            sources_ok.append("TWSE行情")
    except Exception:
        pass

    # 3. 櫃買中心上櫃個股本益比、殖利率
    try:
        r_tpex_pe = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis",
            timeout=10,
            headers=headers,
        )
        if r_tpex_pe.status_code == 200:
            for item in r_tpex_pe.json():
                code = str(item.get("SecuritiesCompanyCode", "")).strip()
                if not re.fullmatch(r"[1-9]\d{3}", code):
                    continue
                records[code] = {
                    "stock_id": code,
                    "stock_name": str(item.get("CompanyName", "")).strip(),
                    "market": "上櫃",
                    "pe": _safe_float(item.get("PriceEarningRatio")),
                    "div_yield": _safe_float(item.get("YieldRatio")),
                    "pb": _safe_float(item.get("PriceBookRatio")),
                    "close": None,
                    "trade_value": 0.0,
                }
            sources_ok.append("TPEX估值")
    except Exception:
        pass

    # 4. 櫃買中心上櫃收盤與成交金額
    try:
        r_tpex_day = requests.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes",
            timeout=10,
            headers=headers,
        )
        if r_tpex_day.status_code == 200:
            for item in r_tpex_day.json():
                code = str(item.get("SecuritiesCompanyCode", "")).strip()
                if not re.fullmatch(r"[1-9]\d{3}", code):
                    continue
                close_v = _safe_float(item.get("Close"))
                val_v = _safe_float(item.get("TransactionAmount")) or 0.0
                if code in records:
                    records[code]["close"] = close_v
                    records[code]["trade_value"] = val_v
            sources_ok.append("TPEX行情")
    except Exception:
        pass

    if len(records) >= 150:
        df_snap = pd.DataFrame(list(records.values()))
        # 剔除極低價與低流動性冷門股
        df_snap = df_snap[
            df_snap["close"].isna() | (df_snap["close"] >= 12.0)
        ].copy()
        return df_snap, f"全市場即時快篩成功（{' / '.join(sources_ok)}，共 {len(df_snap)} 檔）"

    # 備援：內建 120 檔高流動性權值與主流成長股池
    fb_rows = [
        {
            "stock_id": sid,
            "stock_name": FALLBACK_STOCK_NAMES.get(sid, sid),
            "market": "核心池",
            "pe": None,
            "div_yield": None,
            "pb": None,
            "close": None,
            "trade_value": float(1000 - i) * 1e7,
        }
        for i, sid in enumerate(FALLBACK_MARKET_UNIVERSE)
    ]
    return pd.DataFrame(fb_rows), f"啟用內建高流動性核心池（{len(fb_rows)} 檔，證交所 API 暫時無法連線）"


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_news_sentiment_score(stock_id: str = "") -> Tuple[float, float]:
    """回傳 (消息面風險分 20~85, 消息面景氣正向分 15~85)"""
    query = "台股 OR 美股 OR 聯準會 OR 費半 OR AI資本支出"
    if stock_id:
        query += f" OR {stock_id}"
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            return 50.0, 50.0
        items = ET.fromstring(resp.content).findall(".//item")[:25]
        if not items:
            return 50.0, 50.0
        bear = sum(w for it in items for kw, w in BEARISH_KW.items() if kw in (it.findtext("title") or ""))
        bull = sum(w for it in items for kw, w in BULLISH_KW.items() if kw in (it.findtext("title") or ""))
        if bear + bull == 0:
            return 50.0, 50.0
        net_ratio = (bear - bull) / max(bear + bull, 8.0)
        risk_s = float(np.clip(50.0 + net_ratio * 35.0, 20.0, 85.0))
        bull_s = float(np.clip(50.0 - net_ratio * 35.0, 15.0, 85.0))
        return risk_s, bull_s
    except Exception:
        return 50.0, 50.0


def _fetch_yf(symbol: str, start: str, end: str) -> pd.DataFrame:
    try:
        df = yf.Ticker(symbol).history(start=start, end=end, auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return _dedup_sort_index(df)
    except Exception:
        return pd.DataFrame()


def _finmind_get(
    dataset: str,
    start: str,
    end: str,
    token: str,
    data_id: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    params = {"dataset": dataset, "start_date": start, "end_date": end}
    if data_id:
        params["data_id"] = data_id
    if token:
        params["token"] = token
    try:
        r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=10)
        if r.status_code == 200:
            j = r.json()
            if j.get("status") == 200 and j.get("data"):
                return pd.DataFrame(j["data"]), "OK"
            return pd.DataFrame(), str(j.get("msg", "無資料"))
        return pd.DataFrame(), f"HTTP {r.status_code}"
    except Exception as e:
        return pd.DataFrame(), str(e)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_shared_market_data(fetch_start: str, end: str, fm_start: str, token: str):
    """快取全市場共用總經指標（納指、費半、美債殖利率、台幣匯率、金價、油價、比特幣、VIX）與大盤籌碼"""
    twii = _fetch_yf("^TWII", fetch_start, end)
    macro_tickers = {
        "NDX": "^IXIC", "SOX": "^SOX", "TNX": "^TNX", "USDTWD": "TWD=X",
        "GOLD": "GC=F", "OIL": "CL=F", "BTC": "BTC-USD", "VIX": "^VIX",
    }
    macro_data: Dict[str, pd.DataFrame] = {}
    for k, sym in macro_tickers.items():
        d = _fetch_yf(sym, fetch_start, end)
        if k == "TNX" and not d.empty and "Close" in d and d["Close"].median() > 20:
            d["Close"] = d["Close"] / 10.0
        macro_data[k] = d

    frames, mkt_status = [], "OK"
    df_tm, st1 = _finmind_get("TaiwanStockTotalMarginPurchaseShortSale", fm_start, end, token)
    if st1 != "OK":
        mkt_status = st1
    if not df_tm.empty and "name" in df_tm and "TodayBalance" in df_tm:
        df_tm["date"] = pd.to_datetime(df_tm["date"])
        sub = df_tm[df_tm["name"] == "MarginPurchaseMoney"]
        if sub.empty:
            sub = df_tm[df_tm["name"] == "MarginPurchase"]
        if not sub.empty:
            s = sub.set_index("date")["TodayBalance"].apply(pd.to_numeric, errors="coerce")
            s = s[~s.index.duplicated(keep="last")].sort_index()
            frames.append(s.rename("mkt_margin_bal").to_frame())

    df_ti, st2 = _finmind_get("TaiwanStockTotalInstitutionalInvestors", fm_start, end, token)
    if st2 != "OK" and mkt_status == "OK":
        mkt_status = st2
    if not df_ti.empty and "name" in df_ti:
        df_ti["date"] = pd.to_datetime(df_ti["date"])
        df_ti["net_b"] = (
            pd.to_numeric(df_ti["buy"], errors="coerce").fillna(0)
            - pd.to_numeric(df_ti["sell"], errors="coerce").fillna(0)
        ) / 1e8
        piv = df_ti.pivot_table(index="date", columns="name", values="net_b", aggfunc="sum").fillna(0)
        if "Foreign_Investor" in piv:
            frames.append(_dedup_sort_index(piv[["Foreign_Investor"]].rename(columns={"Foreign_Investor": "mkt_foreign_net_b"})))

    mkt_chips = _dedup_sort_index(pd.concat(frames, axis=1)) if frames else pd.DataFrame()
    return twii, macro_data, mkt_chips, mkt_status


def fetch_static_and_forward_factors(
    clean_id: str,
    resolved_sym: str,
    latest_close: float,
    latest_dd_20d: float,
    macro_forward_score: int,
    macro_highlights: List[str],
    token: str,
) -> Tuple[StaticQualityReport, ForwardOutlookReport, str]:
    """擷取【靜態體質因子】與【未來前瞻因子】"""
    if "v12_fund_cache" not in st.session_state:
        st.session_state["v12_fund_cache"] = {}
    cache_key = f"{clean_id}_{bool(token)}_v120"
    cached = st.session_state["v12_fund_cache"].get(cache_key)

    pe = pb = roe = op_m = rev_g = div_y = None
    trailing_pe = forward_pe = target_mean = None
    analyst_cnt = None
    rev_accel = None
    yf_name = ""
    used_sources: List[str] = []

    if cached and (time.time() - cached["ts"] < 1800):
        raw = cached["raw"]
        pe, pb, roe, op_m, rev_g, div_y = raw["pe"], raw["pb"], raw["roe"], raw["op_m"], raw["rev_g"], raw["div_y"]
        trailing_pe, forward_pe, target_mean = raw["trailing_pe"], raw["forward_pe"], raw["target_mean"]
        analyst_cnt, rev_accel, yf_name, used_sources = raw["analyst_cnt"], raw["rev_accel"], raw["yf_name"], raw["used_sources"]
    else:
        try:
            info = yf.Ticker(resolved_sym).info or {}
            yf_name = info.get("shortName") or info.get("longName") or ""
            t_pe = _safe_float(info.get("trailingPE"))
            f_pe = _safe_float(info.get("forwardPE"))
            pb_raw = _safe_float(info.get("priceToBook"))
            roe_r = _safe_float(info.get("returnOnEquity"))
            op_r = _safe_float(info.get("operatingMargins"))
            rev_r = _safe_float(info.get("revenueGrowth"))
            div_r = _safe_float(info.get("dividendYield"))
            tgt_raw = _safe_float(info.get("targetMeanPrice"))
            cnt_raw = _safe_float(info.get("numberOfAnalystOpinions"))

            trailing_pe = round(t_pe, 1) if t_pe is not None else None
            forward_pe = round(f_pe, 1) if f_pe is not None else None
            pe = trailing_pe if trailing_pe is not None else forward_pe
            pb = round(pb_raw, 2) if pb_raw is not None else None
            roe = round(roe_r * 100, 1) if roe_r is not None else None
            op_m = round(op_r * 100, 1) if op_r is not None else None
            rev_g = round(rev_r * 100, 1) if rev_r is not None else None
            if div_r is not None and div_r > 0:
                div_y = round(div_r * 100 if div_r < 0.3 else div_r, 2)
            target_mean = round(tgt_raw, 1) if (tgt_raw is not None and tgt_raw > 0) else None
            analyst_cnt = int(cnt_raw) if (cnt_raw is not None and cnt_raw > 0) else None
            if any(v is not None for v in (pe, pb, roe, op_m, rev_g, forward_pe, target_mean)):
                used_sources.append("Yahoo")
        except Exception:
            pass

        today = datetime.date.today()
        end_str = (today + datetime.timedelta(days=1)).strftime("%Y-%m-%d")

        if pe is None or pb is None or div_y is None:
            per_start = (today - datetime.timedelta(days=20)).strftime("%Y-%m-%d")
            df_per, st_per = _finmind_get("TaiwanStockPER", per_start, end_str, token, data_id=clean_id)
            if st_per == "OK" and not df_per.empty:
                latest_per = df_per.sort_values("date").iloc[-1]
                fm_pe = _safe_float(latest_per.get("PER"))
                fm_pb = _safe_float(latest_per.get("PBR"))
                fm_dy = _safe_float(latest_per.get("dividend_yield"))
                if pe is None and fm_pe is not None and fm_pe > 0:
                    pe = round(fm_pe, 1)
                    if trailing_pe is None:
                        trailing_pe = pe
                if pb is None and fm_pb is not None and fm_pb > 0:
                    pb = round(fm_pb, 2)
                if div_y is None and fm_dy is not None and fm_dy > 0:
                    div_y = round(fm_dy, 2)
                if "FinMind" not in used_sources:
                    used_sources.append("FinMind")

        rev_start = (today - datetime.timedelta(days=500)).strftime("%Y-%m-%d")
        df_rev, st_rev = _finmind_get("TaiwanStockMonthRevenue", rev_start, end_str, token, data_id=clean_id)
        if st_rev == "OK" and not df_rev.empty and "revenue" in df_rev.columns:
            df_rev["revenue"] = pd.to_numeric(df_rev["revenue"], errors="coerce")
            df_rev = (
                df_rev.dropna(subset=["revenue", "revenue_year", "revenue_month"])
                .sort_values(["revenue_year", "revenue_month"])
                .drop_duplicates(subset=["revenue_year", "revenue_month"], keep="last")
            )
            if len(df_rev) >= 6:
                avg_3m = float(df_rev["revenue"].tail(3).mean())
                avg_12m = float(df_rev["revenue"].tail(12).mean())
                if avg_12m > 0:
                    rev_accel = round((avg_3m / avg_12m - 1.0) * 100.0, 1)
                    if "FinMind" not in used_sources:
                        used_sources.append("FinMind")
            if rev_g is None and not df_rev.empty:
                last_row = df_rev.iloc[-1]
                ly_match = df_rev[
                    (df_rev["revenue_year"] == int(last_row["revenue_year"]) - 1)
                    & (df_rev["revenue_month"] == int(last_row["revenue_month"]))
                ]
                if not ly_match.empty:
                    ly_rev = float(ly_match.iloc[-1]["revenue"])
                    cur_rev = float(last_row["revenue"])
                    if ly_rev > 0:
                        rev_g = round((cur_rev / ly_rev - 1.0) * 100.0, 1)
                        if "FinMind" not in used_sources:
                            used_sources.append("FinMind")

        if any(v is not None for v in (pe, pb, roe, op_m, rev_g, forward_pe, target_mean, rev_accel)):
            st.session_state["v12_fund_cache"][cache_key] = {
                "ts": time.time(),
                "raw": {
                    "pe": pe, "pb": pb, "roe": roe, "op_m": op_m, "rev_g": rev_g, "div_y": div_y,
                    "trailing_pe": trailing_pe, "forward_pe": forward_pe, "target_mean": target_mean,
                    "analyst_cnt": analyst_cnt, "rev_accel": rev_accel, "yf_name": yf_name,
                    "used_sources": used_sources,
                },
            }

    # 1. 靜態體質評分
    q_score = 52
    q_strengths: List[str] = []
    q_warns: List[str] = []
    if roe is not None:
        if roe >= 18.0:
            q_score += 15
            q_strengths.append(f"頂級股東報酬護城河 (ROE {roe}%)")
        elif roe >= 10.0:
            q_score += 8
            q_strengths.append(f"獲利體質穩健優良 (ROE {roe}%)")
        elif roe < 0:
            q_score -= 16
            q_warns.append(f"目前處於虧損狀態 (ROE {roe}%)")
    if op_m is not None:
        if op_m >= 18.0:
            q_score += 11
            q_strengths.append(f"本業高毛利定價權 (營益率 {op_m}%)")
        elif op_m >= 10.0:
            q_score += 5
        elif op_m < 3.0:
            q_score -= 10
            q_warns.append(f"本業獲利空間偏薄 (營益率 {op_m}%)")
    if rev_g is not None:
        if rev_g >= 20.0:
            q_score += 12
            q_strengths.append(f"歷史營收高速擴張 ({rev_g:+.1f}%)")
        elif rev_g >= 6.0:
            q_score += 5
        elif rev_g <= -10.0:
            q_score -= 12
            q_warns.append(f"歷史營收年增率衰退 ({rev_g:+.1f}%)")
    if pe is not None:
        if 0 < pe <= 16.0:
            q_score += 10
            q_strengths.append(f"估值具高度安全邊際 (PE {pe:.1f}x)")
        elif 16.0 < pe <= 24.0:
            q_score += 4
        elif pe >= 42.0:
            q_score -= 10
            q_warns.append(f"靜態本益比偏高，需靠高成長消化 (PE {pe:.1f}x)")
        elif pe < 0:
            q_score -= 10
            q_warns.append("本益比為負值（虧損）")
    if div_y is not None and div_y >= 4.2:
        q_score += 5
        q_strengths.append(f"高現金殖利率護體 ({div_y:.1f}%)")
    if pb is not None and pb >= 6.5:
        q_score -= 4
        q_warns.append(f"股價淨值比偏高 (PB {pb:.1f}x)")

    has_hist = any(v is not None for v in (pe, pb, roe, op_m, rev_g, div_y))
    if not has_hist:
        q_warns.append("暫無完整財報數據（可能為 ETF 或資料源限流）")

    q_score = int(np.clip(q_score, 10, 96))
    q_rating = (
        "S 頂級護城河" if q_score >= 82 else
        "A 體質優良" if q_score >= 68 else
        "B 中性標準" if q_score >= 52 else
        "C 體質偏弱" if q_score >= 38 else "D 體質警戒"
    )
    static_quality = StaticQualityReport(
        quality_score=q_score,
        rating=q_rating,
        pe=pe,
        pb=pb,
        roe_pct=roe,
        op_margin_pct=op_m,
        rev_growth_pct=rev_g,
        div_yield_pct=div_y,
        source_note=" + ".join(used_sources) if used_sources else "暫無資料",
        strengths=q_strengths if q_strengths else ["財務體質符合一般市場標準"],
        warnings=q_warns,
    )

    # 2. 未來前瞻評分
    stk_f_score = 48.0
    o_strengths: List[str] = []
    o_warns: List[str] = []
    implied_eps_g = None
    target_upside = None
    is_deep_pullback = pd.notna(latest_dd_20d) and latest_dd_20d <= -14.0
    strong_eps = strong_tgt = strong_rev = False

    if trailing_pe is not None and forward_pe is not None and trailing_pe > 0 and forward_pe > 0:
        implied_eps_g = round((trailing_pe / forward_pe - 1.0) * 100.0, 1)
        if implied_eps_g > 150.0:
            stk_f_score += 10.0
            strong_eps = True
            o_strengths.append(f"預估未來一年獲利爆發性成長 ({implied_eps_g:+.1f}%，Forward PE 降至 {forward_pe}x)")
        elif implied_eps_g >= 28.0:
            stk_f_score += 13.0
            strong_eps = True
            o_strengths.append(f"預估未來一年獲利高成長 ({implied_eps_g:+.1f}%，Forward PE 降至 {forward_pe}x)")
        elif implied_eps_g >= 12.0:
            stk_f_score += 7.0
            strong_eps = True
            o_strengths.append(f"預估未來獲利穩健擴張 ({implied_eps_g:+.1f}%)")
        elif implied_eps_g <= -10.0:
            stk_f_score -= 14.0
            o_warns.append(f"市場預估未來獲利恐衰退 ({implied_eps_g:+.1f}%，Forward PE 升至 {forward_pe}x)")
        elif implied_eps_g <= -3.0:
            stk_f_score -= 7.0
            o_warns.append(f"預估未來獲利微幅下修 ({implied_eps_g:+.1f}%)")

    if target_mean is not None and latest_close > 0:
        target_upside = round((target_mean / latest_close - 1.0) * 100.0, 1)
        cnt_txt = f"({analyst_cnt}家機構)" if analyst_cnt else ""
        if target_upside >= 12.0 and is_deep_pullback:
            o_warns.append(
                f"法人目標價 {target_mean:.1f} 元{cnt_txt} 顯示 {target_upside:+.1f}% 空間，"
                f"但近月回檔 {latest_dd_20d:.1f}%，留意目標價滯後下修"
            )
        elif target_upside >= 28.0:
            stk_f_score += 11.0
            strong_tgt = True
            o_strengths.append(f"法人共識目標價 {target_mean:.1f} 元{cnt_txt}，潛在上漲空間達 {target_upside:+.1f}%")
        elif target_upside >= 15.0:
            stk_f_score += 6.0
            strong_tgt = True
            o_strengths.append(f"法人目標價 {target_mean:.1f} 元{cnt_txt}，具 {target_upside:+.1f}% 空間")
        elif target_upside <= -8.0:
            stk_f_score -= 12.0
            o_warns.append(f"現價已超越法人共識目標價 {target_mean:.1f} 元 ({target_upside:+.1f}%)")

    if rev_accel is not None:
        if rev_accel >= 18.0:
            stk_f_score += 14.0
            strong_rev = True
            o_strengths.append(f"近 3 月營收動能強勁加速 (較年均 {rev_accel:+.1f}%)")
        elif rev_accel >= 8.0:
            stk_f_score += 8.0
            strong_rev = True
            o_strengths.append(f"近 3 月營收溫和增溫 (較年均 {rev_accel:+.1f}%)")
        elif rev_accel <= -10.0:
            stk_f_score -= 13.0
            o_warns.append(f"近 3 月營收動能明顯鈍化 (較年均 {rev_accel:+.1f}%)")

    if strong_eps and strong_tgt and strong_rev:
        stk_f_score += 6.0
        o_strengths.append("未來獲利預估、法人目標與營收加速三因子多頭共振")

    has_outlook = any(v is not None for v in (implied_eps_g, target_upside, rev_accel))
    if not has_outlook:
        stk_f_score = 50.0
        o_warns.append("缺乏外資前瞻預估與月營收序列，個股前瞻採中性 50 分基準")

    stk_f_int = int(np.clip(round(stk_f_score), 10, 96))
    combined_outlook = int(np.clip(round(stk_f_int * 0.70 + macro_forward_score * 0.30), 10, 96))

    o_rating = (
        "強勁看多" if combined_outlook >= 78 else
        "正向擴張" if combined_outlook >= 64 else
        "中性觀望" if combined_outlook >= 48 else "前瞻轉弱"
    )
    forward_outlook = ForwardOutlookReport(
        outlook_score=combined_outlook,
        stock_forward_score=stk_f_int,
        macro_forward_score=macro_forward_score,
        rating=o_rating,
        trailing_pe=trailing_pe,
        forward_pe=forward_pe,
        implied_eps_growth_pct=implied_eps_g,
        target_mean_price=target_mean,
        target_upside_pct=target_upside,
        analyst_count=analyst_cnt,
        rev_accel_pct=rev_accel,
        macro_highlights=macro_highlights,
        strengths=o_strengths if o_strengths else ["前瞻動能與總經領先指標維持中性水準"],
        warnings=o_warns,
    )
    return static_quality, forward_outlook, yf_name


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_single_stock_price_and_chips(stock_id: str, fetch_start: str, end: str, fm_start: str, token: str):
    clean_id = str(stock_id).strip().upper().replace(".TW", "").replace(".TWO", "")
    stk, resolved_sym = pd.DataFrame(), clean_id
    for suffix in [".TW", ".TWO"]:
        sym = f"{clean_id}{suffix}"
        df = _fetch_yf(sym, fetch_start, end)
        if not df.empty and len(df) > 10:
            stk, resolved_sym = df, sym
            break

    frames, stk_status = [], "OK"
    df_m, st1 = _finmind_get("TaiwanStockMarginPurchaseShortSale", fm_start, end, token, data_id=clean_id)
    if st1 != "OK":
        stk_status = st1
    if not df_m.empty:
        df_m["date"] = pd.to_datetime(df_m["date"])
        df_m = df_m.set_index("date")
        df_m = df_m[~df_m.index.duplicated(keep="last")].sort_index()
        m_out = pd.DataFrame(index=df_m.index)
        m_out["margin_bal"] = pd.to_numeric(df_m.get("MarginPurchaseTodayBalance"), errors="coerce")
        m_out["short_bal"] = pd.to_numeric(df_m.get("ShortSaleTodayBalance"), errors="coerce").fillna(0)
        m_limit = pd.to_numeric(df_m.get("MarginPurchaseLimit"), errors="coerce")
        m_out["margin_util_pct"] = np.where(m_limit > 0, (m_out["margin_bal"] / m_limit) * 100.0, np.nan)
        m_out["short_margin_ratio"] = np.where(
            m_out["margin_bal"] > 0, (m_out["short_bal"] / m_out["margin_bal"]) * 100.0, 0.0
        )
        frames.append(m_out)

    df_i, st2 = _finmind_get("TaiwanStockInstitutionalInvestorsBuySell", fm_start, end, token, data_id=clean_id)
    if st2 != "OK" and stk_status == "OK":
        stk_status = st2
    if not df_i.empty:
        df_i["date"] = pd.to_datetime(df_i["date"])
        df_i["net"] = (
            pd.to_numeric(df_i["buy"], errors="coerce").fillna(0)
            - pd.to_numeric(df_i["sell"], errors="coerce").fillna(0)
        )
        piv = df_i.pivot_table(index="date", columns="name", values="net", aggfunc="sum").fillna(0)
        piv = _dedup_sort_index(piv)
        i_out = pd.DataFrame(index=piv.index)
        i_out["foreign_net"] = piv["Foreign_Investor"] if "Foreign_Investor" in piv else 0.0
        i_out["trust_net"] = piv["Investment_Trust"] if "Investment_Trust" in piv else 0.0
        i_out["smart_money_net"] = i_out["foreign_net"] + i_out["trust_net"]
        frames.append(i_out)

    stk_chips = _dedup_sort_index(pd.concat(frames, axis=1)) if frames else pd.DataFrame()
    return stk, resolved_sym, clean_id, stk_chips, stk_status


# =========================================================
# v12.0 核心量化選股與體質分析引擎（風控佔 20%）
# =========================================================
class QuantStockSelectionEngine:
    US_SHIFT_KEYS = {"SOX", "NDX", "TNX", "GOLD", "OIL", "VIX"}

    def __init__(self, config: Optional[ModelConfig] = None):
        self.cfg = config or ModelConfig()
        self.w = self.cfg.weights
        self.mri_weights = np.arange(1, self.cfg.window_days + 1, dtype=float)
        self.chip_weights = np.arange(1, self.cfg.chip_smooth_days + 1, dtype=float)

    def evaluate_macro_forward_and_risk(
        self,
        row: pd.Series,
        news_risk_score: float = 50.0,
        news_bull_score: float = 50.0,
    ) -> Tuple[float, int, List[str]]:
        highlights: List[str] = []

        # 1) 美股科技領先指標（費半 SOX & 納斯達克 NDX）
        s_us_risk, s_us_fwd = 45.0, 50.0
        sox_5d, sox_10d = row.get("sox_5d_pct", np.nan), row.get("sox_10d_pct", np.nan)
        ndx_10d = row.get("ndx_10d_pct", np.nan)
        if pd.notna(sox_10d):
            if sox_10d >= 5.0 and (pd.isna(ndx_10d) or ndx_10d >= 2.0):
                s_us_risk -= 20
                s_us_fwd += 24
                highlights.append(f"費半領漲 ({sox_10d:+.1f}%/10日)，半導體景氣預期強勁")
            elif sox_10d >= 2.0:
                s_us_risk -= 8
                s_us_fwd += 12
                highlights.append(f"費半維持多頭 ({sox_10d:+.1f}%/10日)，有利台股電子股")
            elif sox_10d <= -8.0 or (pd.notna(sox_5d) and sox_5d <= -5.5):
                s_us_risk += 36
                s_us_fwd -= 25
                highlights.append(f"費半大幅回檔 ({sox_10d:+.1f}%/10日)，科技需求預期轉弱")
            elif sox_10d <= -4.0:
                s_us_risk += 20
                s_us_fwd -= 14
        if pd.notna(ndx_10d):
            if ndx_10d >= 3.0:
                s_us_risk -= 8
                s_us_fwd += 10
            elif ndx_10d <= -4.5:
                s_us_risk += 16
                s_us_fwd -= 12

        # 2) 美債殖利率 (TNX) 與台幣匯率 (USDTWD)
        s_rf_risk, s_rf_fwd = 42.0, 50.0
        tnx, tnx_20d = row.get("tnx_close", np.nan), row.get("tnx_20d_chg", np.nan)
        twd_10d = row.get("usdtwd_10d_pct", np.nan)
        if pd.notna(tnx):
            if tnx >= 4.95:
                s_rf_risk += 34
                s_rf_fwd -= 20
                highlights.append(f"10年美債殖利率偏高 ({tnx:.2f}%)，壓抑成長股估值")
            elif tnx >= 4.65:
                s_rf_risk += 16
                s_rf_fwd -= 8
            elif tnx <= 4.10:
                s_rf_risk -= 14
                s_rf_fwd += 14
                highlights.append(f"美債殖利率回落 ({tnx:.2f}%)，資金環境寬鬆有利估值擴張")
            if pd.notna(tnx_20d) and tnx_20d >= 0.30:
                s_rf_risk += 16
                s_rf_fwd -= 10
        if pd.notna(twd_10d):
            if twd_10d <= -0.8:
                s_rf_risk -= 12
                s_rf_fwd += 12
                highlights.append(f"新台幣走升 ({twd_10d:+.2f}%)，國際資金匯入台股")
            elif twd_10d >= 1.0:
                s_rf_risk += 15
                s_rf_fwd -= 10

        # 3) 台股大盤籌碼結構
        s_tw_risk = 42.0
        f_5d, f_10d = row.get("mkt_foreign_5d_b", np.nan), row.get("mkt_foreign_10d_b", np.nan)
        m_rank = row.get("mkt_margin_rank_60d", np.nan)
        if pd.notna(f_10d):
            if f_10d >= 400 or (pd.notna(f_5d) and f_5d >= 450):
                s_tw_risk -= 18
                s_rf_fwd += 8
            elif f_10d <= -800:
                s_tw_risk += 22
            elif f_10d <= -300:
                s_tw_risk += 12
        if pd.notna(m_rank) and m_rank >= 0.88:
            s_tw_risk += 16
        if row.get("twii_below_ma240", 0) == 1:
            s_tw_risk += 18
        elif row.get("twii_below_ma60", 0) == 1:
            s_tw_risk += 10

        # 4) 原物料：原油與黃金
        s_cmd_risk, s_cmd_fwd = 45.0, 50.0
        oil_10d, oil_c = row.get("oil_10d_pct", np.nan), row.get("oil_close", np.nan)
        gold_10d = row.get("gold_10d_pct", np.nan)
        if pd.notna(oil_10d):
            if oil_10d >= 10.0 or (pd.notna(oil_c) and oil_c >= 92.0):
                s_cmd_risk += 26
                s_cmd_fwd -= 16
                highlights.append(f"油價急漲 ({oil_10d:+.1f}%/10日)，須防範再通膨壓力")
            elif -8.0 <= oil_10d <= -2.0:
                s_cmd_risk -= 10
                s_cmd_fwd += 8
        if pd.notna(gold_10d):
            if gold_10d >= 5.0:
                s_cmd_risk += 16
                s_cmd_fwd -= 10
                highlights.append(f"金價強漲 ({gold_10d:+.1f}%/10日)，市場避險需求升溫")
            elif gold_10d <= -3.0:
                s_cmd_risk -= 6
                s_cmd_fwd += 5

        # 5) 比特幣流動性風向球
        s_btc_risk, s_btc_fwd = 45.0, 50.0
        btc_10d = row.get("btc_10d_pct", np.nan)
        if pd.notna(btc_10d):
            if btc_10d >= 8.0:
                s_btc_risk -= 18
                s_btc_fwd += 18
                highlights.append(f"比特幣強勢 ({btc_10d:+.1f}%/10日)，全球風險偏好與流動性充沛")
            elif btc_10d >= 3.0:
                s_btc_risk -= 8
                s_btc_fwd += 8
            elif btc_10d <= -12.0:
                s_btc_risk += 32
                s_btc_fwd -= 20
                highlights.append(f"比特幣重挫 ({btc_10d:+.1f}%/10日)，全球投機流動性收縮")
            elif btc_10d <= -6.0:
                s_btc_risk += 16
                s_btc_fwd -= 10

        # 6) VIX 恐慌指數與新聞情緒
        s_vix_risk, s_vix_fwd = 42.0, 50.0
        vix, vix_5d = row.get("vix_close", np.nan), row.get("vix_5d_pct", np.nan)
        if pd.notna(vix):
            if vix >= 26.0:
                s_vix_risk += 40
                s_vix_fwd -= 22
                highlights.append(f"VIX 飆升至 {vix:.1f}，短線市場恐慌波動劇烈")
            elif vix >= 20.0 or (vix >= 16.5 and pd.notna(vix_5d) and vix_5d >= 15.0):
                s_vix_risk += 20
                s_vix_fwd -= 10
            elif vix <= 14.5:
                s_vix_risk -= 14
                s_vix_fwd += 12
                highlights.append(f"VIX 處於低檔 ({vix:.1f})，多頭趨勢穩定延續")

        s_sent_risk = np.clip(s_vix_risk, 10, 100) * 0.65 + news_risk_score * 0.35
        s_sent_fwd = np.clip(s_vix_fwd, 15, 90) * 0.65 + news_bull_score * 0.35

        mri_risk_snap = (
            np.clip(s_us_risk, 5, 100) * self.w.w_us_tech
            + np.clip(s_rf_risk, 5, 100) * self.w.w_rates_fx
            + np.clip(s_tw_risk, 5, 100) * self.w.w_tw_market
            + np.clip(s_cmd_risk, 10, 100) * self.w.w_commodities
            + np.clip(s_btc_risk, 10, 100) * self.w.w_btc_liquidity
            + s_sent_risk * self.w.w_vix_news
        )

        macro_fwd = (
            np.clip(s_us_fwd, 15, 92) * 0.32
            + np.clip(s_rf_fwd, 15, 92) * 0.22
            + np.clip(s_cmd_fwd, 15, 92) * 0.14
            + np.clip(s_btc_fwd, 15, 92) * 0.14
            + s_sent_fwd * 0.18
        )

        if not highlights:
            highlights.append("美股科技、美債殖利率與原物料總經指標整體呈現中性平穩")

        return float(np.clip(mri_risk_snap, 0.0, 100.0)), int(np.clip(round(macro_fwd), 15, 92)), highlights

    @staticmethod
    def score_stock_chips_risk(row: pd.Series) -> float:
        sm_5d, sm_10d = row.get("smart_5d_vol_ratio", np.nan), row.get("smart_10d_vol_ratio", np.nan)
        sm_prev5d = row.get("smart_prev5d_vol_ratio", np.nan)
        stk_m5, stk_m10 = row.get("margin_5d_chg_pct", np.nan), row.get("margin_10d_chg_pct", np.nan)

        if pd.isna(sm_5d) and pd.isna(stk_m5):
            cmf, dd_20 = row.get("stk_cmf_10", 0.0), row.get("stk_dd_20d", 0.0)
            score = 48.0
            if pd.notna(cmf):
                score += float(np.clip(-cmf * 75.0, -25.0, 30.0))
            if pd.notna(dd_20) and dd_20 <= -10.0:
                score += min(abs(dd_20 + 10.0) * 1.2, 16.0)
            return float(np.clip(score, 12.0, 92.0))

        score = 45.0
        m_util, sm_ratio = row.get("margin_util_pct", np.nan), row.get("short_margin_ratio", 0.0)
        trust_sell, trust_buy = row.get("trust_consec_sell", 0), row.get("trust_consec_buy", 0)
        trust_prev15 = row.get("trust_prev15_net", 0.0)

        if pd.notna(sm_5d):
            score += float(np.clip(-sm_5d * 2.1, -22.0, 26.0))
        if pd.notna(sm_5d) and pd.notna(sm_prev5d):
            if sm_prev5d <= -2.0 and sm_5d > 0.5:
                score -= 6.0
            elif sm_prev5d >= 2.0 and sm_5d < -1.5:
                score += 6.0

        if trust_sell >= 3 and trust_prev15 > 0:
            score += 14
        elif trust_sell >= 3:
            score += 8
        elif trust_buy >= 3:
            score -= 12
        if pd.notna(stk_m10) and pd.notna(sm_10d) and stk_m10 >= 4.0 and sm_10d <= -2.0:
            score += float(np.clip(stk_m10 * 1.2, 6.0, 16.0))
        if pd.notna(stk_m5) and stk_m5 <= -5.0:
            if pd.notna(sm_5d) and sm_5d < -1.0:
                score += 12
            elif pd.notna(sm_5d) and sm_5d >= 2.5:
                score -= 14
        if pd.notna(m_util) and m_util >= 45.0 and pd.notna(sm_5d) and sm_5d < 0:
            score += 8
        if pd.notna(sm_ratio) and sm_ratio >= 18.0:
            score -= 8
        return float(np.clip(score, 8.0, 98.0))

    @staticmethod
    def compute_dynamic_momentum(
        df: pd.DataFrame,
        pain_df: pd.DataFrame,
        downside_df: pd.DataFrame,
    ) -> DynamicMomentumReport:
        last = df.iloc[-1]
        p_last = pain_df.iloc[-1] if not pain_df.empty else pd.Series()
        d_last = downside_df.iloc[-1] if not downside_df.empty else pd.Series()

        score = 48.0
        signals: List[str] = []

        rs_vs_ma20 = _safe_float(last.get("rs_vs_ma20_pct"))
        rs_new_high = bool(last.get("rs_new_high_60d", 0) == 1)
        if rs_new_high:
            score += 15.0
            signals.append("相對大盤強弱 (RS) 創近 60 日新高，主流資金高度集中")
        elif rs_vs_ma20 is not None:
            if rs_vs_ma20 >= 2.5:
                score += 10.0
                signals.append(f"相對大盤強勢領跑（RS 領先月均 {rs_vs_ma20:+.1f}%）")
            elif rs_vs_ma20 <= -3.5:
                score -= 11.0
                signals.append(f"相對大盤明顯弱勢（RS 低於月均 {rs_vs_ma20:+.1f}%）")
            elif rs_vs_ma20 < -1.0:
                score -= 5.0

        sq_ratio = _safe_float(last.get("vol_squeeze_ratio"))
        min_sq_5d = _safe_float(last.get("min_sq_5d"))
        vol_ratio = _safe_float(last.get("stk_vol_ratio_20"))
        close_p = _safe_float(last.get("known_stk_close")) or 0.0
        vwap_20 = _safe_float(last.get("stk_vwap_20")) or close_p
        ret_10d = _safe_float(last.get("stk_ret_10d")) or 0.0
        sm_5d = _safe_float(last.get("smart_5d_vol_ratio"))
        sm_prev5d = _safe_float(last.get("smart_prev5d_vol_ratio"))
        cmf_10 = _safe_float(last.get("stk_cmf_10")) or 0.0
        trust_buy_streak = int(last.get("trust_consec_buy", 0)) if pd.notna(last.get("trust_consec_buy")) else 0
        trust_5d_lots = _safe_float(last.get("trust_5d_net_lots"))

        is_squeeze_breakout = False
        has_buyer_support = (sm_5d is not None and sm_5d > 0.0) or (sm_5d is None and cmf_10 >= 0.05)

        if (
            min_sq_5d is not None and min_sq_5d <= 0.85
            and close_p > vwap_20
            and vol_ratio is not None and vol_ratio >= 1.25
            and has_buyer_support
        ):
            is_squeeze_breakout = True
            score += 15.0
            signals.append(f"波動率壓縮後帶量突破（量比 {vol_ratio:.1f}x，主力發動攻勢）")
        elif sq_ratio is not None and sq_ratio <= 0.80 and close_p >= vwap_20 * 0.99:
            score += 8.0
            signals.append(f"波動率高度壓縮蓄勢（ATR壓縮比 {sq_ratio:.2f}，等待放量表態）")
        elif vol_ratio is not None and vol_ratio < 0.65 and abs(ret_10d) < 2.5:
            score -= 8.0
            signals.append("近期量縮橫盤整理，短線缺乏資金動能")

        is_stealth_accum = False
        if sm_5d is not None:
            if sm_5d >= 3.0 and -3.5 <= ret_10d <= 6.5:
                is_stealth_accum = True
                score += 14.0
                signals.append(f"法人低檔溫和吸納（5日買超佔量 {sm_5d:+.1f}%，尚未過度追價）")
            elif sm_5d >= 4.0 and ret_10d > 6.5:
                score += 9.0
                signals.append(f"法人順勢推升動能（5日買超佔量 {sm_5d:+.1f}%）")
            elif sm_prev5d is not None and sm_prev5d <= -2.0 and sm_5d > 0.5:
                score += 10.0
                signals.append("法人籌碼由賣轉買（正向轉折訊號）")
            elif sm_5d <= -3.0:
                score -= 11.0
                signals.append(f"法人近 5 日呈現連續調節（佔量 {sm_5d:+.1f}%）")
        else:
            if cmf_10 >= 0.14:
                score += 10.0
                signals.append("價量資金流向 (CMF) 呈現主動淨流入")
            elif cmf_10 <= -0.14:
                score -= 10.0
                signals.append("價量資金流向 (CMF) 呈現資金流出")

        if trust_buy_streak >= 3:
            score += 4.0
            signals.append(f"投信連續買超 {trust_buy_streak} 天（本土機構主動布局）")

        pain_status = str(p_last.get("pain_status", "籌碼中性"))
        p_vs_v = _safe_float(p_last.get("price_vs_vwap_pct"))
        m_chg = _safe_float(p_last.get("margin_chg_20d_pct"))
        if pain_status == "籌碼乾淨浮額少":
            score += 6.0
            pain_note = f"近20日融資減少 {_fmt_num(m_chg, '%', signed=True)} 且站穩20日均價 ({_fmt_num(p_vs_v, '%', signed=True)})"
            signals.append("融資瘦身且站穩 20 日均價，籌碼結構乾淨")
        elif pain_status == "籌碼擁擠預警":
            score -= 8.0
            pain_note = f"近20日融資增 {_fmt_num(m_chg, '%', signed=True)} 且低於20日均價 {_fmt_num(p_vs_v, '%')}，上方套牢重"
        else:
            pain_note = f"現價距20日均價 {_fmt_num(p_vs_v, '%', signed=True)}，近20日融資變動 {_fmt_num(m_chg, '%', signed=True)}"

        down_badge = bool(int(d_last.get("has_badge", 0)) == 1)
        down_cnt = int(d_last.get("down_days_count", 0))
        if down_badge:
            score += 6.0
            avg_s = _safe_float(d_last.get("avg_stock_ret_pct"))
            avg_m = _safe_float(d_last.get("avg_twii_ret_pct"))
            down_note = f"近60日大盤大跌 {down_cnt} 天（均跌 {_fmt_num(avg_m, '%')}），本股逆勢均表現 {_fmt_num(avg_s, '%', signed=True)}"
            signals.append("具備逆風抗跌護盤屬性，大盤震盪時表現強韌")
        else:
            down_note = f"近60日大盤單日跌逾1%共 {down_cnt} 天，隨勢波動"

        dyn_int = int(np.clip(round(score), 10, 96))
        dyn_rating = (
            "強力發動" if dyn_int >= 76 else
            "動能偏多" if dyn_int >= 62 else
            "蓄勢整理" if dyn_int >= 48 else "動能轉弱"
        )
        if not signals:
            signals.append("目前價量動能與法人籌碼處於常態中性區間")

        return DynamicMomentumReport(
            dynamic_score=dyn_int,
            rating=dyn_rating,
            rs_vs_ma20_pct=round(rs_vs_ma20, 2) if rs_vs_ma20 is not None else None,
            rs_new_high_60d=rs_new_high,
            vol_squeeze_ratio=round(sq_ratio, 2) if sq_ratio is not None else None,
            is_squeeze_breakout=is_squeeze_breakout,
            stealth_accum_pct=round(sm_5d, 1) if sm_5d is not None else None,
            is_stealth_accum=is_stealth_accum,
            trust_consec_buy=trust_buy_streak,
            trust_5d_net_lots=round(trust_5d_lots, 0) if trust_5d_lots is not None else None,
            rolling_beta_60d=float(last.get("rolling_beta_60d", 1.0)),
            pain_status=pain_status,
            pain_note=pain_note,
            downside_has_badge=down_badge,
            downside_note=down_note,
            signals=signals,
        )

    @staticmethod
    def _calc_trade_levels(
        total_score: int,
        sri_risk: int,
        row: pd.Series,
    ) -> Tuple[float, float, float, float]:
        close_p = float(row["known_stk_close"])
        high_15 = _safe_float(row.get("stk_high_15d")) or close_p
        atr = _safe_float(row.get("stk_atr_14")) or (close_p * 0.025)
        vwap_20 = _safe_float(row.get("stk_vwap_20")) or close_p
        if atr <= 0:
            atr = close_p * 0.025
        eff_atr = min(atr, close_p * 0.065)

        anchor = min(close_p, max(vwap_20, close_p - 1.1 * eff_atr))
        entry_low = round_tw_tick(max(anchor - 0.35 * eff_atr, close_p * 0.94))
        entry_high = round_tw_tick(min(close_p * 1.005, max(entry_low * 1.01, close_p)))
        if entry_low >= entry_high:
            entry_low = round_tw_tick(entry_high * 0.985)

        score_mult = 3.1 if total_score >= 75 else (2.4 if total_score >= 62 else (1.8 if total_score >= 50 else 1.2))
        raw_target = np.clip(close_p + score_mult * eff_atr, close_p * 1.05, close_p * 1.28)
        target_p = round_tw_tick(float(raw_target))
        if target_p <= close_p:
            target_p = round_tw_tick(close_p * 1.04)

        stop_mult = 1.25 if sri_risk >= 65 else (1.60 if sri_risk >= 48 else 2.00)
        raw_stop = np.clip(min(close_p - stop_mult * eff_atr, high_15 - 2.3 * eff_atr), close_p * 0.88, close_p * 0.965)
        stop_p = round_tw_tick(float(raw_stop))
        if stop_p >= close_p:
            stop_p = round_tw_tick(close_p * 0.96)

        return entry_low, entry_high, target_p, stop_p

    @staticmethod
    def compute_ten_day_metrics(
        work_df: pd.DataFrame,
        hist_df: pd.DataFrame,
    ) -> TenDayWindowMetrics:
        """
        聚合前 10 個交易日整體數據與籌碼（去除單日雜訊）：
        - 價格與風控穩健度：10日報酬、10日均選股分、10日均SRI風險、10日站穩20日均價天數
        - 10日整體籌碼：10日土洋法人買超佔量比、10日投信淨買超張數與買超天數、10日融資變動、10日CMF資金流
        """
        tail_w = work_df.tail(10)
        tail_h = hist_df.tail(10)
        last_w = work_df.iloc[-1]

        ret_10d = _safe_float(last_w.get("stk_ret_10d"))
        avg_sel_10d = round(float(tail_h["select_score"].mean()), 1) if not tail_h.empty else 50.0
        avg_sri_10d = round(float(tail_h["sri_risk"].mean()), 1) if not tail_h.empty else 50.0

        valid_vwap = tail_h["close"].notna() & tail_h["vwap_20"].notna()
        above_vwap_days = int((tail_h.loc[valid_vwap, "close"] >= tail_h.loc[valid_vwap, "vwap_20"]).sum()) if valid_vwap.any() else 0
        obs_days = max(int(valid_vwap.sum()), 1)

        sm_10d = _safe_float(last_w.get("smart_10d_vol_ratio"))
        tr_10d_lots = _safe_float(last_w.get("trust_10d_net_lots"))
        tr_10d_buy_days = int(last_w.get("trust_10d_buy_days", 0)) if pd.notna(last_w.get("trust_10d_buy_days")) else 0
        m_10d = _safe_float(last_w.get("margin_10d_chg_pct"))
        cmf_10 = _safe_float(last_w.get("stk_cmf_10"))

        # (A) 近 10 日籌碼健康分 (0~100)
        c_score = 50.0
        if sm_10d is not None:
            c_score += float(np.clip(sm_10d * 2.6, -24.0, 26.0))
            if tr_10d_buy_days >= 6:
                c_score += 12.0
            elif tr_10d_buy_days >= 4:
                c_score += 7.0
            elif tr_10d_buy_days == 0 and tr_10d_lots is not None and tr_10d_lots < -200:
                c_score -= 9.0
            if tr_10d_lots is not None and tr_10d_lots >= 500:
                c_score += 6.0
            if m_10d is not None:
                if m_10d <= -3.0 and sm_10d >= 0.0:
                    c_score += 8.0   # 融資減肥且法人偏買
                elif m_10d >= 6.0 and sm_10d <= -1.5:
                    c_score -= 13.0  # 融資暴增接刀、法人倒貨
                elif m_10d >= 10.0:
                    c_score -= 6.0
        else:
            # 無 FinMind 法人籌碼時改用 10 日 CMF 資金流與量能穩健度代理
            if cmf_10 is not None:
                c_score += float(np.clip(cmf_10 * 95.0, -25.0, 28.0))
            if above_vwap_days >= 7:
                c_score += 8.0
            elif above_vwap_days <= 2:
                c_score -= 8.0

        chip_10d_int = int(np.clip(round(c_score), 10, 96))

        # (B) 近 10 日整體趨勢與穩健度分 (0~100)
        safety_10d = float(np.clip(100.0 - avg_sri_10d, 10.0, 95.0))
        vwap_ratio_score = (above_vwap_days / obs_days) * 100.0
        # 價值佈局偏好溫和上行或穩健盤整（-3% ~ +12%），避免近10日暴漲過熱（>18%）或急殺破底（<-10%）
        if ret_10d is None:
            ret_stab_score = 55.0
        elif 0.0 <= ret_10d <= 10.0:
            ret_stab_score = 84.0
        elif -4.0 <= ret_10d < 0.0:
            ret_stab_score = 72.0
        elif 10.0 < ret_10d <= 18.0:
            ret_stab_score = 68.0
        elif ret_10d > 18.0:
            ret_stab_score = 52.0  # 短線急漲乖離大，價值佈局不追高
        elif -10.0 <= ret_10d < -4.0:
            ret_stab_score = 48.0
        else:
            ret_stab_score = 30.0

        trend_10d_raw = (
            avg_sel_10d * 0.40
            + safety_10d * 0.25
            + vwap_ratio_score * 0.20
            + ret_stab_score * 0.15
        )
        trend_10d_int = int(np.clip(round(trend_10d_raw), 10, 96))

        parts = [f"近10日 {above_vwap_days}/{obs_days} 天站穩20日均價（10日漲跌 {_fmt_num(ret_10d, '%', signed=True)}）"]
        if sm_10d is not None:
            parts.append(f"10日土洋佔量 {sm_10d:+.1f}%")
            if tr_10d_buy_days >= 1:
                parts.append(f"投信買超 {tr_10d_buy_days} 天（淨 {tr_10d_lots:+.0f} 張）" if tr_10d_lots is not None else f"投信買超 {tr_10d_buy_days} 天")
        elif cmf_10 is not None:
            parts.append(f"10日資金流 CMF {cmf_10:+.2f}")
        if m_10d is not None:
            parts.append(f"10日融資 {m_10d:+.1f}%")

        return TenDayWindowMetrics(
            ret_10d_pct=round(ret_10d, 2) if ret_10d is not None else None,
            avg_select_score_10d=avg_sel_10d,
            avg_sri_risk_10d=avg_sri_10d,
            above_vwap_days_10d=above_vwap_days,
            smart_10d_vol_ratio=round(sm_10d, 1) if sm_10d is not None else None,
            trust_10d_net_lots=round(tr_10d_lots, 0) if tr_10d_lots is not None else None,
            trust_10d_buy_days=tr_10d_buy_days,
            margin_10d_chg_pct=round(m_10d, 1) if m_10d is not None else None,
            cmf_10d=round(cmf_10, 2) if cmf_10 is not None else None,
            chip_10d_score=chip_10d_int,
            trend_10d_score=trend_10d_int,
            summary_note="；".join(parts),
        )

    @staticmethod
    def generate_tailored_brief_advice(
        close_p: float,
        entry_low: float,
        entry_high: float,
        target_p: float,
        stop_p: float,
        q: StaticQualityReport,
        d: DynamicMomentumReport,
        f: ForwardOutlookReport,
        r: RiskControlReport,
        td: TenDayWindowMetrics,
    ) -> BriefDiagnosisAdvice:
        """
        情境劇本式簡短建議引擎：
        不套固定分數模板，而是依該股「靜態體質 × 未來前瞻 × 10日籌碼 × 價量位置 × 總經風險」
        的真實結構矛盾與主導驅動力，產出 12 種差異化實戰劇本建議。
        """
        # 1) 自動挑出該股最具代表性的【最大優勢】（具體數據）
        edge_candidates: List[Tuple[float, str]] = []
        if q.roe_pct is not None and q.roe_pct >= 14.0:
            edge_candidates.append((q.roe_pct * 1.3, f"高資本效率（ROE {q.roe_pct}%）"))
        if q.op_margin_pct is not None and q.op_margin_pct >= 15.0:
            edge_candidates.append((q.op_margin_pct * 1.1, f"本業護城河深厚（營益率 {q.op_margin_pct}%）"))
        if f.implied_eps_growth_pct is not None and f.implied_eps_growth_pct >= 18.0:
            edge_candidates.append((min(f.implied_eps_growth_pct, 80.0) * 0.9, f"未來一年獲利預期強增 {f.implied_eps_growth_pct:+.1f}%"))
        if f.rev_accel_pct is not None and f.rev_accel_pct >= 10.0:
            edge_candidates.append((f.rev_accel_pct * 1.4, f"近 3 月營收較年均加速 {f.rev_accel_pct:+.1f}%"))
        if td.smart_10d_vol_ratio is not None and td.smart_10d_vol_ratio >= 3.0:
            edge_candidates.append((td.smart_10d_vol_ratio * 4.0, f"近 10 日法人積極吸納（買超佔量 {td.smart_10d_vol_ratio:+.1f}%）"))
        if td.trust_10d_buy_days >= 5:
            edge_candidates.append((td.trust_10d_buy_days * 4.5, f"近 10 日投信買超達 {td.trust_10d_buy_days} 天"))
        if q.div_yield_pct is not None and q.div_yield_pct >= 4.2:
            edge_candidates.append((q.div_yield_pct * 5.0, f"高殖利率下檔緩衝（{q.div_yield_pct:.1f}%）"))
        if q.pe is not None and 0 < q.pe <= 15.0:
            edge_candidates.append(((20.0 - q.pe) * 3.0, f"估值偏低具安全邊際（PE {q.pe:.1f}x）"))
        if d.rs_new_high_60d:
            edge_candidates.append((32.0, "相對大盤強弱 (RS) 創 60 日新高"))
        if d.downside_has_badge:
            edge_candidates.append((26.0, "具備大盤重挫逆風抗跌護盤屬性"))
        edge_candidates.sort(key=lambda x: x[0], reverse=True)
        key_edge = "、".join([x[1] for x in edge_candidates[:2]]) if edge_candidates else "各項指標無明顯短板，維持穩健中性表現"

        # 2) 自動揪出該股當下【最大瓶頸／牽制】（具體數據）
        bottlenecks: List[Tuple[float, str]] = []
        if td.smart_10d_vol_ratio is not None and td.smart_10d_vol_ratio <= -2.5:
            bottlenecks.append((abs(td.smart_10d_vol_ratio) * 4.5, f"近 10 日法人持續調節（賣超佔量 {td.smart_10d_vol_ratio:+.1f}%）"))
        if td.margin_10d_chg_pct is not None and td.margin_10d_chg_pct >= 6.0 and d.pain_status == "籌碼擁擠預警":
            bottlenecks.append((35.0, f"近 10 日融資增 {td.margin_10d_chg_pct:+.1f}% 且均價上檔套牢重"))
        if q.pe is not None and q.pe >= 35.0:
            bottlenecks.append(((q.pe - 20.0) * 1.2, f"靜態本益比偏高（{q.pe:.1f}x），對獲利增速容錯率低"))
        if f.implied_eps_growth_pct is not None and f.implied_eps_growth_pct <= -5.0:
            bottlenecks.append((abs(f.implied_eps_growth_pct) * 2.0, f"市場預估未來獲利恐衰退 {f.implied_eps_growth_pct:+.1f}%"))
        if f.rev_accel_pct is not None and f.rev_accel_pct <= -6.0:
            bottlenecks.append((abs(f.rev_accel_pct) * 2.2, f"近 3 月營收動能鈍化（較年均 {f.rev_accel_pct:+.1f}%）"))
        if r.mri_risk >= 62 and d.rolling_beta_60d >= 1.15:
            bottlenecks.append((30.0, f"高 Beta（{d.rolling_beta_60d:.2f}）遇大盤風險偏高（MRI {r.mri_risk}），易受系統震盪放大"))
        if d.rs_vs_ma20_pct is not None and d.rs_vs_ma20_pct <= -2.5:
            bottlenecks.append((abs(d.rs_vs_ma20_pct) * 4.0, f"相對大盤明顯落後（RS 弱於月均 {d.rs_vs_ma20_pct:+.1f}%）"))
        if td.ret_10d_pct is not None and td.ret_10d_pct >= 14.0:
            bottlenecks.append((td.ret_10d_pct * 1.8, f"近 10 日急漲 {td.ret_10d_pct:+.1f}%，短線乖離拉大不宜盲目追高"))
        if f.target_upside_pct is not None and f.target_upside_pct <= -3.0:
            bottlenecks.append((22.0, f"現價已逼近或超過外資目標價（空間 {f.target_upside_pct:+.1f}%）"))
        if q.roe_pct is not None and q.roe_pct < 3.0:
            bottlenecks.append((28.0, f"基本面獲利能力偏弱（ROE {q.roe_pct}%）"))
        bottlenecks.sort(key=lambda x: x[0], reverse=True)
        main_bottleneck = bottlenecks[0][1] if bottlenecks else "目前暫無重大結構性警訊，主要留意大盤量能與均線支撐"

        # 3) 依真實因子組合指派 12 種差異化實戰劇本（絕不千篇一律）
        is_good_fund = q.quality_score >= 68
        is_strong_fwd = f.outlook_score >= 65
        is_weak_fwd = f.outlook_score < 50
        is_strong_chip_10d = td.chip_10d_score >= 62
        is_weak_chip_10d = td.chip_10d_score <= 42
        is_high_pe = q.pe is not None and q.pe >= 32.0
        is_low_pe_or_high_dy = (q.pe is not None and 0 < q.pe <= 16.0) or (q.div_yield_pct is not None and q.div_yield_pct >= 4.2)

        # 劇本 1：基本面優異但 10 日籌碼背離
        if is_good_fund and is_strong_fwd and (is_weak_chip_10d or d.dynamic_score <= 45):
            return BriefDiagnosisAdvice(
                archetype_title="⚠️ 好公司遇籌碼背離｜耐心等止賣",
                accent_color="#e3b341",
                one_liner=f"財報與未來展望都很漂亮，但近 10 日大戶資金並不買單（10日籌碼僅 {td.chip_10d_score} 分），好公司不等於現在就是好買點。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"別急著左側接刀，先放入觀察清單；等 10 日法人由賣轉買且股價穩站 20 日均價之上，再於 {entry_low:.1f}~{entry_high:.1f} 元分批切入。",
            )

        # 劇本 2：看似便宜高息但未來轉弱（價值陷阱警戒）
        if is_low_pe_or_high_dy and is_weak_fwd and (f.rev_accel_pct is not None and f.rev_accel_pct <= -5.0):
            return BriefDiagnosisAdvice(
                archetype_title="🕳️ 慎防低估值價值陷阱｜獲利恐下修",
                accent_color="#ff7b72",
                one_liner=f"帳面本益比或殖利率看起來很誘人，但近 3 月營收動能已轉為負值（{f.rev_accel_pct:+.1f}%），過去配息不代表明年能維持。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"切忌只看殖利率就重倉抄底；若已持有建議以 {stop_p:.1f} 元作紀律防守，空手者先等月營收重新翻正再評估。",
            )

        # 劇本 3：波動率壓縮＋浮額洗淨蓄勢突破
        if d.is_squeeze_breakout or (d.vol_squeeze_ratio is not None and d.vol_squeeze_ratio <= 0.80 and td.chip_10d_score >= 55 and td.above_vwap_days_10d >= 6):
            state_txt = "剛完成波動壓縮並帶量點火" if d.is_squeeze_breakout else f"波動率已高度收斂（ATR 壓縮比 {d.vol_squeeze_ratio:.2f}x）"
            return BriefDiagnosisAdvice(
                archetype_title="🔥 壓縮蓄勢起漲型｜卡位表態波段",
                accent_color="#3fb950",
                one_liner=f"籌碼經過沉澱且 {state_txt}，近 10 日有 {td.above_vwap_days_10d} 天穩守 20 日均價，屬於下檔有限、上檔具爆發力的典型結構。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"可沿 {entry_low:.1f}~{entry_high:.1f} 元建立基本部位，後續緊盯放量續航力；波段目標先看 {target_p:.1f} 元，跌破 {stop_p:.1f} 元則果斷停損。",
            )

        # 劇本 4：體質＋前瞻＋10日籌碼三共振主升首選
        if is_good_fund and is_strong_fwd and is_strong_chip_10d and d.dynamic_score >= 60:
            chase_warn = "但近 10 日已急拉，別在紅 K 頂端追價" if (td.ret_10d_pct is not None and td.ret_10d_pct >= 10.0) else "目前仍處於健康推進節奏"
            return BriefDiagnosisAdvice(
                archetype_title="🚀 體質前瞻籌碼三共振｜主升段核心",
                accent_color="#3fb950",
                one_liner=f"靜態護城河（{q.quality_score}分）、未來前瞻（{f.outlook_score}分）與近 10 日籌碼（{td.chip_10d_score}分）同步多頭排列，{chase_warn}。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"逢盤中回測 {entry_low:.1f}~{entry_high:.1f} 元或 20 日均價分批布局，中段看 {target_p:.1f} 元，只要未破 {stop_p:.1f} 元可抱波段。",
            )

        # 劇本 5：高估值靠高成長撐腰型
        if is_high_pe and (is_strong_fwd or (f.implied_eps_growth_pct is not None and f.implied_eps_growth_pct >= 20.0)):
            return BriefDiagnosisAdvice(
                archetype_title="⚡ 高估值成長股｜用未來獲利換空間",
                accent_color="#d2a8ff",
                one_liner=f"靜態 PE 達 {q.pe:.1f}x 並不便宜，市場買的是未來獲利大幅成長的想像空間，這類標的漲勢凌厲但回檔也快。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"屬成長動能配置而非存股標的，嚴控單檔倉位；每月開營收必須確認續強，操作上以 {stop_p:.1f} 元為嚴格停損防線。",
            )

        # 劇本 6：低估高息護城河｜收息防禦配置
        if is_good_fund and is_low_pe_or_high_dy and d.rolling_beta_60d <= 1.05:
            return BriefDiagnosisAdvice(
                archetype_title="💎 低估高息護城河｜穩健價值佈局",
                accent_color="#58a6ff",
                one_liner=f"估值具安全邊際且 Beta 僅 {d.rolling_beta_60d:.2f}，別期待它天天飆漲，它的價值在於震盪盤抗跌與逢低布局的高勝率。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"適合趁大盤回檔時在 {entry_low:.1f}~{entry_high:.1f} 元分批低接、賺均值回歸與股息；波段滿足點看 {target_p:.1f} 元即可分批調節。",
            )

        # 劇本 7：純資金動能博弈（體質普通但短線很飆）
        if q.quality_score < 62 and d.dynamic_score >= 66:
            return BriefDiagnosisAdvice(
                archetype_title="🎭 純資金動能博弈｜賺波段不長抱",
                accent_color="#d2a8ff",
                one_liner=f"這檔目前走的是籌碼與題材動能（動態 {d.dynamic_score} 分），而非財報基本面（體質 {q.quality_score} 分），適合短打順勢操作。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"只用機動資金順勢操作、不談戀愛；獲利接近 {target_p:.1f} 元分批落袋，一旦跌破 {stop_p:.1f} 元或法人轉賣立刻退場。",
            )

        # 劇本 8：大盤逆風壓抑高 Beta 好股
        if (is_good_fund or is_strong_fwd) and r.mri_risk >= 62 and d.rolling_beta_60d >= 1.15:
            return BriefDiagnosisAdvice(
                archetype_title="🌊 系統逆風拖累好股｜拉寬分批間距",
                accent_color="#e3b341",
                one_liner=f"個股本身體質不差，但受大盤系統風險（MRI {r.mri_risk}）與高 Beta（{d.rolling_beta_60d:.2f}）雙重放大，短線容易跟著大盤洗刷。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"先縮減單次買進張數、拉寬買進間距至 {entry_low:.1f} 元附近再慢慢接，並同步觀察美債、費半與 VIX 是否降溫。",
            )

        # 劇本 9：逆風抗跌主力鎖碼型
        if d.downside_has_badge and td.above_vwap_days_10d >= 7:
            return BriefDiagnosisAdvice(
                archetype_title="🛡️ 逆風抗跌鎖碼股｜震盪盤避風港",
                accent_color="#3fb950",
                one_liner=f"大盤重挫時展現明顯抗跌韌性，且近 10 日有 {td.above_vwap_days_10d} 天站穩 20 日均價，顯示特定大戶籌碼相當安定。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"適合做為投資組合的防禦兼進攻核心；回測 {entry_low:.1f}~{entry_high:.1f} 元不破即可續抱或加碼，防守價看 {stop_p:.1f} 元。",
            )

        # 劇本 10：深跌超賣防融資斷頭
        if r.sri_risk >= 65 and (td.ret_10d_pct is not None and td.ret_10d_pct <= -8.0):
            return BriefDiagnosisAdvice(
                archetype_title="🚨 短線急殺風險高｜嚴禁盲目攤平",
                accent_color="#ff7b72",
                one_liner=f"近 10 日重挫 {td.ret_10d_pct:+.1f}% 且風險分偏高（SRI {r.sri_risk}），目前下殺慣性尚未扭轉，搶反彈勝率低。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"空手者觀望即可，切勿越跌越攤平；至少等量縮不再破底、連續 3 日站回 20 日均價後再重新評估。",
            )

        # 劇本 11：基本面與動能雙弱迴避
        if q.quality_score < 55 and f.outlook_score < 55 and td.chip_10d_score < 52:
            return BriefDiagnosisAdvice(
                archetype_title="❄️ 體質動能雙弱｜資金宜換股操作",
                accent_color="#ff7b72",
                one_liner=f"體質（{q.quality_score}）、未來前瞻（{f.outlook_score}）與 10 日籌碼（{td.chip_10d_score}）全數低於標準線，目前缺乏明確買進理由。",
                key_edge=key_edge,
                main_bottleneck=main_bottleneck,
                action_playbook=f"建議避開並將資金轉往『10日績優價值 Top 10』強勢標的；既有部位反彈至均線壓力區宜減碼，破 {stop_p:.1f} 元執行停損。",
            )

        # 劇本 12：量縮盤整缺乏催化劑（中性預設）
        return BriefDiagnosisAdvice(
            archetype_title="⚖️ 區間盤整待催化｜留意時間成本",
            accent_color="#58a6ff",
            one_liner=f"多空力道大致抵銷（近 10 日均分 {td.avg_select_score_10d:.0f}、{td.above_vwap_days_10d}/10 天站穩均價），短線缺乏明確引爆點，容易陷入區間磨盤。",
            key_edge=key_edge,
            main_bottleneck=main_bottleneck,
            action_playbook=f"不建議在此重倉乾等；可先設價位提醒，若帶量站穩 {entry_high:.1f} 元以上或月營收出現加速轉折再進場，防守參考 {stop_p:.1f} 元。",
        )

    def run_analysis(self, stock_id: str, lookback_days: int = 75, fast_batch: bool = False) -> ComprehensiveStockResult:
        today = datetime.date.today()
        fetch_start = (today - datetime.timedelta(days=450)).strftime("%Y-%m-%d")
        fm_start = (today - datetime.timedelta(days=180)).strftime("%Y-%m-%d")
        end_str = (today + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        token = get_finmind_token()

        twii, macro_data, mkt_chips, mkt_status = fetch_shared_market_data(fetch_start, end_str, fm_start, token)
        stk, resolved_sym, clean_id, stk_chips, stk_status = fetch_single_stock_price_and_chips(
            stock_id, fetch_start, end_str, fm_start, token
        )
        if stk.empty or twii.empty or "Close" not in stk.columns or "Close" not in twii.columns:
            raise ValueError(f"查無股票代號「{stock_id}」，請確認是否為有效的台股上市／上櫃代碼。")

        stk_close_clean = pd.to_numeric(stk["Close"], errors="coerce").dropna()
        if stk_close_clean.empty:
            raise ValueError(f"股票代號「{stock_id}」缺乏有效收盤價資料。")

        latest_close_val = float(stk_close_clean.iloc[-1])
        tail_20_max = float(stk_close_clean.tail(20).max())
        latest_dd_20d = float((latest_close_val / tail_20_max - 1.0) * 100.0) if tail_20_max > 0 else 0.0

        news_risk, news_bull = fetch_news_sentiment_score("" if fast_batch else stock_id)
        stk_note = "真實法人/融資籌碼" if not stk_chips.empty else f"價量資金流代理({stk_status})"

        df = pd.DataFrame(index=twii.index)
        twii_c = pd.to_numeric(twii["Close"], errors="coerce")
        stk_h = pd.to_numeric(stk["High"], errors="coerce").reindex(df.index).ffill()
        stk_l = pd.to_numeric(stk["Low"], errors="coerce").reindex(df.index).ffill()
        stk_c = pd.to_numeric(stk["Close"], errors="coerce").reindex(df.index).ffill()
        stk_v = pd.to_numeric(stk["Volume"], errors="coerce").reindex(df.index).fillna(0.0)

        twii_ma60 = twii_c.rolling(60).mean()
        twii_ma240 = twii_c.rolling(240, min_periods=120).mean()
        df["twii_below_ma60"] = (twii_c < twii_ma60).astype(int)
        df["twii_below_ma240"] = (twii_c < twii_ma240).astype(int)

        prev_c = stk_c.shift(1)
        tr = pd.concat([(stk_h - stk_l), (stk_h - prev_c).abs(), (stk_l - prev_c).abs()], axis=1).max(axis=1)
        df["stk_atr_14"] = tr.rolling(14).mean()
        df["stk_atr_10"] = tr.rolling(10).mean()
        df["stk_atr_60"] = tr.rolling(60, min_periods=20).mean()
        df["vol_squeeze_ratio"] = df["stk_atr_10"] / df["stk_atr_60"].replace(0.0, np.nan)
        df["min_sq_5d"] = df["vol_squeeze_ratio"].rolling(5, min_periods=1).min()

        df["stk_high_15d"] = stk_h.rolling(15).max()
        df["stk_vol_ratio_20"] = stk_v / stk_v.rolling(20, min_periods=5).mean().replace(0.0, np.nan)
        df["stk_ret_10d"] = _safe_pct_change(stk_c, 10) * 100.0

        rs_line = stk_c / twii_c.replace(0.0, np.nan)
        rs_ma20 = rs_line.rolling(20).mean()
        rs_high60 = rs_line.rolling(60, min_periods=20).max()
        df["rs_vs_ma20_pct"] = (rs_line / rs_ma20 - 1.0) * 100.0
        df["rs_new_high_60d"] = (rs_line >= rs_high60 * 0.995).astype(int)

        hl_range = (stk_h - stk_l).replace(0.0, np.nan)
        mfm = (((stk_c - stk_l) - (stk_h - stk_c)) / hl_range).fillna(0.0)
        df["stk_cmf_10"] = (mfm * stk_v).rolling(10).sum() / stk_v.rolling(10).sum().replace(0.0, np.nan)
        df["stk_dd_20d"] = (stk_c / stk_c.rolling(20, min_periods=5).max() - 1.0) * 100.0

        def align_macro(k: str) -> pd.Series:
            d_macro = macro_data.get(k)
            if d_macro is None or d_macro.empty or "Close" not in d_macro.columns:
                return pd.Series(np.nan, index=df.index, dtype=float)
            s = pd.to_numeric(d_macro["Close"], errors="coerce").dropna()
            if s.empty:
                return pd.Series(np.nan, index=df.index, dtype=float)
            if k in self.US_SHIFT_KEYS:
                s = s.copy()
                s.index = s.index + pd.Timedelta(days=1)
            return s.reindex(df.index, method="ffill")

        sox, ndx, tnx = align_macro("SOX"), align_macro("NDX"), align_macro("TNX")
        df["sox_5d_pct"], df["sox_10d_pct"] = _safe_pct_change(sox, 5) * 100.0, _safe_pct_change(sox, 10) * 100.0
        df["ndx_5d_pct"], df["ndx_10d_pct"] = _safe_pct_change(ndx, 5) * 100.0, _safe_pct_change(ndx, 10) * 100.0
        df["tnx_close"], df["tnx_20d_chg"] = tnx, tnx - tnx.shift(20)
        df["usdtwd_10d_pct"] = _safe_pct_change(align_macro("USDTWD"), 10) * 100.0
        df["gold_10d_pct"] = _safe_pct_change(align_macro("GOLD"), 10) * 100.0
        oil = align_macro("OIL")
        df["oil_close"], df["oil_10d_pct"] = oil, _safe_pct_change(oil, 10) * 100.0
        df["btc_10d_pct"] = _safe_pct_change(align_macro("BTC"), 10) * 100.0
        vix = align_macro("VIX")
        df["vix_close"], df["vix_5d_pct"] = vix, _safe_pct_change(vix, 5) * 100.0

        if not mkt_chips.empty:
            mc = mkt_chips.reindex(df.index).ffill()
            if "mkt_margin_bal" in mc:
                df["mkt_margin_rank_60d"] = mc["mkt_margin_bal"].rolling(60, min_periods=20).rank(pct=True)
            if "mkt_foreign_net_b" in mc:
                df["mkt_foreign_5d_b"] = mc["mkt_foreign_net_b"].rolling(5).sum()
                df["mkt_foreign_10d_b"] = mc["mkt_foreign_net_b"].rolling(10).sum()

        if not stk_chips.empty:
            sc = stk_chips.reindex(df.index)
            if "margin_bal" in sc:
                m_bal = sc["margin_bal"].ffill()
                df["margin_5d_chg_pct"] = _safe_pct_change(m_bal, 5) * 100.0
                df["margin_10d_chg_pct"] = _safe_pct_change(m_bal, 10) * 100.0
                df["margin_util_pct"] = sc["margin_util_pct"].ffill() if "margin_util_pct" in sc else np.nan
                df["short_margin_ratio"] = sc["short_margin_ratio"].ffill() if "short_margin_ratio" in sc else 0.0
            if "smart_money_net" in sc:
                sm_net = sc["smart_money_net"].fillna(0.0)
                tr_net = sc["trust_net"].fillna(0.0) if "trust_net" in sc else pd.Series(0.0, index=df.index)
                v5 = stk_v.rolling(5).sum().replace(0.0, np.nan)
                v10 = stk_v.rolling(10).sum().replace(0.0, np.nan)
                df["smart_5d_vol_ratio"] = (sm_net.rolling(5).sum() / v5) * 100.0
                df["smart_prev5d_vol_ratio"] = df["smart_5d_vol_ratio"].shift(5)
                df["smart_10d_vol_ratio"] = (sm_net.rolling(10).sum() / v10) * 100.0
                df["trust_5d_net_lots"] = tr_net.rolling(5).sum() / 1000.0
                df["trust_10d_net_lots"] = tr_net.rolling(10).sum() / 1000.0
                df["trust_10d_buy_days"] = (tr_net > 0).astype(int).rolling(10, min_periods=1).sum()
                is_sell = (tr_net < 0).astype(int)
                is_buy = (tr_net > 0).astype(int)
                df["trust_consec_sell"] = np.where(
                    is_sell == 1, is_sell.groupby((is_sell != is_sell.shift()).cumsum()).cumsum(), 0
                )
                df["trust_consec_buy"] = np.where(
                    is_buy == 1, is_buy.groupby((is_buy != is_buy.shift()).cumsum()).cumsum(), 0
                )
                df["trust_prev15_net"] = tr_net.shift(3).rolling(15).sum()

        beta_series = compute_rolling_beta_series(stk["Close"], twii["Close"], window=60, min_periods=20)
        margin_s = stk_chips["margin_bal"] if (not stk_chips.empty and "margin_bal" in stk_chips) else None
        inst_s = stk_chips["smart_money_net"] if (not stk_chips.empty and "smart_money_net" in stk_chips) else None

        pain_df_raw = compute_chip_pain_series(stk, margin_s, vwap_window=20, z_window=60, z_min_periods=20)
        downside_df = compute_downside_alpha_series(stk, twii, inst_s, lookback_days=60)

        df["stk_vwap_20"] = pain_df_raw["vwap_20"].reindex(df.index).ffill()
        df["rolling_beta_60d"] = beta_series.reindex(df.index).ffill().fillna(1.0)
        df["pain_risk_adj"] = pain_df_raw["pain_risk_adj"].reindex(df.index).ffill().fillna(0.0)
        df["resilience_bonus"] = downside_df["resilience_bonus"].reindex(df.index).fillna(0.0)

        work_df = df.dropna(subset=["stk_atr_14"]).tail(lookback_days + 15).copy()
        work_df["known_stk_close"] = stk_c.reindex(work_df.index)
        work_df = work_df.dropna(subset=["known_stk_close"])
        n = len(work_df)
        if n == 0:
            raise ValueError(f"股票代號「{stock_id}」歷史交易日數不足，無法完成分析。")

        mri_snaps = np.zeros(n, dtype=float)
        latest_macro_fwd = 50
        latest_macro_highlights: List[str] = []
        for i in range(n):
            is_last = (i == n - 1)
            r_snap, m_fwd, m_hi = self.evaluate_macro_forward_and_risk(
                work_df.iloc[i],
                news_risk_score=(news_risk if is_last else 50.0),
                news_bull_score=(news_bull if is_last else 50.0),
            )
            mri_snaps[i] = r_snap
            if is_last:
                latest_macro_fwd = m_fwd
                latest_macro_highlights = m_hi

        static_quality, forward_outlook, yf_name = fetch_static_and_forward_factors(
            clean_id, resolved_sym, latest_close_val, latest_dd_20d,
            latest_macro_fwd, latest_macro_highlights, token
        )
        name_map = fetch_tw_stock_name_map(token)
        stock_name = name_map.get(clean_id) or yf_name
        display_name = f"{clean_id}-{stock_name}" if stock_name else clean_id

        dynamic_momentum = self.compute_dynamic_momentum(work_df, pain_df_raw, downside_df)

        chip_snaps = np.array([self.score_stock_chips_risk(work_df.iloc[i]) for i in range(n)], dtype=float)
        w_m, w_c = self.cfg.window_days, self.cfg.chip_smooth_days
        sri_seq: List[float] = []
        history = []

        q_risk_eq = float(100 - static_quality.quality_score)
        f_risk_eq = float(100 - forward_outlook.outlook_score)

        for i in range(max(0, n - lookback_days), n):
            m_win = mri_snaps[max(0, i - w_m + 1) : i + 1]
            c_win = chip_snaps[max(0, i - w_c + 1) : i + 1]
            row = work_df.iloc[i]

            mri_score = int(np.clip(round(float(np.average(m_win, weights=self.mri_weights[-len(m_win):]))), 0, 100))
            day_beta = float(row.get("rolling_beta_60d", 1.0))
            w_mri_dyn = float(np.clip(0.35 * np.clip(day_beta, 0.6, 1.4), 0.15, 0.55))
            w_idio_dyn = 1.0 - w_mri_dyn

            chip_smooth = float(np.average(c_win, weights=self.chip_weights[-len(c_win):]))
            adj_chip = float(np.clip(chip_smooth + float(row.get("pain_risk_adj", 0.0)), 5.0, 98.0))
            idio_risk = adj_chip * 0.50 + q_risk_eq * 0.25 + f_risk_eq * 0.25

            sri_raw = mri_score * w_mri_dyn + idio_risk * w_idio_dyn + float(row.get("resilience_bonus", 0.0))
            sri_seq.append(sri_raw)
            sri_score = int(np.clip(round(sri_raw), 0, 100))

            day_rs_bonus = float(np.clip((_safe_float(row.get("rs_vs_ma20_pct")) or 0.0) * 1.8, -12.0, 15.0))
            day_dyn_est = float(np.clip(100.0 - adj_chip * 0.7 + day_rs_bonus, 15.0, 95.0))
            day_total_score = int(
                np.clip(
                    round(
                        static_quality.quality_score * self.w.w_static_quality
                        + day_dyn_est * self.w.w_dynamic_alpha
                        + forward_outlook.outlook_score * self.w.w_forward_outlook
                        + (100 - sri_score) * self.w.w_risk_control
                    ),
                    5,
                    98,
                )
            )

            history.append(
                {
                    "date": work_df.index[i],
                    "close": round(float(row["known_stk_close"]), 2),
                    "vwap_20": round(float(row["stk_vwap_20"]), 2) if pd.notna(row.get("stk_vwap_20")) else np.nan,
                    "select_score": day_total_score,
                    "sri_risk": sri_score,
                    "mri_risk": mri_score,
                }
            )

        hist_df = pd.DataFrame(history).set_index("date")
        latest_hist = history[-1]
        latest_sri = latest_hist["sri_risk"]
        latest_mri = latest_hist["mri_risk"]
        risk_safety_score = int(np.clip(100 - latest_sri, 5, 98))

        vel_3d = round(float(sri_seq[-1] - sri_seq[-4]), 1) if len(sri_seq) >= 4 else 0.0
        vel_tag = "風險升溫" if vel_3d >= 6.0 else ("風險收斂" if vel_3d <= -6.0 else "平穩")

        div_warn = None
        if static_quality.quality_score >= 68 and forward_outlook.outlook_score >= 65 and dynamic_momentum.dynamic_score <= 42:
            div_warn = "⚠️ 基本面與未來展望佳，但短線動態籌碼/RS 尚未跟上，建議等待放量轉強再切入"

        raw_total = (
            static_quality.quality_score * self.w.w_static_quality
            + dynamic_momentum.dynamic_score * self.w.w_dynamic_alpha
            + forward_outlook.outlook_score * self.w.w_forward_outlook
            + risk_safety_score * self.w.w_risk_control
        )
        total_score = int(np.clip(round(raw_total), 5, 98))
        hist_df.iloc[-1, hist_df.columns.get_loc("select_score")] = total_score

        if total_score >= 76 and dynamic_momentum.dynamic_score >= 62:
            act_tag, act_cls, act_desc = "🚀 優質主升首選", "badge-green", "體質優良、未來成長看俏且動態資金點火，兼具攻守優勢"
        elif total_score >= 65 and static_quality.quality_score >= 68:
            act_tag, act_cls, act_desc = "💎 績優價值佈局", "badge-blue", "靜態體質與未來前瞻皆佳，適合沿均線分批低接配置"
        elif dynamic_momentum.dynamic_score >= 68 and total_score >= 56:
            act_tag, act_cls, act_desc = "⚡ 動能波段轉強", "badge-purple", "短線動態資金與相對強弱突出，適合順勢操作並嚴設防守價"
        elif total_score >= 52:
            act_tag, act_cls, act_desc = "⚖️ 中性觀察追蹤", "badge-yellow", "多空因子互見，建議觀察月營收加速或法人買盤延續性"
        else:
            act_tag, act_cls, act_desc = "❄️ 動能/體質偏弱", "badge-red", "綜合評分偏低，暫不具備顯著選股優勢，宜保守觀望"

        last_row = work_df.iloc[-1]
        macro_snap = {
            "SOX_10D": _safe_float(last_row.get("sox_10d_pct")),
            "NDX_10D": _safe_float(last_row.get("ndx_10d_pct")),
            "TNX": _safe_float(last_row.get("tnx_close")),
            "GOLD_10D": _safe_float(last_row.get("gold_10d_pct")),
            "OIL_10D": _safe_float(last_row.get("oil_10d_pct")),
            "BTC_10D": _safe_float(last_row.get("btc_10d_pct")),
            "VIX": _safe_float(last_row.get("vix_close")),
        }

        risk_control = RiskControlReport(
            sri_risk=latest_sri,
            mri_risk=latest_mri,
            risk_safety_score=risk_safety_score,
            sri_velocity_3d=vel_3d,
            velocity_tag=vel_tag,
            regime_name=f"Beta={dynamic_momentum.rolling_beta_60d:.2f}",
            divergence_warning=div_warn,
            macro_snapshot=macro_snap,
        )

        entry_low, entry_high, target_p, stop_p = self._calc_trade_levels(total_score, latest_sri, last_row)
        ten_day_metrics = self.compute_ten_day_metrics(work_df, hist_df)
        brief_advice = self.generate_tailored_brief_advice(
            close_p=latest_hist["close"],
            entry_low=entry_low,
            entry_high=entry_high,
            target_p=target_p,
            stop_p=stop_p,
            q=static_quality,
            d=dynamic_momentum,
            f=forward_outlook,
            r=risk_control,
            td=ten_day_metrics,
        )

        return ComprehensiveStockResult(
            symbol=resolved_sym,
            display_name=display_name,
            date=latest_hist["date"].strftime("%Y-%m-%d"),
            close=latest_hist["close"],
            total_score=total_score,
            action_tag=act_tag,
            action_badge_cls=act_cls,
            action_desc=act_desc,
            static_quality=static_quality,
            dynamic_momentum=dynamic_momentum,
            forward_outlook=forward_outlook,
            risk_control=risk_control,
            ten_day_metrics=ten_day_metrics,
            brief_advice=brief_advice,
            entry_zone_low=entry_low,
            entry_zone_high=entry_high,
            target_p=target_p,
            stop_p=stop_p,
            stk_note=stk_note,
            hist_df=hist_df,
        )


# =========================================================
# v12.0 新增模組：ETF 潛力換股與持倉 DNA 逆向模仿引擎
# =========================================================
class ETFMimicPredictor:
    """
    支援兩種 ETF 未來 3～6 個月潛力入選預測引擎：
    1. 被動式規則精算模擬（例如 0056）：鎖定高流動性權值股 -> 排除現有成分股 -> 估算未來一年預估殖利率排行
    2. 主動式持倉 DNA 逆向模仿（例如 00981A、00403A）：萃取現有持股 6 維統計特徵 -> 尋找未持有但 DNA 高度相似 ＋ 投信潛伏建倉股
    """

    def __init__(self, core_engine: QuantStockSelectionEngine):
        self.engine = core_engine

    @staticmethod
    def parse_ticker_set(raw_text: str) -> List[str]:
        tokens = re.split(r"[,，\s\n;；]+", (raw_text or "").strip())
        cleaned = [t.strip().upper().replace(".TW", "").replace(".TWO", "") for t in tokens if t.strip()]
        return list(dict.fromkeys([c for c in cleaned if re.fullmatch(r"[0-9A-Z]{4,6}", c)]))

    def extract_active_dna(
        self,
        holding_ids: List[str],
        style_bias: str = "growth_tech",
        status_callback=None,
    ) -> ETFDnaProfile:
        """從主動式 ETF 現有前 8~10 大持股中，自動萃取 6 維量化選股 DNA"""
        sample_ids = holding_ids[:8]
        q_list, d_list, f_list, pe_list, dy_list, beta_list = [], [], [], [], [], []

        for idx, tid in enumerate(sample_ids):
            if status_callback:
                status_callback(f"🧬 正在逆向萃取目標 ETF 持股 DNA ({idx + 1}/{len(sample_ids)})：{tid} ...")
            try:
                r = self.engine.run_analysis(tid, lookback_days=20, fast_batch=True)
                q_list.append(r.static_quality.quality_score)
                d_list.append(r.dynamic_momentum.dynamic_score)
                f_list.append(r.forward_outlook.outlook_score)
                if r.static_quality.pe is not None and 0 < r.static_quality.pe < 120:
                    pe_list.append(r.static_quality.pe)
                if r.static_quality.div_yield_pct is not None and r.static_quality.div_yield_pct >= 0:
                    dy_list.append(r.static_quality.div_yield_pct)
                beta_list.append(r.dynamic_momentum.rolling_beta_60d)
            except Exception:
                continue

        if not q_list:
            # 備援預設風格 DNA
            if style_bias == "growth_tech":
                return ETFDnaProfile(
                    sample_count=0, avg_quality=72.0, avg_dynamic=68.0, avg_outlook=72.0,
                    median_pe=24.0, median_yield=2.2, median_beta=1.25,
                    style_summary="預設高成長科技動能 DNA（高 ROE、高營收加速、積極型 Beta）",
                )
            return ETFDnaProfile(
                sample_count=0, avg_quality=74.0, avg_dynamic=62.0, avg_outlook=66.0,
                median_pe=18.0, median_yield=3.8, median_beta=1.00,
                style_summary="預設均衡成長＋殖利率保護 DNA（穩健體質、合理 PE、攻守均衡）",
            )

        avg_q = round(float(np.mean(q_list)), 1)
        avg_d = round(float(np.mean(d_list)), 1)
        avg_f = round(float(np.mean(f_list)), 1)
        med_pe = round(float(np.median(pe_list)), 1) if pe_list else (22.0 if style_bias == "growth_tech" else 17.0)
        med_dy = round(float(np.median(dy_list)), 2) if dy_list else (2.2 if style_bias == "growth_tech" else 3.8)
        med_beta = round(float(np.median(beta_list)), 2) if beta_list else 1.1

        style_tags = []
        if med_pe >= 22.0 or avg_f >= 66.0:
            style_tags.append("高成長前瞻導向")
        elif med_pe <= 16.0:
            style_tags.append("低估值價值偏好")
        if med_dy >= 3.8:
            style_tags.append("重視現金殖利率保護")
        if avg_d >= 62.0:
            style_tags.append("偏好強勢動能與主流資金")
        if med_beta >= 1.15:
            style_tags.append("偏積極高彈性股")
        elif med_beta <= 0.90:
            style_tags.append("偏低波動防禦股")

        summary = " ｜ ".join(style_tags) if style_tags else "均衡型多因子選股風格"
        return ETFDnaProfile(
            sample_count=len(q_list),
            avg_quality=avg_q,
            avg_dynamic=avg_d,
            avg_outlook=avg_f,
            median_pe=med_pe,
            median_yield=med_dy,
            median_beta=med_beta,
            style_summary=summary,
        )

    @staticmethod
    def pre_filter_candidates(
        market_df: pd.DataFrame,
        exclude_ids: List[str],
        mode: str,
        dna: Optional[ETFDnaProfile] = None,
        scan_limit: int = 20,
    ) -> List[str]:
        """
        【第一關漏斗快篩】
        從全台股快照中剔除 ETF 已持有標的，依模式快速選出最具潛力的前 scan_limit 檔進入第二關深度精算。
        """
        excl_set = set(exclude_ids)
        df = market_df[~market_df["stock_id"].isin(excl_set)].copy()
        if df.empty:
            return []

        has_live_val = df["div_yield"].notna().sum() >= 30 and df["pe"].notna().sum() >= 30

        if mode == "passive_0056":
            # 0056 模擬：只從上市大中型高流動性股挑選（近似台灣 50 + 中型 100）
            twse_only = df[df["market"].isin(["上市", "核心池"])].copy()
            if len(twse_only) >= scan_limit:
                df = twse_only

            if has_live_val:
                # 流動性優先取前 180 大成交值（近似市值前 150 大活躍股）
                df = df.sort_values("trade_value", ascending=False).head(180)
                # 基本獲利與高息初篩
                filt = df[
                    df["div_yield"].notna() & (df["div_yield"] >= 3.2)
                    & df["pe"].notna() & (df["pe"] > 0) & (df["pe"] <= 28.0)
                ].copy()
                if len(filt) >= max(8, scan_limit // 2):
                    df = filt
                df["pre_rank"] = (
                    df["div_yield"].fillna(0.0) * 1.5
                    + np.log1p(df["trade_value"].clip(lower=0.0)) * 0.25
                )
                return df.sort_values("pre_rank", ascending=False)["stock_id"].head(scan_limit).tolist()
            else:
                return df["stock_id"].head(scan_limit).tolist()

        # 主動式 ETF DNA 模式（涵蓋上市與上櫃高成長/主流股）
        if has_live_val:
            # 取全台股成交金額前 220 大活躍股（投信主動式 ETF 必須具備足夠流動性才能建倉）
            df = df.sort_values("trade_value", ascending=False).head(220).copy()
            target_pe = dna.median_pe if dna else 20.0
            target_dy = dna.median_yield if dna else 2.5

            # 排除明顯虧損股（PE <= 0）
            profitable = df[df["pe"].notna() & (df["pe"] > 0) & (df["pe"] <= max(65.0, target_pe * 2.4))].copy()
            if len(profitable) >= scan_limit:
                df = profitable

            pe_dist = (df["pe"].fillna(target_pe) - target_pe).abs() / max(target_pe, 10.0)
            dy_dist = (df["div_yield"].fillna(target_dy) - target_dy).abs() / max(target_dy + 1.5, 3.0)
            liq_rank = df["trade_value"].rank(pct=True)

            df["pre_rank"] = liq_rank * 0.45 + np.exp(-pe_dist) * 0.35 + np.exp(-dy_dist) * 0.20
            return df.sort_values("pre_rank", ascending=False)["stock_id"].head(scan_limit).tolist()

        return df["stock_id"].head(scan_limit).tolist()

    @staticmethod
    def estimate_forward_yield(res: ComprehensiveStockResult) -> Optional[float]:
        """推算個股『未來一年預估現金殖利率』"""
        base_dy = res.static_quality.div_yield_pct
        if base_dy is None or base_dy <= 0:
            return None

        growth_signals = []
        if res.forward_outlook.implied_eps_growth_pct is not None:
            growth_signals.append(res.forward_outlook.implied_eps_growth_pct / 100.0)
        if res.forward_outlook.rev_accel_pct is not None:
            growth_signals.append(res.forward_outlook.rev_accel_pct / 100.0)
        elif res.static_quality.rev_growth_pct is not None:
            growth_signals.append(res.static_quality.rev_growth_pct / 100.0)

        if not growth_signals:
            return round(base_dy, 2)

        avg_g = float(np.clip(np.mean(growth_signals), -0.25, 0.35))
        # 配息通常反應獲利增幅的 65%（保守係數）
        est_y = base_dy * (1.0 + avg_g * 0.65)
        return round(float(np.clip(est_y, 0.5, 16.0)), 2)

    @staticmethod
    def compute_dna_similarity(res: ComprehensiveStockResult, dna: ETFDnaProfile) -> float:
        """計算個股與主動式 ETF 持股 DNA 的 6 維加權相似度 (0~100%)"""
        q = res.static_quality
        d = res.dynamic_momentum
        f = res.forward_outlook

        # 體質、動能、前瞻採「不低於 DNA 基準即高分，越強越好」的單向＋雙向混合評分
        sim_q = 100.0 if q.quality_score >= dna.avg_quality else max(25.0, 100.0 - (dna.avg_quality - q.quality_score) * 2.2)
        sim_d = 100.0 if d.dynamic_score >= dna.avg_dynamic else max(25.0, 100.0 - (dna.avg_dynamic - d.dynamic_score) * 2.0)
        sim_f = 100.0 if f.outlook_score >= dna.avg_outlook else max(25.0, 100.0 - (dna.avg_outlook - f.outlook_score) * 2.2)

        pe_val = q.pe if (q.pe is not None and q.pe > 0) else dna.median_pe
        pe_diff_ratio = abs(pe_val - dna.median_pe) / max(dna.median_pe, 12.0)
        sim_pe = float(np.exp(-pe_diff_ratio * 1.1) * 100.0)

        dy_val = q.div_yield_pct if q.div_yield_pct is not None else dna.median_yield
        dy_diff = abs(dy_val - dna.median_yield) / max(dna.median_yield + 2.0, 3.5)
        sim_dy = float(np.exp(-dy_diff * 0.9) * 100.0)

        beta_diff = abs(d.rolling_beta_60d - dna.median_beta)
        sim_beta = float(np.exp(-beta_diff * 1.2) * 100.0)

        weighted_sim = (
            sim_q * 0.22
            + sim_d * 0.24
            + sim_f * 0.24
            + sim_pe * 0.14
            + sim_dy * 0.08
            + sim_beta * 0.08
        )
        return round(float(np.clip(weighted_sim, 10.0, 99.0)), 1)

    def score_candidate(
        self,
        res: ComprehensiveStockResult,
        mode: str,
        dna: Optional[ETFDnaProfile] = None,
    ) -> ETFPredictionCandidate:
        q = res.static_quality
        d = res.dynamic_momentum
        f = res.forward_outlook
        r = res.risk_control

        est_yield = self.estimate_forward_yield(res)
        reasons: List[str] = []

        # 投信潛伏建倉訊號評分 (0~100)
        trust_score = 45.0
        trust_txt = "中性觀望"
        if d.trust_consec_buy >= 4:
            trust_score = 92.0
            trust_txt = f"🔥 投信連買 {d.trust_consec_buy} 天"
            reasons.append(f"投信連續買超 {d.trust_consec_buy} 天，本土機構已提前卡位")
        elif d.trust_consec_buy >= 2:
            trust_score = 78.0
            trust_txt = f"💎 投信連買 {d.trust_consec_buy} 天"
            reasons.append(f"投信近 {d.trust_consec_buy} 日持續買進，具機構建倉跡象")
        elif d.trust_5d_net_lots is not None and d.trust_5d_net_lots > 200:
            trust_score = 72.0
            trust_txt = f"📈 投信5日買超 {d.trust_5d_net_lots:+.0f} 張"
            reasons.append(f"投信近 5 日淨買超 {d.trust_5d_net_lots:+.0f} 張")
        elif d.is_stealth_accum:
            trust_score = 75.0
            trust_txt = "🧲 土洋低檔吸納"
            reasons.append(f"法人近 5 日低檔溫和吸納（佔量 {d.stealth_accum_pct:+.1f}%）")
        elif d.trust_5d_net_lots is not None and d.trust_5d_net_lots < -300:
            trust_score = 28.0
            trust_txt = f"❄️ 投信調節 {d.trust_5d_net_lots:+.0f} 張"

        if mode == "passive_0056":
            # 0056 模式：預估未來殖利率 (45%) + 靜態體質穩定度 (25%) + 未來前瞻 (15%) + 籌碼風控 (15%)
            y_val = est_yield if est_yield is not None else 0.0
            yield_score = float(np.clip((y_val / 7.5) * 100.0, 5.0, 98.0))
            if q.roe_pct is not None and q.roe_pct < 0:
                yield_score *= 0.45  # 虧損防雷扣分

            match = (
                yield_score * 0.45
                + q.quality_score * 0.25
                + f.outlook_score * 0.15
                + (r.risk_safety_score * 0.6 + trust_score * 0.4) * 0.15
            )
            match_int = int(np.clip(round(match), 10, 98))

            if est_yield is not None:
                reasons.insert(0, f"推算未來一年預估殖利率約 {est_yield:.2f}%（現有殖利率 {_fmt_num(q.div_yield_pct, '%')}）")
            if q.roe_pct is not None and q.roe_pct >= 12.0:
                reasons.append(f"獲利體質穩健 (ROE {q.roe_pct}%)，具持續高配息能力")
            if f.rev_accel_pct is not None and f.rev_accel_pct >= 8.0:
                reasons.append(f"近 3 月營收動能加速 ({f.rev_accel_pct:+.1f}%)，有利明年股利成長")
            if q.pe is not None and 0 < q.pe <= 16.0:
                reasons.append(f"靜態本益比僅 {q.pe:.1f}x，具高息價值防禦力")

            return ETFPredictionCandidate(
                stock_id=res.symbol.split(".")[0],
                display_name=res.display_name,
                match_score=match_int,
                primary_metric_label="預估未來殖利率",
                primary_metric_val=f"{est_yield:.2f}%" if est_yield is not None else "N/A",
                est_forward_yield=est_yield,
                dna_similarity_pct=None,
                trust_signal=trust_txt,
                reasons=reasons[:4] if reasons else ["符合高流動性與穩健配息候選條件"],
                analysis=res,
            )

        # 主動式 ETF DNA 模式（00981A / 00403A / 自訂）
        assert dna is not None
        dna_sim = self.compute_dna_similarity(res, dna)
        growth_dyn = f.outlook_score * 0.50 + d.dynamic_score * 0.50

        match = (
            dna_sim * 0.40
            + growth_dyn * 0.30
            + trust_score * 0.20
            + (q.quality_score * 0.5 + r.risk_safety_score * 0.5) * 0.10
        )
        match_int = int(np.clip(round(match), 10, 98))

        reasons.insert(0, f"與目標 ETF 持股 DNA 高度吻合（6 維特徵相似度 {dna_sim:.1f}%）")
        if f.implied_eps_growth_pct is not None and f.implied_eps_growth_pct >= 15.0:
            reasons.append(f"預估未來一年獲利高成長 ({f.implied_eps_growth_pct:+.1f}%)，契合前瞻選股邏輯")
        if f.rev_accel_pct is not None and f.rev_accel_pct >= 10.0:
            reasons.append(f"近 3 月營收顯著加速 ({f.rev_accel_pct:+.1f}%)")
        if d.rs_new_high_60d:
            reasons.append("相對大盤強弱 (RS) 創 60 日新高，為主動資金青睞標的")
        elif d.is_squeeze_breakout:
            reasons.append("波動率壓縮後帶量突破，具備起漲點火特徵")

        return ETFPredictionCandidate(
            stock_id=res.symbol.split(".")[0],
            display_name=res.display_name,
            match_score=match_int,
            primary_metric_label="持股 DNA 相似度",
            primary_metric_val=f"{dna_sim:.1f}%",
            est_forward_yield=est_yield,
            dna_similarity_pct=dna_sim,
            trust_signal=trust_txt,
            reasons=reasons[:4],
            analysis=res,
        )


# =========================================================
# v13.0 新增模組：當日績優價值佈局 Top 10（體質最強排行引擎）
# =========================================================
class QualityValueTop10Scanner:
    """
    v14.0 升級：不再用單日數據拍板，改採【前 10 日整體數據 ＋ 10 日整體籌碼 ＋ 靜態體質 ＋ 未來前瞻因子】
    進行兩階段漏斗掃描，挑出最具續航力與護城河的績優價值佈局股 Top 10。
    """

    def __init__(self, core_engine: QuantStockSelectionEngine):
        self.engine = core_engine

    @staticmethod
    def pre_filter_value_pool(
        market_df: pd.DataFrame,
        market_scope: str = "全市場（上市＋上櫃）",
        max_pe: float = 28.0,
        min_yield: float = 2.0,
        scan_limit: int = 35,
    ) -> List[str]:
        if market_df is None or market_df.empty:
            return FALLBACK_MARKET_UNIVERSE[:scan_limit]

        df = market_df.copy()
        if market_scope == "僅上市中大型股":
            twse_df = df[df["market"].isin(["上市", "核心池"])].copy()
            if len(twse_df) >= scan_limit:
                df = twse_df

        has_live_val = df["pe"].notna().sum() >= 30 and df["div_yield"].notna().sum() >= 30
        if not has_live_val:
            return df["stock_id"].head(scan_limit).tolist()

        liquid_df = df.sort_values("trade_value", ascending=False).head(260).copy()

        strict_val = liquid_df[
            liquid_df["pe"].notna()
            & (liquid_df["pe"] > 0.0)
            & (liquid_df["pe"] <= max_pe)
            & (liquid_df["div_yield"].fillna(0.0) >= min_yield)
        ].copy()

        if len(strict_val) < scan_limit:
            relaxed = liquid_df[
                liquid_df["pe"].notna()
                & (liquid_df["pe"] > 0.0)
                & (liquid_df["pe"] <= max_pe + 8.0)
            ].copy()
            cand_df = relaxed if len(relaxed) >= scan_limit else liquid_df
        else:
            cand_df = strict_val

        pe_s = cand_df["pe"].fillna(20.0).clip(lower=5.0, upper=45.0)
        pe_score = np.clip((32.0 - pe_s) / 22.0, 0.0, 1.0)
        dy_score = np.clip(cand_df["div_yield"].fillna(0.0) / 6.5, 0.0, 1.0)
        pb_s = cand_df["pb"].fillna(2.5).clip(lower=0.5, upper=10.0)
        pb_score = np.clip((5.5 - pb_s) / 4.5, 0.0, 1.0)
        liq_score = cand_df["trade_value"].rank(pct=True)

        cand_df["stage1_value_rank"] = (
            pe_score * 0.35
            + dy_score * 0.30
            + pb_score * 0.15
            + liq_score * 0.20
        )

        top_from_market = cand_df.sort_values("stage1_value_rank", ascending=False)["stock_id"].head(scan_limit).tolist()
        core_anchors = [
            sid for sid in ["2330", "2454", "2317", "2308", "2382", "2881", "2891", "2357", "3034", "2379", "2404", "3044"]
            if sid in set(liquid_df["stock_id"])
        ]
        merged = list(dict.fromkeys(top_from_market[: max(scan_limit - 6, 10)] + core_anchors + top_from_market))
        return merged[:scan_limit]

    @staticmethod
    def build_pick(
        res: ComprehensiveStockResult,
        min_quality_score: int = 68,
        min_outlook_score: int = 54,
        min_chip_10d_score: int = 50,
        max_avg_sri_10d: float = 62.0,
    ) -> ValueTopPick:
        """
        結合『靜態體質 (30%) ＋ 近 10 日籌碼健康 (25%) ＋ 未來前瞻因子 (25%) ＋ 近 10 日整體趨勢與風控 (20%)』
        取代單日數據跳動，篩出真正籌碼沉澱且具未來成長性的績優價值佈局股。
        """
        q = res.static_quality
        f = res.forward_outlook
        td = res.ten_day_metrics

        val_10d_raw = (
            q.quality_score * 0.30
            + td.chip_10d_score * 0.25
            + f.outlook_score * 0.25
            + td.trend_10d_score * 0.20
        )
        value_10d_score = int(np.clip(round(val_10d_raw), 10, 98))

        is_profitable = (q.roe_pct is None or q.roe_pct > 0.0) and (q.pe is None or q.pe > 0.0)
        is_strict = (
            is_profitable
            and q.quality_score >= min_quality_score
            and f.outlook_score >= min_outlook_score
            and td.chip_10d_score >= min_chip_10d_score
            and td.avg_sri_risk_10d <= max_avg_sri_10d
            and value_10d_score >= 64
        )

        if is_strict:
            if td.chip_10d_score >= 65 and f.outlook_score >= 65:
                t_badge, t_cls = "💎 10日體質×籌碼×前瞻全達標", "badge-green"
            else:
                t_badge, t_cls = "💎 10日績優價值達標", "badge-blue"
        else:
            t_badge, t_cls = "🛡️ 10日高體質候補", "badge-yellow"

        highlights: List[str] = [f"近 10 日整體：{td.summary_note}"]
        if q.strengths:
            highlights.append(f"靜態護城河：{q.strengths[0]}")
        if f.implied_eps_growth_pct is not None and f.implied_eps_growth_pct >= 10.0:
            highlights.append(f"未來因子：預估未來一年獲利成長 {f.implied_eps_growth_pct:+.1f}%（前瞻 {f.outlook_score} 分）")
        elif f.rev_accel_pct is not None and f.rev_accel_pct >= 6.0:
            highlights.append(f"未來因子：近 3 月營收較年均加速 {f.rev_accel_pct:+.1f}%（前瞻 {f.outlook_score} 分）")
        else:
            highlights.append(f"未來因子：前瞻綜合評分 {f.outlook_score} 分（總經領先 {f.macro_forward_score} 分）")

        return ValueTopPick(
            stock_id=res.symbol.split(".")[0],
            display_name=res.display_name,
            is_strict_qualified=is_strict,
            tier_badge=t_badge,
            tier_badge_cls=t_cls,
            value_10d_score=value_10d_score,
            quality_score=q.quality_score,
            chip_10d_score=td.chip_10d_score,
            outlook_score=f.outlook_score,
            trend_10d_score=td.trend_10d_score,
            total_score=res.total_score,
            highlights=highlights[:4],
            analysis=res,
        )

    def run_top10_scan(
        self,
        market_df: pd.DataFrame,
        market_scope: str = "全市場（上市＋上櫃）",
        max_pe: float = 28.0,
        min_yield: float = 2.0,
        scan_limit: int = 35,
        min_quality_score: int = 68,
        min_outlook_score: int = 54,
        min_chip_10d_score: int = 50,
        sort_by: str = "10日多維綜合分（體質＋10日籌碼＋未來因子）",
        progress_cb=None,
    ) -> Tuple[List[ValueTopPick], List[ValueTopPick]]:
        shortlist = self.pre_filter_value_pool(
            market_df=market_df,
            market_scope=market_scope,
            max_pe=max_pe,
            min_yield=min_yield,
            scan_limit=scan_limit,
        )

        picks: List[ValueTopPick] = []
        total_n = max(len(shortlist), 1)
        for idx, tid in enumerate(shortlist):
            if progress_cb:
                progress_cb(idx + 1, total_n, tid)
            try:
                res = self.engine.run_analysis(tid, lookback_days=25, fast_batch=True)
                if res.static_quality.roe_pct is not None and res.static_quality.roe_pct < 0:
                    continue
                pick = self.build_pick(
                    res,
                    min_quality_score=min_quality_score,
                    min_outlook_score=min_outlook_score,
                    min_chip_10d_score=min_chip_10d_score,
                )
                picks.append(pick)
            except Exception:
                continue

        if sort_by == "靜態體質分數優先（需符合10日達標）":
            picks.sort(
                key=lambda p: (
                    1 if p.is_strict_qualified else 0,
                    p.quality_score,
                    p.value_10d_score,
                    p.outlook_score,
                ),
                reverse=True,
            )
        else:
            picks.sort(
                key=lambda p: (
                    1 if p.is_strict_qualified else 0,
                    p.value_10d_score,
                    p.quality_score,
                    p.chip_10d_score,
                ),
                reverse=True,
            )
        return picks[:10], picks


# =========================================================
# v14.0 新增模組：單股診斷報告匯出器（HTML / Markdown / CSV，零額外套件依賴）
# =========================================================
def _build_inline_price_svg(hist_df: pd.DataFrame, target_p: float, stop_p: float) -> str:
    """產生可離線顯示與列印的精簡 SVG 股價＋20日均價走勢圖（供 HTML 報告內嵌）"""
    if hist_df is None or len(hist_df) < 5:
        return ""
    df_sub = hist_df.tail(45).copy()
    closes = pd.to_numeric(df_sub["close"], errors="coerce").ffill().bfill().values
    vwaps = pd.to_numeric(df_sub.get("vwap_20", df_sub["close"]), errors="coerce").ffill().bfill().values
    dates = [d.strftime("%m/%d") for d in df_sub.index]

    w, h = 760, 220
    pad_l, pad_r, pad_t, pad_b = 52, 24, 18, 28
    plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b

    all_vals = np.concatenate([closes, vwaps, [target_p, stop_p]])
    all_vals = all_vals[np.isfinite(all_vals)]
    ymin, ymax = float(np.min(all_vals)), float(np.max(all_vals))
    if ymax - ymin < 1e-6:
        ymax = ymin + 1.0
    margin = (ymax - ymin) * 0.08
    ymin, ymax = ymin - margin, ymax + margin

    def _x(i: int) -> float:
        return pad_l + (i / max(len(closes) - 1, 1)) * plot_w

    def _y(val: float) -> float:
        return pad_t + (1.0 - (val - ymin) / (ymax - ymin)) * plot_h

    close_pts = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(closes))
    vwap_pts = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(vwaps))
    y_tgt = _y(target_p)
    y_stp = _y(stop_p)

    # 3 horizontal grid ticks
    grid_svg = []
    for frac in [0.0, 0.5, 1.0]:
        val = ymin + frac * (ymax - ymin)
        yg = _y(val)
        grid_svg.append(f'<line x1="{pad_l}" y1="{yg:.1f}" x2="{w - pad_r}" y2="{yg:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        grid_svg.append(f'<text x="{pad_l - 6}" y="{yg + 4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{val:.1f}</text>')

    date_ticks = [0, len(dates) // 2, len(dates) - 1]
    x_labels = "".join(
        f'<text x="{_x(i):.1f}" y="{h - 8}" text-anchor="middle" font-size="10" fill="#6b7280">{dates[i]}</text>'
        for i in dict.fromkeys(date_ticks)
    )

    return f"""
    <svg viewBox="0 0 {w} {h}" style="width:100%; height:auto; background:#fafafa; border:1px solid #e5e7eb; border-radius:8px;">
        {''.join(grid_svg)}
        <line x1="{pad_l}" y1="{y_tgt:.1f}" x2="{w - pad_r}" y2="{y_tgt:.1f}" stroke="#16a34a" stroke-width="1.2" stroke-dasharray="4,4"/>
        <text x="{w - pad_r - 4}" y="{max(y_tgt - 4, 12):.1f}" text-anchor="end" font-size="10" fill="#16a34a">波段目標 {target_p:.1f}</text>
        <line x1="{pad_l}" y1="{y_stp:.1f}" x2="{w - pad_r}" y2="{y_stp:.1f}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="5,3"/>
        <text x="{w - pad_r - 4}" y="{min(y_stp + 12, h - pad_b):.1f}" text-anchor="end" font-size="10" fill="#dc2626">風控防守 {stop_p:.1f}</text>
        <polyline fill="none" stroke="#9ca3af" stroke-width="1.6" stroke-dasharray="4,3" points="{vwap_pts}"/>
        <polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="{close_pts}"/>
        {x_labels}
    </svg>
    <div style="font-size:11px; color:#6b7280; margin-top:4px;">藍實線：收盤價 ｜ 灰虛線：20日典型價均線(VWAP) ｜ 綠點線：波段目標價 ｜ 紅虛線：風控防守價（近 45 交易日）</div>
    """


def build_single_stock_markdown_report(res: ComprehensiveStockResult) -> str:
    """產出結構化單股體質診斷 Markdown 報告 (.md)"""
    q = res.static_quality
    d = res.dynamic_momentum
    f = res.forward_outlook
    r = res.risk_control
    td = res.ten_day_metrics
    adv = res.brief_advice
    _, g_label, _, _ = get_selection_grade(res.total_score)
    tgt_pct = (res.target_p / res.close - 1.0) * 100.0
    stop_pct = (res.stop_p / res.close - 1.0) * 100.0
    ms = r.macro_snapshot

    lines = [
        f"# {res.display_name} 量化體質與前瞻診斷報告",
        f"> 基準日：{res.date} ｜ 最新收盤價：**{res.close} 元** ｜ 定位：**{res.action_tag}** ｜ 評級：**{g_label}**",
        "",
        "## 一、核心總評與情境簡短建議",
        f"- **綜合選股總分**：**{res.total_score} / 100**（靜態體質 {q.quality_score} × 25% ＋ 動態動能 {d.dynamic_score} × 30% ＋ 未來前瞻 {f.outlook_score} × 25% ＋ 風控安全 {r.risk_safety_score} × 20%）",
        f"- **診斷劇本**：**{adv.archetype_title}**",
        f"- **一句話定調**：{adv.one_liner}",
        f"- **最大優勢**：{adv.key_edge}",
        f"- **最大牽制**：{adv.main_bottleneck}",
        f"- **操作節奏**：{adv.action_playbook}",
        "",
        "## 二、關鍵操作價位參考",
        "| 項目 | 參考價位 | 備註 |",
        "| :--- | :--- | :--- |",
        f"| 建議觀察布局區 | {res.entry_zone_low:.1f} ~ {res.entry_zone_high:.1f} 元 | 結合 20 日均價與 ATR 回測空間 |",
        f"| 波段目標價 | {res.target_p:.1f} 元 ({tgt_pct:+.1f}%) | 依綜合分數與波動率推估 |",
        f"| 風控防守價 | {res.stop_p:.1f} 元 ({stop_pct:+.1f}%) | 跌破建議執行紀律減碼／停損 |",
        "",
        "## 三、近 10 個交易日整體數據與籌碼體檢",
        f"- **10 日綜合摘要**：{td.summary_note}",
        f"- **10 日籌碼健康分**：{td.chip_10d_score} / 100 ｜ **10 日整體趨勢穩健分**：{td.trend_10d_score} / 100",
        f"- **10 日平均選股分**：{td.avg_select_score_10d:.1f} ｜ **10 日平均風險 (SRI)**：{td.avg_sri_risk_10d:.1f}",
        f"- **10 日土洋買超佔量比**：{_fmt_num(td.smart_10d_vol_ratio, '%', signed=True)} ｜ **10 日融資變動**：{_fmt_num(td.margin_10d_chg_pct, '%', signed=True)}",
        "",
        f"## 四、靜態體質因子（{q.quality_score} / 100｜{q.rating}）",
        "| ROE | 營業利益率 | 營收年增率 | 靜態本益比 (PE) | 淨值比 (PB) | 現金殖利率 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| {_fmt_num(q.roe_pct, '%')} | {_fmt_num(q.op_margin_pct, '%')} | {_fmt_num(q.rev_growth_pct, '%', signed=True)} | {_fmt_num(q.pe, 'x')} | {_fmt_num(q.pb, 'x')} | {_fmt_num(q.div_yield_pct, '%')} |",
        *[f"- ✅ {s}" for s in q.strengths],
        *[f"- ⚠️ {w}" for w in q.warnings],
        "",
        f"## 五、未來前瞻因子（{f.outlook_score} / 100｜{f.rating}）",
        f"- 預估未來一年獲利成長：**{_fmt_num(f.implied_eps_growth_pct, '%', signed=True)}**（Forward PE {_fmt_num(f.forward_pe, 'x')} vs Trailing PE {_fmt_num(f.trailing_pe, 'x')}）",
        f"- 外資共識目標價空間：**{_fmt_num(f.target_upside_pct, '%', signed=True)}**（目標價 {_fmt_num(f.target_mean_price, ' 元')}）",
        f"- 近 3 月營收動能加速（vs 年均）：**{_fmt_num(f.rev_accel_pct, '%', signed=True)}**",
        f"- 全球總經領先預期分：**{f.macro_forward_score} / 100**",
        *[f"- 🚀 {s}" for s in f.strengths],
        *[f"- 🌐 {m}" for m in f.macro_highlights],
        *[f"- ⚠️ {w}" for w in f.warnings],
        "",
        f"## 六、動態動能與籌碼結構（{d.dynamic_score} / 100｜{d.rating}）",
        f"- 相對大盤強弱 (RS 距 20 日均線)：{_fmt_num(d.rs_vs_ma20_pct, '%', signed=True)}（60日新高：{'是' if d.rs_new_high_60d else '否'}）",
        f"- 波動率壓縮比 (10日/60日 ATR)：{_fmt_num(d.vol_squeeze_ratio, 'x')} ｜ 60 日 Beta：{d.rolling_beta_60d:.2f}",
        f"- 籌碼結構：{d.pain_status}（{d.pain_note}）",
        f"- 逆風抗跌：{d.downside_note}",
        *[f"- ⚡ {s}" for s in d.signals],
        "",
        f"## 七、風控安全邊際與全球總經快照（風控安全分 {r.risk_safety_score} / 100）",
        f"- 個股風險 (SRI)：{r.sri_risk} / 100（3 日斜率 {r.sri_velocity_3d:+.1f}｜{r.velocity_tag}） ｜ 大盤風險 (MRI)：{r.mri_risk} / 100",
        f"- 費半(10日)：{_fmt_num(ms.get('SOX_10D'), '%', signed=True)} ｜ 納指(10日)：{_fmt_num(ms.get('NDX_10D'), '%', signed=True)} ｜ 10年美債：{_fmt_num(ms.get('TNX'), '%')} ｜ VIX：{_fmt_num(ms.get('VIX'), '')}",
        f"- 黃金(10日)：{_fmt_num(ms.get('GOLD_10D'), '%', signed=True)} ｜ 原油(10日)：{_fmt_num(ms.get('OIL_10D'), '%', signed=True)} ｜ 比特幣(10日)：{_fmt_num(ms.get('BTC_10D'), '%', signed=True)}",
    ]
    return "\n".join(lines)


def build_single_stock_html_report(res: ComprehensiveStockResult) -> str:
    """產出獨立、列印友善（一鍵存 PDF）的專業單股體質診斷 HTML 報告"""
    esc = html_lib.escape
    q = res.static_quality
    d = res.dynamic_momentum
    f = res.forward_outlook
    r = res.risk_control
    td = res.ten_day_metrics
    adv = res.brief_advice
    _, g_label, _, _ = get_selection_grade(res.total_score)
    tgt_pct = (res.target_p / res.close - 1.0) * 100.0
    stop_pct = (res.stop_p / res.close - 1.0) * 100.0
    ms = r.macro_snapshot
    svg_chart = _build_inline_price_svg(res.hist_df, res.target_p, res.stop_p)
    gen_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    q_bullets = "".join(f"<li>✅ {esc(s)}</li>" for s in q.strengths) + "".join(f"<li>⚠️ {esc(w)}</li>" for w in q.warnings)
    f_bullets = (
        "".join(f"<li>🚀 {esc(s)}</li>" for s in f.strengths)
        + "".join(f"<li>🌐 <b>總經前瞻：</b>{esc(m)}</li>" for m in f.macro_highlights)
        + "".join(f"<li>⚠️ {esc(w)}</li>" for w in f.warnings)
    )
    d_bullets = (
        "".join(f"<li>⚡ {esc(s)}</li>" for s in d.signals)
        + f"<li><b>籌碼結構：</b>{esc(d.pain_status)} — {esc(d.pain_note)}</li>"
        + f"<li><b>逆風韌性：</b>{esc(d.downside_note)}</li>"
    )

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{esc(res.display_name)} 量化體質診斷報告 ({esc(res.date)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Noto Sans TC", "Microsoft JhengHei", sans-serif; background:#f3f4f6; color:#111827; margin:0; padding:24px; line-height:1.6; }}
  .page {{ max-width:860px; margin:0 auto; background:#ffffff; border-radius:14px; padding:28px 34px; box-shadow:0 4px 20px rgba(0,0,0,0.06); }}
  .top-bar {{ display:flex; justify-content:space-between; align-items:flex-start; border-bottom:2px solid #e5e7eb; padding-bottom:14px; margin-bottom:18px; flex-wrap:wrap; gap:10px; }}
  .title {{ font-size:24px; font-weight:800; margin:0; color:#0f172a; }}
  .sub {{ font-size:13px; color:#64748b; margin-top:4px; }}
  .print-btn {{ background:#2563eb; color:#fff; border:none; border-radius:8px; padding:8px 16px; font-size:13px; font-weight:600; cursor:pointer; }}
  .print-btn:hover {{ background:#1d4ed8; }}
  .badge {{ display:inline-block; background:#dbeafe; color:#1d4ed8; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; margin-left:6px; vertical-align:middle; }}
  .grid4 {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin:14px 0; }}
  .grid3 {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; margin:14px 0; }}
  .box {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px; text-align:center; }}
  .b-lbl {{ font-size:11px; color:#64748b; }}
  .b-val {{ font-size:20px; font-weight:800; color:#0f172a; margin:2px 0; }}
  .b-sub {{ font-size:11px; color:#64748b; }}
  .advice {{ background:#f0f9ff; border-left:4px solid #0284c7; border-radius:8px; padding:14px 16px; margin:16px 0; }}
  .advice h3 {{ margin:0 0 6px 0; font-size:15px; color:#0369a1; }}
  .advice p {{ margin:4px 0; font-size:13.5px; }}
  h2 {{ font-size:16px; color:#1e293b; border-left:4px solid #3b82f6; padding-left:10px; margin:22px 0 10px 0; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin:8px 0 12px 0; }}
  th, td {{ border:1px solid #e2e8f0; padding:8px 10px; text-align:center; }}
  th {{ background:#f1f5f9; color:#334155; font-weight:700; }}
  ul {{ margin:6px 0 0 0; padding-left:18px; font-size:13.5px; color:#334155; }}
  li {{ margin-bottom:4px; }}
  .footer {{ margin-top:24px; padding-top:12px; border-top:1px solid #e5e7eb; font-size:11.5px; color:#94a3b8; text-align:center; }}
  @media print {{
    body {{ background:#fff; padding:0; }}
    .page {{ box-shadow:none; padding:12px; max-width:100%; }}
    .print-btn {{ display:none; }}
  }}
  @media (max-width:640px) {{
    .grid4, .grid3 {{ grid-template-columns:repeat(2, 1fr); }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="top-bar">
    <div>
      <h1 class="title">{esc(res.display_name)} <span class="badge">{esc(res.action_tag)}</span></h1>
      <div class="sub">基準日：{esc(res.date)} ｜ 收盤價：<b>{res.close:.2f} 元</b> ｜ 綜合評級：<b>{esc(g_label)}</b>（{res.total_score} / 100）</div>
    </div>
    <button class="print-btn" onclick="window.print()">🖨️ 列印 / 另存 PDF</button>
  </div>

  <div class="advice">
    <h3>💡 診斷劇本：{esc(adv.archetype_title)}</h3>
    <p><b>一句話定調：</b>{esc(adv.one_liner)}</p>
    <p><b>最大優勢：</b>{esc(adv.key_edge)}</p>
    <p><b>最大牽制：</b>{esc(adv.main_bottleneck)}</p>
    <p><b>操作節奏：</b>{esc(adv.action_playbook)}</p>
  </div>

  <div class="grid4">
    <div class="box"><div class="b-lbl">🏛️ 靜態體質 (25%)</div><div class="b-val" style="color:#2563eb;">{q.quality_score}</div><div class="b-sub">{esc(q.rating)}</div></div>
    <div class="box"><div class="b-lbl">⚡ 動態動能 (30%)</div><div class="b-val" style="color:#7c3aed;">{d.dynamic_score}</div><div class="b-sub">{esc(d.rating)}</div></div>
    <div class="box"><div class="b-lbl">🔮 未來前瞻 (25%)</div><div class="b-val" style="color:#16a34a;">{f.outlook_score}</div><div class="b-sub">{esc(f.rating)}</div></div>
    <div class="box"><div class="b-lbl">🛡️ 風控安全 (20%)</div><div class="b-val" style="color:#d97706;">{r.risk_safety_score}</div><div class="b-sub">個股風險 SRI {r.sri_risk}</div></div>
  </div>

  <div class="grid3">
    <div class="box"><div class="b-lbl">🎯 建議觀察布局區</div><div class="b-val" style="font-size:17px;color:#2563eb;">{res.entry_zone_low:.1f} ~ {res.entry_zone_high:.1f} 元</div><div class="b-sub">20日均價與 ATR 回測區</div></div>
    <div class="box"><div class="b-lbl">📈 波段目標價</div><div class="b-val" style="font-size:17px;color:#16a34a;">{res.target_p:.1f} 元 ({tgt_pct:+.1f}%)</div><div class="b-sub">依總分與波動率推估</div></div>
    <div class="box"><div class="b-lbl">🛡️ 風控防守價</div><div class="b-val" style="font-size:17px;color:#dc2626;">{res.stop_p:.1f} 元 ({stop_pct:+.1f}%)</div><div class="b-sub">紀律停損／減碼防線</div></div>
  </div>

  <h2>一、近 45 日價格與 20 日均價走勢</h2>
  {svg_chart}

  <h2>二、前 10 個交易日整體數據與籌碼體檢</h2>
  <table>
    <tr><th>10日漲跌幅</th><th>10日均選股分</th><th>10日均風險 SRI</th><th>10日站穩均價</th><th>10日籌碼分</th><th>10日土洋佔量比</th><th>10日融資變動</th></tr>
    <tr>
      <td>{esc(_fmt_num(td.ret_10d_pct, '%', signed=True))}</td>
      <td>{td.avg_select_score_10d:.1f}</td>
      <td>{td.avg_sri_risk_10d:.1f}</td>
      <td>{td.above_vwap_days_10d} / 10 天</td>
      <td><b>{td.chip_10d_score}</b></td>
      <td>{esc(_fmt_num(td.smart_10d_vol_ratio, '%', signed=True))}</td>
      <td>{esc(_fmt_num(td.margin_10d_chg_pct, '%', signed=True))}</td>
    </tr>
  </table>
  <p style="font-size:13px; color:#475569; margin-top:4px;">摘要：{esc(td.summary_note)}</p>

  <h2>三、靜態體質護城河（{q.quality_score} / 100｜來源：{esc(q.source_note)}）</h2>
  <table>
    <tr><th>ROE 報酬率</th><th>營業利益率</th><th>營收年增率</th><th>靜態本益比 PE</th><th>淨值比 PB</th><th>現金殖利率</th></tr>
    <tr>
      <td>{esc(_fmt_num(q.roe_pct, '%'))}</td>
      <td>{esc(_fmt_num(q.op_margin_pct, '%'))}</td>
      <td>{esc(_fmt_num(q.rev_growth_pct, '%', signed=True))}</td>
      <td>{esc(_fmt_num(q.pe, 'x'))}</td>
      <td>{esc(_fmt_num(q.pb, 'x'))}</td>
      <td>{esc(_fmt_num(q.div_yield_pct, '%'))}</td>
    </tr>
  </table>
  <ul>{q_bullets}</ul>

  <h2>四、未來前瞻因子（{f.outlook_score} / 100｜個股前瞻 {f.stock_forward_score} ／ 總經領先 {f.macro_forward_score}）</h2>
  <table>
    <tr><th>預估獲利成長</th><th>Forward / Trailing PE</th><th>外資目標價空間</th><th>近3月營收加速</th></tr>
    <tr>
      <td>{esc(_fmt_num(f.implied_eps_growth_pct, '%', signed=True))}</td>
      <td>{esc(_fmt_num(f.forward_pe, 'x'))} / {esc(_fmt_num(f.trailing_pe, 'x'))}</td>
      <td>{esc(_fmt_num(f.target_upside_pct, '%', signed=True))} ({esc(_fmt_num(f.target_mean_price, '元'))})</td>
      <td>{esc(_fmt_num(f.rev_accel_pct, '%', signed=True))}</td>
    </tr>
  </table>
  <ul>{f_bullets}</ul>

  <h2>五、動態動能與籌碼結構（{d.dynamic_score} / 100｜60日 Beta {d.rolling_beta_60d:.2f}）</h2>
  <ul>{d_bullets}</ul>

  <h2>六、全球總經與風控快照（MRI {r.mri_risk} ／ SRI {r.sri_risk}）</h2>
  <table>
    <tr><th>費半 (10日)</th><th>納指 (10日)</th><th>10年美債</th><th>VIX 恐慌</th><th>黃金 (10日)</th><th>原油 (10日)</th><th>比特幣 (10日)</th></tr>
    <tr>
      <td>{esc(_fmt_num(ms.get('SOX_10D'), '%', signed=True))}</td>
      <td>{esc(_fmt_num(ms.get('NDX_10D'), '%', signed=True))}</td>
      <td>{esc(_fmt_num(ms.get('TNX'), '%'))}</td>
      <td>{esc(_fmt_num(ms.get('VIX'), ''))}</td>
      <td>{esc(_fmt_num(ms.get('GOLD_10D'), '%', signed=True))}</td>
      <td>{esc(_fmt_num(ms.get('OIL_10D'), '%', signed=True))}</td>
      <td>{esc(_fmt_num(ms.get('BTC_10D'), '%', signed=True))}</td>
    </tr>
  </table>

  <div class="footer">台股量化選股與體質分析引擎 v15.0 自動產出 ｜ 報告產生時間：{gen_ts}</div>
</div>
</body>
</html>"""


def build_single_stock_csv_report(res: ComprehensiveStockResult) -> bytes:
    """匯出單股近 30 日診斷歷史序列 CSV (UTF-8 BOM)"""
    df_tmp = res.hist_df.tail(30).copy()
    df_tmp.index.name = "date"
    df_out = df_tmp.reset_index()
    df_out["date"] = pd.to_datetime(df_out["date"]).dt.strftime("%Y-%m-%d")
    df_out.rename(
        columns={
            "date": "交易日",
            "close": "收盤價",
            "vwap_20": "20日均價(VWAP)",
            "select_score": "選股綜合分",
            "sri_risk": "個股風險(SRI)",
            "mri_risk": "大盤風險(MRI)",
        },
        inplace=True,
    )
    return df_out.to_csv(index=False).encode("utf-8-sig")



# =========================================================
# v15.0 新增模組：行動版全市場即時看板（首頁 / 法人 / 融資 / 期貨 / 熱力圖 / 籌碼連買篩選 / 主動ETF）
# =========================================================
GLOBAL_QUOTES_SPEC: List[Tuple[str, str, str, int, bool]] = [
    # (顯示名稱, Yahoo代號, 後綴, 小數位, 是否高光邊框)
    ("🇹🇼 加權指數", "^TWII", "", 2, True),
    ("🇹🇼 櫃買指數", "^TWOII", "", 2, True),
    ("🇺🇸 那斯達克期貨", "NQ=F", "", 2, False),
    ("🇺🇸 S&P 500 期貨", "ES=F", "", 2, False),
    ("🇺🇸 道瓊期貨", "YM=F", "", 2, False),
    ("🇯🇵 日經 225", "^N225", "", 2, False),
    ("🇰🇷 韓國綜合", "^KS11", "", 2, False),
    ("🇭🇰 恆生指數", "^HSI", "", 2, False),
    ("🇺🇸 台積電 ADR", "TSM", "", 2, False),
    ("🇺🇸 費城半導體", "^SOX", "", 2, False),
    ("🇺🇸 那斯達克", "^IXIC", "", 2, False),
    ("💱 美元 / 台幣", "TWD=X", "", 3, False),
    ("😱 VIX 恐慌", "^VIX", "", 2, False),
    ("🥇 黃金期貨", "GC=F", "", 2, False),
    ("₿ 比特幣 BTC", "BTC-USD", "", 0, False),
    ("🛢️ WTI 原油", "CL=F", "", 2, False),
    ("🛢️ 布蘭特原油", "BZ=F", "", 2, False),
    ("💵 美債5年利率", "^FVX", "%", 3, False),
    ("💵 美債10年利率", "^TNX", "%", 3, False),
    ("💵 美債30年利率", "^TYX", "%", 3, False),
]

ACTIVE_ETF_SHOWCASE: List[Dict] = [
    {
        "code": "00981A",
        "name": "統一增長",
        "preset_key": "00981A 主動式科技成長 ETF（DNA 逆向模仿）",
        "style": "科技成長／AI核心",
        "default_holdings": "2330, 2454, 2382, 2308, 6669, 3017, 2383, 2345, 2059, 3653, 2368, 6223",
    },
    {
        "code": "00406A",
        "name": "中信收益",
        "preset_key": "00403A / 自訂主動式 ETF（均衡成長＋高息 DNA 模仿）",
        "style": "高息價值／穩健配置",
        "default_holdings": "2330, 2454, 2881, 2891, 2882, 2317, 2357, 3034, 2379, 2603, 2382, 3711",
    },
    {
        "code": "00403A",
        "name": "統一升級50",
        "preset_key": "00403A / 自訂主動式 ETF（均衡成長＋高息 DNA 模仿）",
        "style": "市值龍頭／產業升級",
        "default_holdings": "2330, 2317, 2454, 2308, 2881, 2891, 2383, 3017, 2345, 2404, 3044, 2449",
    },
    {
        "code": "00991A",
        "name": "復華未來50",
        "preset_key": "00981A 主動式科技成長 ETF（DNA 逆向模仿）",
        "style": "前瞻趨勢／高彈性成長",
        "default_holdings": "2330, 2454, 2382, 6669, 3661, 5274, 3017, 3324, 2383, 6274, 2345, 2360",
    },
    {
        "code": "00982A",
        "name": "群益強棒",
        "preset_key": "00981A 主動式科技成長 ETF（DNA 逆向模仿）",
        "style": "動能強勢／主流輪動",
        "default_holdings": "2330, 2317, 2382, 3231, 3017, 2368, 2383, 2449, 3711, 2308, 1519, 2404",
    },
    {
        "code": "00980A",
        "name": "野村優選",
        "preset_key": "00403A / 自訂主動式 ETF（均衡成長＋高息 DNA 模仿）",
        "style": "基本面護城河精選",
        "default_holdings": "2330, 2454, 2308, 2395, 2059, 3008, 2379, 2881, 2886, 1216, 2912, 2345",
    },
]

TECH_THEME_GROUPS: Dict[str, List[str]] = {
    "AI 伺服器": ["2382", "3231", "6669", "2317", "2376", "2356", "2357"],
    "銅箔基板 PCB": ["2383", "6274", "2368", "3044", "3037", "8046", "2313", "4958"],
    "散熱模組": ["3017", "3324", "3653", "2421", "3013"],
    "先進封裝設備": ["3131", "3583", "6187", "2404", "6196", "6139", "2360"],
    "IC 設計": ["2454", "3034", "2379", "3661", "5274", "3443", "3529", "2458"],
    "晶圓與封測": ["2330", "2303", "3711", "2449", "6239", "6223", "6515"],
    "網通與電源": ["2345", "2308", "2301", "6285", "2385"],
    "重電與綠能": ["1519", "1513", "1503", "1504", "2371"],
    "金融權值": ["2881", "2882", "2891", "2886", "2884", "2885", "2890", "2892"],
    "航運雙雄": ["2603", "2609", "2615", "2618", "2610"],
    "記憶體族群": ["8299", "2408", "2344", "2337", "3260"],
    "軸承與光學": ["3376", "6805", "3008", "2059", "6176"],
}

US_SECTOR_ETFS: List[Tuple[str, str]] = [
    ("科技 XLK", "XLK"),
    ("半導體 SOXX", "SOXX"),
    ("金融 XLF", "XLF"),
    ("能源 XLE", "XLE"),
    ("醫療 XLV", "XLV"),
    ("工業 XLI", "XLI"),
    ("非必需消費 XLY", "XLY"),
    ("必需消費 XLP", "XLP"),
    ("通訊服務 XLC", "XLC"),
    ("原物料 XLB", "XLB"),
    ("公用事業 XLU", "XLU"),
    ("房地產 XLRE", "XLRE"),
]


def _tw_color_cls(val: Optional[float]) -> str:
    """台股紅漲綠跌 CSS 類別"""
    if val is None or pd.isna(val) or abs(val) < 1e-9:
        return "tw-flat"
    return "tw-up" if val > 0 else "tw-down"


def _tw_color_hex(val: Optional[float]) -> str:
    """台股紅漲綠跌色碼"""
    if val is None or pd.isna(val) or abs(val) < 1e-9:
        return "#94a3b8"
    return "#ff5c5c" if val > 0 else "#2ecc71"


def _build_mini_sparkline_svg(values: List[float], color: str) -> str:
    """產生與截圖同款的精簡迷你折線圖 SVG（含微透明漸層陰影）"""
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if len(clean) < 2:
        return ""
    w, h = 76, 34
    pad = 3
    vmin, vmax = min(clean), max(clean)
    span = vmax - vmin if (vmax - vmin) > 1e-9 else 1.0

    pts = []
    for i, v in enumerate(clean):
        x = pad + (i / (len(clean) - 1)) * (w - 2 * pad)
        y = pad + (1.0 - (v - vmin) / span) * (h - 2 * pad)
        pts.append((x, y))

    poly_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area_str = f"{pts[0][0]:.1f},{h} " + poly_str + f" {pts[-1][0]:.1f},{h}"
    fill_rgba = "rgba(255,92,92,0.16)" if color == "#ff5c5c" else ("rgba(46,204,113,0.16)" if color == "#2ecc71" else "rgba(148,163,184,0.12)")

    return (
        f'<svg class="spark-svg" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'
        f'<polygon points="{area_str}" fill="{fill_rgba}" />'
        f'<polyline fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" points="{poly_str}" />'
        f'</svg>'
    )


@st.cache_data(ttl=600, show_spinner=False)
def fetch_global_sparkline_quotes() -> List[Dict]:
    """批次擷取首頁 20 項台股與國際重點指標＋近 20 筆走勢（供迷你折線圖渲染）"""
    symbols = [item[1] for item in GLOBAL_QUOTES_SPEC]
    raw_df = pd.DataFrame()
    try:
        raw_df = yf.download(
            tickers=symbols,
            period="1mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception:
        raw_df = pd.DataFrame()

    results: List[Dict] = []
    for label, sym, suffix, dec, hl in GLOBAL_QUOTES_SPEC:
        series = pd.Series(dtype=float)
        try:
            if not raw_df.empty:
                if isinstance(raw_df.columns, pd.MultiIndex) and sym in raw_df.columns.get_level_values(0):
                    sub = raw_df[sym]
                    if "Close" in sub.columns:
                        series = pd.to_numeric(sub["Close"], errors="coerce").dropna()
                elif "Close" in raw_df.columns and len(symbols) == 1:
                    series = pd.to_numeric(raw_df["Close"], errors="coerce").dropna()
        except Exception:
            series = pd.Series(dtype=float)

        if series.empty:
            # 單支備援抓取
            try:
                d_one = yf.Ticker(sym).history(period="1mo")
                if d_one is not None and not d_one.empty and "Close" in d_one.columns:
                    series = pd.to_numeric(d_one["Close"], errors="coerce").dropna()
            except Exception:
                pass

        if len(series) >= 1:
            # 美債殖利率在 yfinance 上偶爾為 10 倍數值（如 42.3 代表 4.23%），自動正規化
            if sym in ("^FVX", "^TNX", "^TYX") and float(series.median()) > 15.0:
                series = series / 10.0
            last_val = float(series.iloc[-1])
            prev_val = float(series.iloc[-2]) if len(series) >= 2 else last_val
            chg = last_val - prev_val
            chg_pct = (chg / prev_val * 100.0) if abs(prev_val) > 1e-9 else 0.0
            ts_str = pd.to_datetime(series.index[-1]).strftime("%m/%d")
            spark_vals = series.tail(18).tolist()
        else:
            last_val, chg, chg_pct, ts_str, spark_vals = None, None, None, "--/--", []

        results.append(
            {
                "label": label,
                "symbol": sym,
                "suffix": suffix,
                "dec": dec,
                "highlight": hl,
                "price": last_val,
                "chg": chg,
                "chg_pct": chg_pct,
                "ts": ts_str,
                "spark": spark_vals,
            }
        )
    return results


@st.cache_data(ttl=1200, show_spinner=False)
def fetch_twse_institutional_summary(market_type: str, token: str) -> Dict:
    """
    取得「三大法人買賣超」總覽與近 15 日趨勢：
    - 上市 (TWSE)：優先呼叫證交所官方 BFI82U，並搭配 FinMind 補齊 15 日歷史走勢
    - 上櫃 (TPEx)：呼叫櫃買中心 / FinMind 補齊
    """
    today = datetime.date.today()
    fm_start = (today - datetime.timedelta(days=45)).strftime("%Y-%m-%d")
    end_str = (today + datetime.timedelta(days=1)).strftime("%Y-%m-%d")

    summary: Dict = {
        "date": today.strftime("%Y/%m/%d"),
        "source": "TWSE 官方",
        "items": {},
        "total": None,
        "history_df": pd.DataFrame(),
    }

    headers = {"User-Agent": "Mozilla/5.0"}

    # 1. 優先嘗試證交所官方 BFI82U（上市）
    if market_type == "上市 (TWSE)":
        for back_d in range(0, 7):
            q_day = today - datetime.timedelta(days=back_d)
            if q_day.weekday() >= 5:
                continue
            ymd = q_day.strftime("%Y%m%d")
            try:
                r = requests.get(
                    "https://www.twse.com.tw/rwd/zh/fund/BFI82U",
                    params={"response": "json", "dayDate": ymd, "type": "day"},
                    timeout=8,
                    headers=headers,
                )
                if r.status_code == 200:
                    j = r.json()
                    if j.get("stat") == "OK" and j.get("data"):
                        parsed = {}
                        tot_row = None
                        for row in j["data"]:
                            nm = str(row[0]).strip()
                            b = (_safe_float(row[1]) or 0.0) / 1e8
                            s = (_safe_float(row[2]) or 0.0) / 1e8
                            net = (_safe_float(row[3]) or 0.0) / 1e8
                            if "外資及陸資(不含" in nm or nm == "外資及陸資":
                                parsed["外資及陸資"] = {"buy": b, "sell": s, "net": net}
                            elif "投信" in nm:
                                parsed["投信"] = {"buy": b, "sell": s, "net": net}
                            elif "自營商(自行" in nm:
                                parsed["自營商 (自行)"] = {"buy": b, "sell": s, "net": net}
                            elif "自營商(避險" in nm:
                                parsed["自營商 (避險)"] = {"buy": b, "sell": s, "net": net}
                            elif "合計" in nm:
                                tot_row = {"buy": b, "sell": s, "net": net}
                        if parsed:
                            summary["date"] = q_day.strftime("%Y/%m/%d")
                            summary["items"] = parsed
                            summary["total"] = tot_row
                            summary["source"] = "TWSE 證交所官方 BFI82U"
                            break
            except Exception:
                continue

    # 2. 抓取 FinMind 近 45 日法人總表（作為歷史趨勢圖，以及若官方 API 無法連線時的完整備援）
    df_ti, st_ti = _finmind_get("TaiwanStockTotalInstitutionalInvestors", fm_start, end_str, token)
    if st_ti == "OK" and not df_ti.empty and "name" in df_ti.columns:
        df_ti["date"] = pd.to_datetime(df_ti["date"])
        df_ti["buy_b"] = pd.to_numeric(df_ti["buy"], errors="coerce").fillna(0.0) / 1e8
        df_ti["sell_b"] = pd.to_numeric(df_ti["sell"], errors="coerce").fillna(0.0) / 1e8
        df_ti["net_b"] = df_ti["buy_b"] - df_ti["sell_b"]
        piv_net = df_ti.pivot_table(index="date", columns="name", values="net_b", aggfunc="sum").fillna(0.0).sort_index()
        summary["history_df"] = piv_net.tail(15)

        if not summary["items"] and not df_ti.empty:
            last_dt = df_ti["date"].max()
            sub = df_ti[df_ti["date"] == last_dt]
            name_map = {
                "Foreign_Investor": "外資及陸資",
                "Investment_Trust": "投信",
                "Dealer_self": "自營商 (自行)",
                "Dealer_Hedging": "自營商 (避險)",
            }
            items = {}
            tot_b = tot_s = tot_n = 0.0
            for fm_k, zh_k in name_map.items():
                m = sub[sub["name"] == fm_k]
                if not m.empty:
                    b = float(m["buy_b"].sum())
                    s = float(m["sell_b"].sum())
                    n = float(m["net_b"].sum())
                    items[zh_k] = {"buy": b, "sell": s, "net": n}
                    tot_b += b
                    tot_s += s
                    tot_n += n
            if items:
                summary["date"] = last_dt.strftime("%Y/%m/%d")
                summary["items"] = items
                summary["total"] = {"buy": tot_b, "sell": tot_s, "net": tot_n}
                summary["source"] = "FinMind 全市場三大法人"

    return summary


@st.cache_data(ttl=1200, show_spinner=False)
def fetch_twse_margin_data(token: str) -> Dict:
    """
    取得「信用交易總覽」與「個股融資增減 Top 30」：
    優先呼叫證交所 MI_MARGN 官方 API，單次請求同時拿回大盤資券金額/張數與全市場個股融資增減明細。
    """
    today = datetime.date.today()
    headers = {"User-Agent": "Mozilla/5.0"}
    out: Dict = {
        "date": today.strftime("%Y/%m/%d"),
        "source": "TWSE 官方 MI_MARGN",
        "overview": {},
        "stocks_df": pd.DataFrame(),
    }

    for back_d in range(0, 7):
        q_day = today - datetime.timedelta(days=back_d)
        if q_day.weekday() >= 5:
            continue
        ymd = q_day.strftime("%Y%m%d")
        try:
            r = requests.get(
                "https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN",
                params={"response": "json", "date": ymd, "selectType": "ALL"},
                timeout=10,
                headers=headers,
            )
            if r.status_code == 200:
                j = r.json()
                if j.get("stat") == "OK" and j.get("tables"):
                    tables = j["tables"]
                    # Table 0: 信用交易統計 (融資交易單位 / 融券交易單位 / 融資金額(仟元))
                    if len(tables) >= 1 and tables[0].get("data"):
                        ov = {}
                        for row in tables[0]["data"]:
                            nm = str(row[0]).strip()
                            buy_v = _safe_float(row[1]) or 0.0
                            sell_v = _safe_float(row[2]) or 0.0
                            repay_v = _safe_float(row[3]) or 0.0
                            prev_v = _safe_float(row[4]) or 0.0
                            curr_v = _safe_float(row[5]) or 0.0
                            diff_v = curr_v - prev_v
                            if "融資金額" in nm:
                                ov["margin_amt_b"] = curr_v / 1e5       # 仟元 -> 億元
                                ov["margin_amt_prev_b"] = prev_v / 1e5
                                ov["margin_amt_diff_b"] = diff_v / 1e5
                                ov["margin_amt_buy_b"] = buy_v / 1e5
                                ov["margin_amt_sell_b"] = sell_v / 1e5
                                ov["margin_amt_repay_b"] = repay_v / 1e5
                            elif "融資" in nm:
                                ov["margin_lots"] = curr_v
                                ov["margin_lots_diff"] = diff_v
                                ov["margin_lots_repay"] = repay_v
                            elif "融券" in nm:
                                ov["short_lots"] = curr_v
                                ov["short_lots_diff"] = diff_v
                        out["overview"] = ov

                    # Table 1: 個股融資融券彙總
                    if len(tables) >= 2 and tables[1].get("data"):
                        s_rows = []
                        for row in tables[1]["data"]:
                            if len(row) < 8:
                                continue
                            code = str(row[0]).strip()
                            name = str(row[1]).strip()
                            prev_bal = _safe_float(row[5]) or 0.0
                            curr_bal = _safe_float(row[6]) or 0.0
                            limit_bal = _safe_float(row[7]) or 0.0
                            diff_lots = curr_bal - prev_bal
                            util_pct = (curr_bal / limit_bal * 100.0) if limit_bal > 0 else 0.0
                            is_etf = code.startswith("00")
                            s_rows.append(
                                {
                                    "代號": code,
                                    "名稱": name,
                                    "融資增減(張)": int(round(diff_lots)),
                                    "今日餘額(張)": int(round(curr_bal)),
                                    "使用率(%)": round(util_pct, 1),
                                    "is_etf": is_etf,
                                }
                            )
                        out["stocks_df"] = pd.DataFrame(s_rows)

                    if out["overview"] or not out["stocks_df"].empty:
                        out["date"] = q_day.strftime("%Y/%m/%d")
                        return out
        except Exception:
            continue

    # 備援：從 FinMind 取得大盤融資金額餘額
    fm_start = (today - datetime.timedelta(days=20)).strftime("%Y-%m-%d")
    end_str = (today + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
    df_tm, st_tm = _finmind_get("TaiwanStockTotalMarginPurchaseShortSale", fm_start, end_str, token)
    if st_tm == "OK" and not df_tm.empty:
        df_tm["date"] = pd.to_datetime(df_tm["date"])
        sub = df_tm[df_tm["name"] == "MarginPurchaseMoney"].sort_values("date")
        if len(sub) >= 2:
            curr = float(pd.to_numeric(sub.iloc[-1]["TodayBalance"], errors="coerce")) / 1e5
            prev = float(pd.to_numeric(sub.iloc[-2]["TodayBalance"], errors="coerce")) / 1e5
            out["date"] = sub.iloc[-1]["date"].strftime("%Y/%m/%d")
            out["source"] = "FinMind 大盤融資備援"
            out["overview"] = {
                "margin_amt_b": curr,
                "margin_amt_prev_b": prev,
                "margin_amt_diff_b": curr - prev,
            }
    return out


@st.cache_data(ttl=1200, show_spinner=False)
def fetch_taifex_futures_summary(token: str) -> Dict:
    """
    取得「三大法人台指期 & 期權」與「散戶小台多空比」：
    結合 TAIFEX OpenAPI (Put/Call Ratio) 與 FinMind 期貨三大法人/每日未平倉資料集。
    """
    today = datetime.date.today()
    fm_start = (today - datetime.timedelta(days=20)).strftime("%Y-%m-%d")
    end_str = (today + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
    headers = {"User-Agent": "Mozilla/5.0"}

    res: Dict = {
        "date": today.strftime("%Y/%m/%d"),
        "foreign": None,
        "trust": None,
        "dealer": None,
        "pc_ratio": None,
        "retail_mtx": None,
        "tx_history": pd.DataFrame(),
    }

    # 1. TAIFEX OpenAPI: 選擇權 Put/Call Ratio
    try:
        r_pc = requests.get("https://openapi.taifex.com.tw/v1/PutCallRatio", timeout=8, headers=headers)
        if r_pc.status_code == 200:
            arr = r_pc.json()
            if arr:
                latest = arr[-1]
                res["pc_ratio"] = {
                    "oi_pc_pct": _safe_float(latest.get("PutCallRatio")),
                    "vol_pc_pct": _safe_float(latest.get("PutCallVolumeRatioPercent")),
                    "date": str(latest.get("Date", "")),
                }
    except Exception:
        pass

    # 2. FinMind: 台指期 (TX) 三大法人未平倉與當日交易口數
    df_tx, st_tx = _finmind_get("TaiwanFuturesInstitutionalInvestors", fm_start, end_str, token, data_id="TX")
    if st_tx == "OK" and not df_tx.empty:
        df_tx["date"] = pd.to_datetime(df_tx["date"])
        last_dt = df_tx["date"].max()
        res["date"] = last_dt.strftime("%Y/%m/%d")
        sub = df_tx[df_tx["date"] == last_dt]

        def _extract_inst(key_substr: str) -> Optional[Dict]:
            m = sub[sub["institutional_investors"].astype(str).str.contains(key_substr, case=False, na=False)]
            if m.empty:
                return None
            r0 = m.iloc[0]
            return {
                "oi_long": int(_safe_float(r0.get("long_open_interest_balance_volume")) or 0),
                "oi_short": int(_safe_float(r0.get("short_open_interest_balance_volume")) or 0),
                "oi_net": int(_safe_float(r0.get("open_interest_net")) or 0),
                "day_long": int(_safe_float(r0.get("long_deal_volume")) or 0),
                "day_short": int(_safe_float(r0.get("short_deal_volume")) or 0),
                "day_net": int(_safe_float(r0.get("long_short_deal_volume_net")) or ((_safe_float(r0.get("long_deal_volume")) or 0) - (_safe_float(r0.get("short_deal_volume")) or 0))),
            }

        res["foreign"] = _extract_inst("外資") or _extract_inst("Foreign")
        res["trust"] = _extract_inst("投信") or _extract_inst("Trust")
        res["dealer"] = _extract_inst("自營") or _extract_inst("Dealer")

        # 外資近 15 日未平倉淨口數走勢
        f_hist = df_tx[df_tx["institutional_investors"].astype(str).str.contains("外資|Foreign", case=False, na=False)].sort_values("date")
        if not f_hist.empty:
            res["tx_history"] = f_hist[["date", "open_interest_net"]].tail(15).set_index("date")

    # 3. 散戶小台多空比（標準公式：-(三大法人小台淨未平倉) / 小台全市場總未平倉）
    df_mtx_i, st_mi = _finmind_get("TaiwanFuturesInstitutionalInvestors", fm_start, end_str, token, data_id="MTX")
    df_mtx_d, st_md = _finmind_get("TaiwanFuturesDaily", fm_start, end_str, token, data_id="MTX")
    if st_mi == "OK" and st_md == "OK" and not df_mtx_i.empty and not df_mtx_d.empty:
        df_mtx_i["date"] = pd.to_datetime(df_mtx_i["date"])
        df_mtx_d["date"] = pd.to_datetime(df_mtx_d["date"])
        common_dates = sorted(set(df_mtx_i["date"]).intersection(set(df_mtx_d["date"])))
        if common_dates:
            dt_use = common_dates[-1]
            inst_net = float(pd.to_numeric(df_mtx_i[df_mtx_i["date"] == dt_use]["open_interest_net"], errors="coerce").fillna(0).sum())
            d_sub = df_mtx_d[(df_mtx_d["date"] == dt_use) & (df_mtx_d["trading_session"] == "position")]
            if d_sub.empty:
                d_sub = df_mtx_d[df_mtx_d["date"] == dt_use]
            tot_oi = float(pd.to_numeric(d_sub["open_interest"], errors="coerce").fillna(0).sum())
            if tot_oi > 0:
                retail_net = -inst_net
                res["retail_mtx"] = {
                    "ratio_pct": round(retail_net / tot_oi * 100.0, 2),
                    "retail_net": int(round(retail_net)),
                    "total_oi": int(round(tot_oi)),
                }

    return res


@st.cache_data(ttl=1200, show_spinner=False)
def fetch_tw_stock_day_changes() -> pd.DataFrame:
    """從證交所 STOCK_DAY_ALL 一次取得全台股收盤價與單日漲跌幅（供熱力圖與籌碼連買使用）"""
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=10, headers=headers)
        if r.status_code == 200:
            rows = []
            for it in r.json():
                code = str(it.get("Code", "")).strip()
                close_v = _safe_float(it.get("ClosingPrice"))
                chg_v = _safe_float(it.get("Change"))
                if close_v is None or close_v <= 0:
                    continue
                prev_v = close_v - (chg_v or 0.0)
                pct_v = ((chg_v or 0.0) / prev_v * 100.0) if prev_v > 0 else 0.0
                rows.append(
                    {
                        "stock_id": code,
                        "stock_name": str(it.get("Name", "")).strip(),
                        "close": close_v,
                        "change": chg_v or 0.0,
                        "pct": round(pct_v, 2),
                        "trade_value": _safe_float(it.get("TradeValue")) or 0.0,
                    }
                )
            return pd.DataFrame(rows)
    except Exception:
        pass
    return pd.DataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_tw_industry_map(token: str) -> Dict[str, str]:
    """取得台股產業分類對照表"""
    ind_map: Dict[str, str] = {}
    params = {"dataset": "TaiwanStockInfo"}
    if token:
        params["token"] = token
    try:
        r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=10)
        if r.status_code == 200:
            j = r.json()
            if j.get("status") == 200 and j.get("data"):
                for item in j["data"]:
                    sid = str(item.get("stock_id", "")).strip()
                    cat = str(item.get("industry_category", "")).strip()
                    if sid and cat and cat not in ("ETF", "ETN", "大盤", "Index", "存託憑證"):
                        ind_map[sid] = cat
    except Exception:
        pass
    return ind_map


@st.cache_data(ttl=1200, show_spinner=False)
def fetch_us_sector_heatmap() -> List[Dict]:
    """取得美股 12 大板塊 ETF 漲跌幅熱力圖"""
    syms = [s[1] for s in US_SECTOR_ETFS]
    out = []
    try:
        df = yf.download(syms, period="5d", interval="1d", group_by="ticker", progress=False, threads=True)
        for name, sym in US_SECTOR_ETFS:
            pct = 0.0
            price = None
            try:
                sub = df[sym]["Close"].dropna()
                if len(sub) >= 2:
                    price = float(sub.iloc[-1])
                    pct = (price / float(sub.iloc[-2]) - 1.0) * 100.0
            except Exception:
                pass
            out.append({"name": name, "pct": round(pct, 2), "sub": f"${price:.1f}" if price else sym, "members": []})
    except Exception:
        pass
    out.sort(key=lambda x: x["pct"], reverse=True)
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_twse_t86_streaks(lookback_days: int = 12) -> Tuple[pd.DataFrame, str]:
    """
    從證交所官方 T86 抓取近 10 個有效交易日之全台股三大法人買賣超，
    直接計算全市場『外資連買 / 投信連買 / 投信首買 / 外資翻多 / 外資連賣 / 投信連賣』排行！
    """
    today = datetime.date.today()
    headers = {"User-Agent": "Mozilla/5.0"}
    daily_frames: List[Tuple[str, pd.DataFrame]] = []

    for back_d in range(0, 24):
        if len(daily_frames) >= lookback_days:
            break
        q_day = today - datetime.timedelta(days=back_d)
        if q_day.weekday() >= 5:
            continue
        ymd = q_day.strftime("%Y%m%d")
        try:
            r = requests.get(
                "https://www.twse.com.tw/rwd/zh/fund/T86",
                params={"response": "json", "date": ymd, "selectType": "ALLBUT0999"},
                timeout=8,
                headers=headers,
            )
            if r.status_code == 200:
                j = r.json()
                if j.get("stat") == "OK" and j.get("data"):
                    rows = []
                    for row in j["data"]:
                        if len(row) < 12:
                            continue
                        code = str(row[0]).strip()
                        name = str(row[1]).strip()
                        f_net = ((_safe_float(row[4]) or 0.0) + (_safe_float(row[7]) or 0.0)) / 1000.0  # 張
                        t_net = (_safe_float(row[10]) or 0.0) / 1000.0  # 張
                        rows.append({"code": code, "name": name, "f_net": f_net, "t_net": t_net})
                    if rows:
                        daily_frames.append((q_day.strftime("%Y/%m/%d"), pd.DataFrame(rows)))
        except Exception:
            continue

    if not daily_frames:
        return pd.DataFrame(), "證交所 T86 暫無資料"

    latest_date = daily_frames[0][0]
    # daily_frames[0] is newest, daily_frames[-1] is oldest
    # Build dict per stock: code -> {name, f_seq (newest first), t_seq (newest first)}
    stock_map: Dict[str, Dict] = {}
    num_days = len(daily_frames)
    for d_idx, (_, df_d) in enumerate(daily_frames):
        for rec in df_d.itertuples(index=False):
            if rec.code not in stock_map:
                stock_map[rec.code] = {
                    "code": rec.code,
                    "name": rec.name,
                    "f": [0.0] * num_days,
                    "t": [0.0] * num_days,
                }
            stock_map[rec.code]["f"][d_idx] = rec.f_net
            stock_map[rec.code]["t"][d_idx] = rec.t_net

    def _calc_streak(seq: List[float], positive: bool = True) -> Tuple[int, float]:
        cnt = 0
        cum = 0.0
        for v in seq:
            if (positive and v > 0) or ((not positive) and v < 0):
                cnt += 1
                cum += v
            else:
                break
        return cnt, cum

    out_rows = []
    for code, info in stock_map.items():
        f_seq, t_seq = info["f"], info["t"]
        f_buy_d, f_buy_cum = _calc_streak(f_seq, True)
        f_sell_d, f_sell_cum = _calc_streak(f_seq, False)
        t_buy_d, t_buy_cum = _calc_streak(t_seq, True)
        t_sell_d, t_sell_cum = _calc_streak(t_seq, False)

        # 投信首買：今日買超 > 50 張，且前 3 日皆 <= 0
        t_first_buy = (t_seq[0] >= 50.0) and all(v <= 0.0 for v in t_seq[1:4])
        # 外資翻多：今日買超 > 200 張，且前 3 日累計賣超
        f_turn_bull = (f_seq[0] >= 200.0) and (sum(f_seq[1:4]) < -200.0)

        out_rows.append(
            {
                "代號": code,
                "名稱": info["name"],
                "is_etf_or_pref": code.startswith("00") or (len(code) > 4),
                "f_today": int(round(f_seq[0])),
                "t_today": int(round(t_seq[0])),
                "f_buy_days": f_buy_d,
                "f_buy_cum": int(round(f_buy_cum)),
                "f_sell_days": f_sell_d,
                "f_sell_cum": int(round(f_sell_cum)),
                "t_buy_days": t_buy_d,
                "t_buy_cum": int(round(t_buy_cum)),
                "t_sell_days": t_sell_d,
                "t_sell_cum": int(round(t_sell_cum)),
                "t_first_buy": t_first_buy,
                "f_turn_bull": f_turn_bull,
            }
        )

    df_streaks = pd.DataFrame(out_rows)
    # 合併最新收盤價與漲跌幅
    day_df = fetch_tw_stock_day_changes()
    if not day_df.empty:
        df_streaks = df_streaks.merge(
            day_df[["stock_id", "close", "pct"]],
            left_on="代號",
            right_on="stock_id",
            how="left",
        ).drop(columns=["stock_id"])
    else:
        df_streaks["close"] = np.nan
        df_streaks["pct"] = np.nan

    return df_streaks, latest_date


def _heat_tile_bg(pct: float) -> str:
    """依漲跌幅回傳台股紅漲綠跌熱力圖底色（深淺分級）"""
    if pct >= 3.0:
        return "#dc2626"
    if pct >= 1.5:
        return "#b91c1c"
    if pct >= 0.4:
        return "#7f1d1d"
    if pct > 0.0:
        return "#4c1d24"
    if pct <= -3.0:
        return "#059669"
    if pct <= -1.5:
        return "#047857"
    if pct <= -0.4:
        return "#065f46"
    if pct < 0.0:
        return "#143a34"
    return "#1e293b"


def render_global_sparkline_grid(quotes: List[Dict], compact: bool = False) -> None:
    """渲染 2 欄即時行情 & 國際指標卡片網格（內嵌紅綠 SVG 迷你走勢圖）"""
    show_list = quotes[:8] if compact else quotes
    cards_html = []
    for q in show_list:
        price = q["price"]
        chg = q["chg"]
        pct = q["chg_pct"]
        dec = q["dec"]
        suf = q["suffix"]
        cls = _tw_color_cls(chg)
        col = _tw_color_hex(chg)
        card_extra = " spark-card-hl" if q["highlight"] else ""

        if price is None:
            p_str = "暫無資料"
            c_str = "-- (--)"
            svg = ""
        else:
            p_str = f"{price:,.{dec}f}{suf}"
            c_str = f"{chg:+,.{dec}f} ({pct:+.2f}%)"
            svg = _build_mini_sparkline_svg(q["spark"], col)

        cards_html.append(
            f'<div class="spark-card{card_extra}">'
            f'<div class="spark-top">{q["label"]} ({q["ts"]})</div>'
            f'<div class="spark-body">'
            f'<div><div class="spark-price">{p_str}</div><div class="spark-chg {cls}">{c_str}</div></div>'
            f'{svg}'
            f'</div></div>'
        )
    _render_html(f'<div class="spark-grid">{"".join(cards_html)}</div>')

# =========================================================
# UI 卡片渲染層
# =========================================================
def _metric_tag(val, good_cond, bad_cond, good_txt: str, mid_txt: str, bad_txt: str, empty_txt: str = "無資料") -> str:
    if val is None or pd.isna(val):
        return f'<span class="m-tag" style="color:#6e7681;">{empty_txt}</span>'
    if good_cond(val):
        return f'<span class="m-tag tag-good">{good_txt}</span>'
    if bad_cond(val):
        return f'<span class="m-tag tag-bad">{bad_txt}</span>'
    return f'<span class="m-tag tag-mid">{mid_txt}</span>'


def render_hero_selection_card(res: ComprehensiveStockResult) -> None:
    g_icon, g_label, g_col, g_cls = get_selection_grade(res.total_score)
    q, d, f, r = res.static_quality, res.dynamic_momentum, res.forward_outlook, res.risk_control

    _render_html(
        f"""<div class="hero-card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
                <div class="card-title">🏆 綜合選股與體質評分（靜態25% ＋ 動態30% ＋ 未來25% ＋ 風控20%）</div>
                <div class="card-value" style="color:{g_col};">{g_icon} {res.total_score} <span style="font-size:1rem;color:#8b949e;">/ 100</span> &nbsp;<span class="{g_cls}">{g_label}</span></div>
            </div>
            <div style="text-align:right;">
                <span class="{res.action_badge_cls}" style="font-size:0.88rem; padding:4px 12px;">{res.action_tag}</span>
            </div>
        </div>
        <div class="card-sub" style="margin-top:8px; color:#c9d1d9;">{res.action_desc}</div>
        <div class="metric-grid" style="margin-top:14px;">
            <div class="metric-box">
                <div class="m-label">🏛️ 靜態體質 (25%)</div>
                <div class="m-val" style="color:#58a6ff;">{q.quality_score}</div>
                <div class="m-note">{q.rating}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">⚡ 動態因子 (30%)</div>
                <div class="m-val" style="color:#d2a8ff;">{d.dynamic_score}</div>
                <div class="m-note">{d.rating}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">🔮 未來前瞻 (25%)</div>
                <div class="m-val" style="color:#3fb950;">{f.outlook_score}</div>
                <div class="m-note">{f.rating}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">🛡️ 風控安全 (20%)</div>
                <div class="m-val" style="color:#e3b341;">{r.risk_safety_score}</div>
                <div class="m-note">風險分 {r.sri_risk}</div>
            </div>
        </div>
        </div>"""
    )


def render_brief_advice_card(res: ComprehensiveStockResult) -> None:
    """渲染單股個人化簡短診斷建議卡（含劇本定調、優勢、牽制與操作節奏）"""
    adv = res.brief_advice
    td = res.ten_day_metrics
    _render_html(
        f"""<div class="advice-card" style="border-left-color:{adv.accent_color};">
        <div class="card-title">💡 單股實戰簡短建議（情境劇本分析）</div>
        <div style="font-size:1.12rem; font-weight:700; color:{adv.accent_color}; margin:2px 0 6px 0;">{adv.archetype_title}</div>
        <div style="font-size:0.90rem; color:#f0f6fc; line-height:1.55; margin-bottom:8px;">{adv.one_liner}</div>
        <div class="health-list" style="margin-top:4px;">
            <div>🟢 <b>最大優勢：</b>{adv.key_edge}</div>
            <div>🔸 <b>最大牽制：</b>{adv.main_bottleneck}</div>
            <div>🧭 <b>操作節奏：</b>{adv.action_playbook}</div>
            <div style="color:#8b949e; font-size:0.80rem; margin-top:4px;">📊 近 10 日整體：{td.summary_note}（10日籌碼 {td.chip_10d_score} 分｜10日均分 {td.avg_select_score_10d:.0f}）</div>
        </div>
        </div>"""
    )


def render_forward_outlook_card(f: ForwardOutlookReport) -> None:
    eps_t = _metric_tag(f.implied_eps_growth_pct, lambda x: x >= 15, lambda x: x <= -5, "獲利看增", "平穩", "獲利下修", "無預估")
    tgt_t = _metric_tag(f.target_upside_pct, lambda x: x >= 15, lambda x: x <= -5, "具上檔空間", "合理", "超漲", "無外資追蹤")
    acc_t = _metric_tag(f.rev_accel_pct, lambda x: x >= 10, lambda x: x <= -5, "動能加速", "持平", "鈍化", "無資料")
    mac_t = _metric_tag(f.macro_forward_score, lambda x: x >= 60, lambda x: x < 45, "景氣順風", "中性", "逆風")

    pe_sub = f"預估 {f.forward_pe}x / 過去 {f.trailing_pe}x" if (f.forward_pe and f.trailing_pe) else "需雙 PE 數據"
    tgt_sub = f"目標 {f.target_mean_price:.1f} 元" if f.target_mean_price else "中小型股常見"
    score_col = "#3fb950" if f.outlook_score >= 64 else ("#ff7b72" if f.outlook_score < 48 else "#e3b341")

    str_html = "".join([f"<div>🚀 {s}</div>" for s in f.strengths])
    mac_html = "".join([f"<div>🌐 <b>總經前瞻：</b>{m}</div>" for m in f.macro_highlights])
    warn_html = "".join([f"<div>⚠️ {w}</div>" for w in f.warnings]) if f.warnings else ""

    _render_html(
        f"""<div class="risk-card">
        <div class="card-title">🔮 未來前瞻因子 (佔比 25%｜反應未來景氣與獲利預期)</div>
        <div style="font-size:1.35rem;font-weight:700;color:{score_col};">{f.outlook_score} <span style="font-size:0.95rem;color:#8b949e;">/ 100</span> &nbsp;【{f.rating}】</div>
        <div class="outlook-grid">
            <div class="metric-box">
                <div class="m-label">預估獲利成長</div>
                <div class="m-val">{_fmt_num(f.implied_eps_growth_pct, '%', signed=True)}</div>
                <div class="m-note">{pe_sub}</div>
                {eps_t}
            </div>
            <div class="metric-box">
                <div class="m-label">法人目標空間</div>
                <div class="m-val">{_fmt_num(f.target_upside_pct, '%', signed=True)}</div>
                <div class="m-note">{tgt_sub}</div>
                {tgt_t}
            </div>
            <div class="metric-box">
                <div class="m-label">近3月營收加速</div>
                <div class="m-val">{_fmt_num(f.rev_accel_pct, '%', signed=True)}</div>
                <div class="m-note">vs 近12月均線</div>
                {acc_t}
            </div>
            <div class="metric-box">
                <div class="m-label">總經領先預期</div>
                <div class="m-val">{f.macro_forward_score}</div>
                <div class="m-note">費半/納指/債/幣</div>
                {mac_t}
            </div>
        </div>
        <div class="health-list">{str_html}{mac_html}{warn_html}</div>
        </div>"""
    )


def render_static_quality_card(q: StaticQualityReport) -> None:
    roe_t = _metric_tag(q.roe_pct, lambda x: x >= 15, lambda x: x < 5, "優異", "穩健", "偏弱")
    op_t = _metric_tag(q.op_margin_pct, lambda x: x >= 15, lambda x: x < 3, "高毛利", "普通", "偏薄")
    rev_t = _metric_tag(q.rev_growth_pct, lambda x: x >= 15, lambda x: x <= -10, "高成長", "平穩", "衰退")
    pe_t = _metric_tag(q.pe, lambda x: 0 < x <= 18, lambda x: x >= 42 or x < 0, "安全邊際", "合理", "偏高/虧損")
    dy_t = _metric_tag(q.div_yield_pct, lambda x: x >= 4.0, lambda x: x < 1.0, "高息護體", "穩健", "低息")

    str_html = "".join([f"<div>✅ {s}</div>" for s in q.strengths])
    warn_html = "".join([f"<div>⚠️ {w}</div>" for w in q.warnings]) if q.warnings else ""
    _render_html(
        f"""<div class="risk-card">
        <div class="card-title">🏛️ 靜態體質因子 (佔比 25%｜財報護城河與估值安全邊際，來源：{q.source_note})</div>
        <div style="font-size:1.35rem;font-weight:700;color:#58a6ff;">{q.quality_score} <span style="font-size:0.95rem;color:#8b949e;">/ 100</span> &nbsp;【{q.rating}】</div>
        <div class="metric-grid">
            <div class="metric-box"><div class="m-label">ROE 報酬率</div><div class="m-val">{_fmt_num(q.roe_pct, '%')}</div>{roe_t}</div>
            <div class="metric-box"><div class="m-label">營業利益率</div><div class="m-val">{_fmt_num(q.op_margin_pct, '%')}</div>{op_t}</div>
            <div class="metric-box"><div class="m-label">營收年增率</div><div class="m-val">{_fmt_num(q.rev_growth_pct, '%', signed=True)}</div>{rev_t}</div>
            <div class="metric-box"><div class="m-label">靜態本益比</div><div class="m-val">{_fmt_num(q.pe, 'x')}</div>{pe_t}</div>
            <div class="metric-box"><div class="m-label">現金殖利率</div><div class="m-val">{_fmt_num(q.div_yield_pct, '%')}</div>{dy_t}</div>
        </div>
        <div class="health-list">{str_html}{warn_html}</div>
        </div>"""
    )


def render_dynamic_momentum_card(d: DynamicMomentumReport) -> None:
    rs_t = (
        '<span class="m-tag tag-good">創60日新高</span>' if d.rs_new_high_60d else
        _metric_tag(d.rs_vs_ma20_pct, lambda x: x >= 2.0, lambda x: x <= -3.0, "領先大盤", "同步大盤", "落後大盤")
    )
    sq_t = (
        '<span class="m-tag tag-good">壓縮突破🔥</span>' if d.is_squeeze_breakout else
        _metric_tag(d.vol_squeeze_ratio, lambda x: x <= 0.80, lambda x: x >= 1.35, "壓縮蓄勢", "正常波動", "劇烈放大")
    )
    acc_t = (
        '<span class="m-tag tag-good">低檔吸納💎</span>' if d.is_stealth_accum else
        _metric_tag(d.stealth_accum_pct, lambda x: x >= 2.5, lambda x: x <= -2.5, "法人偏買", "平穩", "法人調節", "代理監控")
    )
    sq_str = f"{d.vol_squeeze_ratio:.2f}x" if d.vol_squeeze_ratio is not None else "N/A"
    sig_html = "".join([f"<div>⚡ {s}</div>" for s in d.signals])

    badges = f'<span class="badge-purple">60日 Beta：{d.rolling_beta_60d:.2f}</span>'
    if d.trust_consec_buy >= 3:
        badges += f'<span class="badge-blue">🏦 投信連買 {d.trust_consec_buy} 日</span>'
    if d.downside_has_badge:
        badges += '<span class="badge-green">🛡️ 逆風抗跌認證</span>'
    if d.pain_status == "籌碼乾淨浮額少":
        badges += '<span class="badge-green">💎 籌碼乾淨</span>'
    elif d.pain_status == "籌碼擁擠預警":
        badges += '<span class="badge-red">⚠️ 籌碼擁擠</span>'

    _render_html(
        f"""<div class="risk-card">
        <div class="card-title">⚡ 動態動能因子 (佔比 30%｜相對強弱 RS / 波動壓縮 / 法人吸納)</div>
        <div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px;">
            <span style="font-size:1.35rem;font-weight:700;color:#d2a8ff;">{d.dynamic_score} <span style="font-size:0.95rem;color:#8b949e;">/ 100</span> &nbsp;【{d.rating}】</span>
            {badges}
        </div>
        <div class="outlook-grid">
            <div class="metric-box">
                <div class="m-label">相對大盤強弱 (RS)</div>
                <div class="m-val">{_fmt_num(d.rs_vs_ma20_pct, '%', signed=True)}</div>
                <div class="m-note">距 20 日 RS 均線</div>
                {rs_t}
            </div>
            <div class="metric-box">
                <div class="m-label">波動率壓縮比</div>
                <div class="m-val">{sq_str}</div>
                <div class="m-note">10日 / 60日 ATR</div>
                {sq_t}
            </div>
            <div class="metric-box">
                <div class="m-label">法人 5 日吸納</div>
                <div class="m-val">{_fmt_num(d.stealth_accum_pct, '%', signed=True)}</div>
                <div class="m-note">土洋買超佔量比</div>
                {acc_t}
            </div>
        </div>
        <div class="health-list">
            {sig_html}
            <div>• <b>籌碼結構 (20日VWAP)：</b>{d.pain_note}</div>
            <div>• <b>逆風韌性：</b>{d.downside_note}</div>
        </div>
        </div>"""
    )


def render_risk_control_card(r: RiskControlReport) -> None:
    s_icon, s_stat, s_col, s_cls = get_risk_light(r.sri_risk)
    m_icon, m_stat, m_col, m_cls = get_risk_light(r.mri_risk)
    ms = r.macro_snapshot

    div_html = ""
    if r.divergence_warning:
        div_html = (
            f'<div style="background:rgba(210,153,34,0.16); border:1px solid #e3b341; '
            f'border-radius:8px; padding:8px 12px; margin:8px 0; color:#e3b341; font-size:0.83rem;">'
            f'{r.divergence_warning}</div>'
        )

    _render_html(
        f"""<div class="risk-card">
        <div class="card-title">🛡️ 風控安全邊際 (佔比 20%｜個股下行風險與全球總經指標監控)</div>
        <div style="display:flex; align-items:center; flex-wrap:wrap; gap:14px; margin-top:4px;">
            <div>個股風險 (SRI)：<b style="color:{s_col};">{s_icon} {r.sri_risk}/100</b> <span class="{s_cls}">{s_stat}</span></div>
            <div>大盤風險 (MRI)：<b style="color:{m_col};">{m_icon} {r.mri_risk}/100</b> <span class="{m_cls}">{m_stat}</span></div>
            <div style="font-size:0.82rem; color:#8b949e;">3日風險斜率：{r.sri_velocity_3d:+.1f} ({r.velocity_tag})</div>
        </div>
        {div_html}
        <div class="metric-grid" style="margin-top:10px;">
            <div class="metric-box"><div class="m-label">費半 (10日)</div><div class="m-val">{_fmt_num(ms.get('SOX_10D'), '%', signed=True)}</div></div>
            <div class="metric-box"><div class="m-label">納指 (10日)</div><div class="m-val">{_fmt_num(ms.get('NDX_10D'), '%', signed=True)}</div></div>
            <div class="metric-box"><div class="m-label">10年美債</div><div class="m-val">{_fmt_num(ms.get('TNX'), '%')}</div></div>
            <div class="metric-box"><div class="m-label">VIX 恐慌</div><div class="m-val">{_fmt_num(ms.get('VIX'), '')}</div></div>
            <div class="metric-box"><div class="m-label">黃金 (10日)</div><div class="m-val">{_fmt_num(ms.get('GOLD_10D'), '%', signed=True)}</div></div>
            <div class="metric-box"><div class="m-label">原油 (10日)</div><div class="m-val">{_fmt_num(ms.get('OIL_10D'), '%', signed=True)}</div></div>
            <div class="metric-box"><div class="m-label">比特幣 (10日)</div><div class="m-val">{_fmt_num(ms.get('BTC_10D'), '%', signed=True)}</div></div>
        </div>
        </div>"""
    )


def render_etf_dna_card(etf_name: str, dna: ETFDnaProfile) -> None:
    """渲染主動式 ETF 逆向萃取出的 6 維選股 DNA 畫像卡片"""
    src_txt = f"由目標 ETF 前 {dna.sample_count} 檔現有持股即時逆向學習" if dna.sample_count > 0 else "採用該風格預設 DNA 基準"
    _render_html(
        f"""<div class="hero-card">
        <div class="card-title">🧬 【{etf_name}】萃取選股 DNA 畫像（{src_txt}）</div>
        <div style="font-size:0.95rem; font-weight:600; color:#58a6ff; margin-top:4px;">{dna.style_summary}</div>
        <div class="metric-grid" style="margin-top:12px;">
            <div class="metric-box"><div class="m-label">目標體質均分</div><div class="m-val">{dna.avg_quality:.0f}</div></div>
            <div class="metric-box"><div class="m-label">目標動能均分</div><div class="m-val">{dna.avg_dynamic:.0f}</div></div>
            <div class="metric-box"><div class="m-label">目標前瞻均分</div><div class="m-val">{dna.avg_outlook:.0f}</div></div>
            <div class="metric-box"><div class="m-label">偏好本益比</div><div class="m-val">{dna.median_pe:.1f}x</div></div>
            <div class="metric-box"><div class="m-label">偏好殖利率</div><div class="m-val">{dna.median_yield:.1f}%</div></div>
            <div class="metric-box"><div class="m-label">波動性格 Beta</div><div class="m-val">{dna.median_beta:.2f}</div></div>
        </div>
        </div>"""
    )


def render_etf_prediction_card(rank: int, cand: ETFPredictionCandidate) -> None:
    """渲染單檔 ETF 未來 3～6 個月潛力入選預測卡"""
    a = cand.analysis
    tgt_pct = (a.target_p / a.close - 1.0) * 100.0
    m_col = "#3fb950" if cand.match_score >= 75 else ("#58a6ff" if cand.match_score >= 64 else "#e3b341")
    reasons_html = "".join([f"<div>🎯 {rs}</div>" for rs in cand.reasons])

    _render_html(
        f"""<div class="etf-pick-card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
                <span class="badge-green" style="font-size:0.85rem;">TOP {rank}</span>
                <span style="font-size:1.25rem; font-weight:700; color:#f0f6fc; margin-left:4px;">{cand.display_name}</span>
                <span class="{a.action_badge_cls}" style="margin-left:6px;">{a.action_tag}</span>
            </div>
            <div style="text-align:right;">
                <span style="font-size:0.78rem; color:#8b949e;">入選契合度</span>
                <span style="font-size:1.45rem; font-weight:700; color:{m_col}; margin-left:4px;">{cand.match_score}</span>
                <span style="font-size:0.85rem; color:#8b949e;">/ 100</span>
            </div>
        </div>
        <div class="metric-grid" style="margin-top:10px;">
            <div class="metric-box">
                <div class="m-label">{cand.primary_metric_label}</div>
                <div class="m-val" style="color:#3fb950;">{cand.primary_metric_val}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">綜合選股總分</div>
                <div class="m-val" style="color:#58a6ff;">{a.total_score}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">投信籌碼訊號</div>
                <div class="m-val" style="font-size:0.85rem;">{cand.trust_signal}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">收盤 / 觀察買點</div>
                <div class="m-val" style="font-size:0.88rem;">{a.close:.1f} / {a.entry_zone_low:.1f}~{a.entry_zone_high:.1f}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">波段目標 / 防守</div>
                <div class="m-val" style="font-size:0.88rem;">{a.target_p:.1f} ({tgt_pct:+.1f}%) / {a.stop_p:.1f}</div>
            </div>
        </div>
        <div class="health-list">{reasons_html}</div>
        </div>"""
    )


def render_value_top10_card(rank: int, pick: ValueTopPick) -> None:
    """渲染單檔【近 10 日多維評估｜績優價值佈局 Top 10】排行卡片"""
    a = pick.analysis
    q = a.static_quality
    f = a.forward_outlook
    td = a.ten_day_metrics
    tgt_pct = (a.target_p / a.close - 1.0) * 100.0
    v_col = "#3fb950" if pick.value_10d_score >= 76 else ("#58a6ff" if pick.value_10d_score >= 66 else "#e3b341")
    hl_html = "".join([f"<div>✨ {h}</div>" for h in pick.highlights])

    _render_html(
        f"""<div class="value-top-card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
                <span class="badge-blue" style="font-size:0.86rem;">NO.{rank}</span>
                <span style="font-size:1.25rem; font-weight:700; color:#f0f6fc; margin-left:4px;">{pick.display_name}</span>
                <span class="{pick.tier_badge_cls}" style="margin-left:6px;">{pick.tier_badge}</span>
            </div>
            <div style="text-align:right;">
                <span style="font-size:0.78rem; color:#8b949e;">10日多維綜合分</span>
                <span style="font-size:1.50rem; font-weight:700; color:{v_col}; margin-left:4px;">{pick.value_10d_score}</span>
                <span style="font-size:0.85rem; color:#8b949e;">/ 100</span>
            </div>
        </div>
        <div class="metric-grid" style="margin-top:10px;">
            <div class="metric-box">
                <div class="m-label">靜態體質 (30%)</div>
                <div class="m-val" style="color:#58a6ff;">{pick.quality_score}</div>
                <div class="m-note">ROE {_fmt_num(q.roe_pct, '%')} / PE {_fmt_num(q.pe, 'x')}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">10日籌碼 (25%)</div>
                <div class="m-val" style="color:#d2a8ff;">{pick.chip_10d_score}</div>
                <div class="m-note">土洋 {_fmt_num(td.smart_10d_vol_ratio, '%', signed=True)} / 融資 {_fmt_num(td.margin_10d_chg_pct, '%', signed=True)}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">未來前瞻 (25%)</div>
                <div class="m-val" style="color:#3fb950;">{pick.outlook_score}</div>
                <div class="m-note">預估成長 {_fmt_num(f.implied_eps_growth_pct, '%', signed=True)}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">10日趨勢 (20%)</div>
                <div class="m-val" style="color:#e3b341;">{pick.trend_10d_score}</div>
                <div class="m-note">站穩均價 {td.above_vwap_days_10d}/10日｜均險 {td.avg_sri_risk_10d:.0f}</div>
            </div>
            <div class="metric-box">
                <div class="m-label">觀察買點 / 目標</div>
                <div class="m-val" style="font-size:0.86rem;">{a.entry_zone_low:.1f}~{a.entry_zone_high:.1f}</div>
                <div class="m-note">目標 {a.target_p:.1f} ({tgt_pct:+.1f}%)｜守 {a.stop_p:.1f}</div>
            </div>
        </div>
        <div class="health-list">{hl_html}</div>
        </div>"""
    )


def render_dark_chart(res: ComprehensiveStockResult) -> None:
    df = res.hist_df
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.62, 0.38]
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["close"], name="收盤價", line=dict(color="#58a6ff", width=2.5)), row=1, col=1)
    if "vwap_20" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["vwap_20"], name="20日均價(VWAP)", line=dict(color="#8b949e", width=1.2, dash="dashdot")), row=1, col=1)

    fig.add_hline(y=res.target_p, line_dash="dot", line_color="#3fb950", annotation_text=f"目標價 {res.target_p}", row=1, col=1)
    fig.add_hline(y=res.stop_p, line_dash="dash", line_color="#ff7b72", annotation_text=f"防守價 {res.stop_p}", row=1, col=1)

    fig.add_trace(go.Scatter(x=df.index, y=df["select_score"], name="選股綜合動能分", line=dict(color="#3fb950", width=2.2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["sri_risk"], name="個股風險 (SRI)", line=dict(color="#ff7b72", width=1.6, dash="dash")), row=2, col=1)

    fig.add_hrect(y0=65, y1=100, fillcolor="rgba(63,185,80,0.08)", line_width=0, row=2, col=1)
    fig.add_hline(y=65, line_dash="dot", line_color="#3fb950", opacity=0.6, row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0e14",
        plot_bgcolor="#161b22",
        height=500,
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="股價 (元)", gridcolor="#30363d", row=1, col=1)
    fig.update_yaxes(title_text="評分 / 風險", range=[0, 102], gridcolor="#30363d", row=2, col=1)
    fig.update_xaxes(gridcolor="#30363d")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})



# =========================================================
# 側邊欄：FinMind Token 與 v15.0 系統說明
# =========================================================
with st.sidebar:
    st.markdown("### ⚙️ 系統設定與連線狀態")
    st.text_input(
        "FinMind API Token（選填）",
        type="password",
        key="user_finmind_token",
        help="若遇到免費限流，可至 finmindtrade.com 免費申請 Token 填入。",
    )
    st.caption(
        "v15.0 行動版全方位儀表板：\n"
        "• 視覺升級：深藍科技介面 ＋ 台股標準紅漲綠跌 ＋ 2×5 導覽列\n"
        "• 全市場數據：即時國際指標(含迷你走勢)、三大法人買賣超、信用交易與融資 Top 30、台指期未平倉與 P/C Ratio、類股熱力圖、外資/投信連買連賣篩選\n"
        "• 量化核心完整保留：四維體質診斷(靜25%/動30%/前瞻25%/風控20%)、12劇本簡短建議、HTML(PDF)/MD/CSV報告匯出、10日績優價值 Top 10、ETF 潛力換股預測"
    )


# =========================================================
# Session State 初始化（導覽頁籤與自選股）
# =========================================================
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "首頁"
if "active_stock_id" not in st.session_state:
    st.session_state["active_stock_id"] = "2330"
if "watchlist" not in st.session_state:
    st.session_state["watchlist"] = ["2330", "2454", "2382", "2308", "6274", "2881"]
if "compact_home" not in st.session_state:
    st.session_state["compact_home"] = False


def _jump_to_stock(code: str) -> None:
    st.session_state["active_stock_id"] = str(code).strip().upper()
    st.session_state["nav_page"] = "個股"


# =========================================================
# 頂部標題列 ＋ 一鍵更新資料按鈕 ＋ 2×5 行動版導覽按鈕列
# =========================================================
hdr_l, hdr_r = st.columns([3.4, 1.3])
with hdr_l:
    st.markdown("### 📈 台股籌碼行情 & 量化體質儀表板")
    st.caption("資料來源：證交所 (TWSE)、櫃買中心 (TPEx)、期交所 (TAIFEX)、Yahoo & FinMind")
with hdr_r:
    st.write("")
    if st.button("🔄 更新即時資料", type="primary", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

NAV_ROW_1 = ["首頁", "個股", "法人", "融資", "期貨"]
NAV_ROW_2 = ["熱力圖", "選股", "價值Top10", "主動ETF", "批量"]

for row_items in (NAV_ROW_1, NAV_ROW_2):
    cols = st.columns(5, gap="small")
    for c_obj, label in zip(cols, row_items):
        with c_obj:
            is_cur = (st.session_state["nav_page"] == label)
            if st.button(
                label,
                key=f"nav_btn_{label}",
                type=("primary" if is_cur else "secondary"),
                use_container_width=True,
            ):
                st.session_state["nav_page"] = label
                st.rerun()

st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)

engine = QuantStockSelectionEngine()
value_scanner = QualityValueTop10Scanner(engine)
etf_predictor = ETFMimicPredictor(engine)
token_now = get_finmind_token()
cur_page = st.session_state["nav_page"]


# =========================================================
# 頁面 1：首頁（即時行情 & 國際指標 2 欄迷你折線圖卡片）
# =========================================================
if cur_page == "首頁":
    h_c1, h_c2 = st.columns([3, 1.3])
    with h_c1:
        st.markdown("#### 🌐 即時行情 & 國際指標")
    with h_c2:
        tog_lbl = "展開全部 20 項 ▾" if st.session_state["compact_home"] else "精簡顯示 ▴"
        if st.button(tog_lbl, key="toggle_compact_home", use_container_width=True):
            st.session_state["compact_home"] = not st.session_state["compact_home"]
            st.rerun()

    with st.spinner("正在載入台股與全球 20 項領先指標即時走勢..."):
        quotes = fetch_global_sparkline_quotes()

    render_global_sparkline_grid(quotes, compact=st.session_state["compact_home"])

    # 快捷入口：我的自選股快速跳轉單股診斷
    st.markdown("#### ⭐ 自選股快速診斷")
    wl = st.session_state["watchlist"]
    if wl:
        w_cols = st.columns(min(len(wl), 6))
        name_map_home = fetch_tw_stock_name_map(token_now)
        for idx, code in enumerate(wl[:6]):
            with w_cols[idx]:
                sname = name_map_home.get(code, "")
                btn_txt = f"{code}\n{sname[:3]}" if sname else code
                if st.button(btn_txt, key=f"wl_jump_{code}", use_container_width=True):
                    _jump_to_stock(code)
                    st.rerun()


# =========================================================
# 頁面 2：個股（v14.0 完整單股體質診斷 ＋ 情境建議 ＋ 報告匯出）
# =========================================================
elif cur_page == "個股":
    col_in, col_btn, col_wl = st.columns([2.6, 1.1, 1.0])
    with col_in:
        stock_input = st.text_input(
            "輸入台股代號（上市／上櫃自動偵測）",
            value=st.session_state["active_stock_id"],
            placeholder="例如 2330、2382、6274",
            label_visibility="collapsed",
        )
    with col_btn:
        if st.button("深度分析", type="primary", use_container_width=True):
            st.session_state["active_stock_id"] = stock_input.strip().upper()
    with col_wl:
        clean_cur = stock_input.strip().upper().replace(".TW", "").replace(".TWO", "")
        in_wl = clean_cur in st.session_state["watchlist"]
        if st.button("★ 已自選" if in_wl else "☆ 加自選", use_container_width=True):
            if clean_cur:
                if in_wl:
                    st.session_state["watchlist"].remove(clean_cur)
                else:
                    st.session_state["watchlist"].insert(0, clean_cur)
                st.rerun()

    if stock_input.strip():
        st.session_state["active_stock_id"] = stock_input.strip().upper()
        with st.spinner(f"正在解析 {stock_input.strip()} 靜態體質、動態動能、未來前瞻與總經指標..."):
            try:
                res = engine.run_analysis(stock_input.strip())
                tgt_pct = (res.target_p / res.close - 1) * 100
                stop_pct = (res.stop_p / res.close - 1) * 100

                _render_html(
                    f"### {res.display_name} &nbsp; <span class='{res.action_badge_cls}' style='vertical-align:middle;'>{res.action_tag}</span>"
                )
                st.caption(
                    f"基準日：{res.date} ｜ 收盤價：{res.close} 元 ｜ 籌碼資料：{res.stk_note}"
                )

                render_hero_selection_card(res)
                render_brief_advice_card(res)

                c1, c2, c3 = st.columns(3)
                with c1:
                    _render_html(
                        f"""<div class="risk-card">
                        <div class="card-title">🎯 建議觀察布局區</div>
                        <div class="card-value" style="font-size:1.35rem; color:#38bdf8;">{res.entry_zone_low:.1f} ~ {res.entry_zone_high:.1f}</div>
                        <div class="card-sub">參考 20 日均價與 ATR 回測</div>
                        </div>"""
                    )
                with c2:
                    _render_html(
                        f"""<div class="risk-card">
                        <div class="card-title">📈 波段目標價</div>
                        <div class="card-value" style="font-size:1.35rem; color:#ff5c5c;">{res.target_p:.1f} <span style="font-size:0.85rem;">元</span></div>
                        <div class="card-sub">潛在空間 {tgt_pct:+.1f}%</div>
                        </div>"""
                    )
                with c3:
                    _render_html(
                        f"""<div class="risk-card">
                        <div class="card-title">🛡️ 風控防守價</div>
                        <div class="card-value" style="font-size:1.35rem; color:#2ecc71;">{res.stop_p:.1f} <span style="font-size:0.85rem;">元</span></div>
                        <div class="card-sub">下檔空間 {stop_pct:+.1f}%</div>
                        </div>"""
                    )

                render_forward_outlook_card(res.forward_outlook)
                render_dynamic_momentum_card(res.dynamic_momentum)
                render_static_quality_card(res.static_quality)
                render_risk_control_card(res.risk_control)
                render_dark_chart(res)

                # 單股體質診斷一鍵輸出報告區
                st.markdown("#### 📄 輸出單股體質診斷報告")
                clean_code = res.symbol.split(".")[0]
                html_rep = build_single_stock_html_report(res)
                md_rep = build_single_stock_markdown_report(res)
                csv_rep = build_single_stock_csv_report(res)

                dl1, dl2, dl3 = st.columns(3)
                with dl1:
                    st.download_button(
                        label="🌐 完整報告 (.html｜可存PDF)",
                        data=html_rep.encode("utf-8"),
                        file_name=f"stock_report_{clean_code}_{res.date}.html",
                        mime="text/html",
                        use_container_width=True,
                    )
                with dl2:
                    st.download_button(
                        label="📝 文字報告 (.md)",
                        data=md_rep.encode("utf-8"),
                        file_name=f"stock_report_{clean_code}_{res.date}.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )
                with dl3:
                    st.download_button(
                        label="📊 近30日明細 (.csv)",
                        data=csv_rep,
                        file_name=f"stock_history_{clean_code}_{res.date}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with st.expander("📋 預覽／一鍵複製純文字診斷報告 (Markdown)"):
                    st.code(md_rep, language="markdown")

            except Exception as e:
                st.error(f"分析失敗：{e}")


# =========================================================
# 頁面 3：法人（三大法人買賣超卡片 ＋ 橫向比例長條圖 ＋ 近 15 日走勢）
# =========================================================
elif cur_page == "法人":
    st.markdown("#### 🏛️ 15:00 三大法人買賣超總覽")
    mkt_sel = st.radio(
        "市場切換",
        options=["上市 (TWSE)", "全市場 (FinMind)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    with st.spinner("正在載入三大法人最新買賣超數據..."):
        inst_data = fetch_twse_institutional_summary(mkt_sel, token_now)

    items = inst_data.get("items", {})
    tot = inst_data.get("total")
    dt_lbl = inst_data.get("date", "--")
    mkt_tag = "上市 TWSE" if "上市" in mkt_sel else "全市場"

    if not items:
        st.warning("暫時無法取得三大法人最新資料，請稍後重試或於側邊欄填入 FinMind Token。")
    else:
        ordered_keys = ["外資及陸資", "投信", "自營商 (自行)", "自營商 (避險)"]
        tiles = []
        for k in ordered_keys:
            d_k = items.get(k, {"buy": 0.0, "sell": 0.0, "net": 0.0})
            net_v = d_k["net"]
            cls = _tw_color_cls(net_v)
            tiles.append(
                f'<div class="stat-tile">'
                f'<div class="st-lbl">{k}</div>'
                f'<div class="st-val {cls}">{net_v:+,.2f} 億</div>'
                f'<div class="st-sub">買 {d_k["buy"]:,.1f} 億<br>賣 {d_k["sell"]:,.1f} 億</div>'
                f'</div>'
            )

        tot_html = ""
        if tot:
            t_cls = _tw_color_cls(tot["net"])
            tot_html = (
                f'<div class="stat-tile" style="margin-bottom:12px;">'
                f'<div class="st-lbl">三大法人合計</div>'
                f'<div class="st-val {t_cls}">{tot["net"]:+,.2f} 億</div>'
                f'<div class="st-sub">買 {tot["buy"]:,.1f} 億 ｜ 賣 {tot["sell"]:,.1f} 億</div>'
                f'</div>'
            )

        # 橫向比例長條圖（還原截圖底部樣式）
        max_abs = max([abs(items.get(k, {}).get("net", 0.0)) for k in ordered_keys] + [1.0])
        bars_html = []
        for k in ordered_keys:
            v = items.get(k, {}).get("net", 0.0)
            pct_w = max(3.0, min(100.0, abs(v) / max_abs * 100.0))
            col = _tw_color_hex(v)
            cls = _tw_color_cls(v)
            short_nm = k.replace(" (自行)", "(自行)").replace(" (避險)", "(避險)")
            bars_html.append(
                f'<div class="bar-row">'
                f'<div class="bar-name">{short_nm}</div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{pct_w:.1f}%; background:{col};"></div></div>'
                f'<div class="bar-num {cls}">{v:+,.2f} 億</div>'
                f'</div>'
            )

        _render_html(
            f"""<div class="dash-panel">
            <div class="panel-header">
                <div class="panel-title">三大法人買賣超 <span class="mkt-pill">{mkt_tag}</span></div>
                <span class="date-pill">{dt_lbl}</span>
            </div>
            <div class="stat-grid-2">{"".join(tiles)}</div>
            {tot_html}
            {"".join(bars_html)}
            <div class="card-sub" style="margin-top:10px;">來源：{inst_data['source']}</div>
            </div>"""
        )

        # 近 15 日外資與投信買賣超柱狀圖
        hist_i = inst_data.get("history_df", pd.DataFrame())
        if not hist_i.empty:
            fig_i = go.Figure()
            if "Foreign_Investor" in hist_i.columns:
                fig_i.add_trace(
                    go.Bar(
                        x=hist_i.index.strftime("%m/%d"),
                        y=hist_i["Foreign_Investor"],
                        name="外資 (億)",
                        marker_color=["#ff5c5c" if v >= 0 else "#2ecc71" for v in hist_i["Foreign_Investor"]],
                    )
                )
            if "Investment_Trust" in hist_i.columns:
                fig_i.add_trace(
                    go.Scatter(
                        x=hist_i.index.strftime("%m/%d"),
                        y=hist_i["Investment_Trust"],
                        name="投信 (億)",
                        mode="lines+markers",
                        line=dict(color="#38bdf8", width=2.2),
                    )
                )
            fig_i.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0a101d",
                plot_bgcolor="#131d2e",
                height=280,
                title="近 15 日外資(柱) 與 投信(線) 買賣超 (億元)",
                margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(orientation="h", y=1.08, x=0),
            )
            st.plotly_chart(fig_i, use_container_width=True, config={"displayModeBar": False})


# =========================================================
# 頁面 4：融資（信用交易 4 宮格 ＋ 融資增加/減少 Top 30）
# =========================================================
elif cur_page == "融資":
    st.markdown("#### 💳 信用交易 & 融資增減排行")
    with st.spinner("正在載入證交所信用交易與全市場融資增減明細..."):
        m_data = fetch_twse_margin_data(token_now)

    ov = m_data.get("overview", {})
    dt_m = m_data.get("date", "--")
    sdf = m_data.get("stocks_df", pd.DataFrame())

    if not ov:
        st.warning("暫時無法取得信用交易總覽，請稍後重試。")
    else:
        amt = ov.get("margin_amt_b")
        amt_prev = ov.get("margin_amt_prev_b")
        amt_diff = ov.get("margin_amt_diff_b")
        amt_buy = ov.get("margin_amt_buy_b")
        amt_sell = ov.get("margin_amt_sell_b")
        m_lots = ov.get("margin_lots")
        m_lots_d = ov.get("margin_lots_diff")
        s_lots = ov.get("short_lots")
        s_lots_d = ov.get("short_lots_diff")
        repay_b = ov.get("margin_amt_repay_b")
        repay_l = ov.get("margin_lots_repay")

        diff_cls = _tw_color_cls(amt_diff)
        ml_cls = _tw_color_cls(m_lots_d)
        sl_cls = _tw_color_cls(s_lots_d)

        amt_str = f"{amt:,.2f} 億" if amt is not None else "N/A"
        prev_str = f"前日餘額 {amt_prev:,.2f} 億" if amt_prev is not None else ""
        diff_str = f"{amt_diff:+,.2f} 億" if amt_diff is not None else "N/A"
        bs_str = f"資買 {amt_buy:,.1f} 億<br>資賣 {amt_sell:,.1f} 億" if (amt_buy is not None and amt_sell is not None) else ""
        ml_str = f"{m_lots:,.0f} 張" if m_lots is not None else "N/A"
        mld_str = f"增減 <span class='{ml_cls}'>{m_lots_d:+,.0f} 張</span>" if m_lots_d is not None else ""
        sl_str = f"{s_lots:,.0f} 張" if s_lots is not None else "N/A"
        sld_str = f"增減 <span class='{sl_cls}'>{s_lots_d:+,.0f} 張</span>" if s_lots_d is not None else ""
        repay_txt = f"融資現金償還：{repay_b:,.2f} 億元（{repay_l:,.0f} 張）" if (repay_b is not None and repay_l is not None) else f"來源：{m_data['source']}"

        _render_html(
            f"""<div class="dash-panel">
            <div class="panel-header">
                <div class="panel-title">信用交易 <span class="mkt-pill">上市 TWSE</span></div>
                <span class="date-pill">{dt_m}</span>
            </div>
            <div class="stat-grid-2">
                <div class="stat-tile">
                    <div class="st-lbl">融資金額餘額</div>
                    <div class="st-val">{amt_str}</div>
                    <div class="st-sub">{prev_str}</div>
                </div>
                <div class="stat-tile">
                    <div class="st-lbl">融資金額增減</div>
                    <div class="st-val {diff_cls}">{diff_str}</div>
                    <div class="st-sub">{bs_str}</div>
                </div>
                <div class="stat-tile">
                    <div class="st-lbl">融資張數餘額</div>
                    <div class="st-val">{ml_str}</div>
                    <div class="st-sub">{mld_str}</div>
                </div>
                <div class="stat-tile">
                    <div class="st-lbl">融券張數餘額</div>
                    <div class="st-val">{sl_str}</div>
                    <div class="st-sub">{sld_str}</div>
                </div>
            </div>
            <div class="card-sub">{repay_txt}</div>
            </div>"""
        )

    if not sdf.empty:
        mc1, mc2 = st.columns([2, 1])
        with mc1:
            m_dir = st.radio("排行方向", ["🔴 融資增加 Top 30", "🟢 融資減少 Top 30"], horizontal=True, label_visibility="collapsed")
        with mc2:
            inc_etf = st.checkbox("含 ETF", value=True, key="margin_inc_etf")

        view_df = sdf.copy()
        if not inc_etf:
            view_df = view_df[~view_df["is_etf"]]
        asc = "減少" in m_dir
        top30 = view_df.sort_values("融資增減(張)", ascending=asc).head(30).reset_index(drop=True)
        top30.insert(0, "名次", range(1, len(top30) + 1))
        st.dataframe(
            top30[["名次", "代號", "名稱", "融資增減(張)", "今日餘額(張)", "使用率(%)"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("目前證交所 MI_MARGN 個股明細未回傳（可能為假日維護或連線限流），稍後點選『更新即時資料』即可重試。")


# =========================================================
# 頁面 5：期貨（三大法人台指期 & 期權 ＋ 散戶小台多空比 2×3 卡片）
# =========================================================
elif cur_page == "期貨":
    st.markdown("#### 📈 14:20 台指期貨 (TAIFEX)")
    st.caption("全日盤成交淨口數 14:20 後、未平倉 14:50 後更新")

    with st.spinner("正在載入三大法人台指期未平倉、P/C Ratio 與散戶小台多空比..."):
        fut = fetch_taifex_futures_summary(token_now)

    f_d = fut.get("foreign")
    t_d = fut.get("trust")
    d_d = fut.get("dealer")
    pc = fut.get("pc_ratio")
    rm = fut.get("retail_mtx")

    def _fut_tile(title: str, val_txt: str, val_num: Optional[float], sub_html: str, focus: bool = False) -> str:
        cls = _tw_color_cls(val_num)
        ext = " stat-tile-focus" if focus else ""
        return (
            f'<div class="stat-tile{ext}">'
            f'<div class="st-lbl">{title}</div>'
            f'<div class="st-val {cls}">{val_txt}</div>'
            f'<div class="st-sub">{sub_html}</div>'
            f'</div>'
        )

    tile_1 = _fut_tile(
        "外資未平倉",
        f"{f_d['oi_net']:+,} 口" if f_d else "N/A",
        f_d["oi_net"] if f_d else None,
        f"多 {f_d['oi_long']:,}<br>空 {f_d['oi_short']:,} 口" if f_d else "需 FinMind 期貨資料",
    )
    tile_2 = _fut_tile(
        "外資當日",
        f"{f_d['day_net']:+,} 口" if f_d else "N/A",
        f_d["day_net"] if f_d else None,
        f"多 {f_d['day_long']:,}<br>空 {f_d['day_short']:,} 口" if f_d else "需 FinMind 期貨資料",
        focus=True,
    )
    tile_3 = _fut_tile(
        "投信未平倉",
        f"{t_d['oi_net']:+,} 口" if t_d else "N/A",
        t_d["oi_net"] if t_d else None,
        f"當日交易 <span class='{_tw_color_cls(t_d['day_net'])}'>{t_d['day_net']:+,} 口</span>" if t_d else "需 FinMind 期貨資料",
    )
    tile_4 = _fut_tile(
        "自營未平倉",
        f"{d_d['oi_net']:+,} 口" if d_d else "N/A",
        d_d["oi_net"] if d_d else None,
        f"當日交易 <span class='{_tw_color_cls(d_d['day_net'])}'>{d_d['day_net']:+,} 口</span>" if d_d else "需 FinMind 期貨資料",
    )

    if pc and pc.get("oi_pc_pct") is not None:
        pc_v = pc["oi_pc_pct"]
        pc_dir = 1.0 if pc_v >= 100.0 else -1.0
        pc_bias = "≥100% 偏多" if pc_v >= 100.0 else "<100% 偏空"
        vol_txt = f"量比 {pc['vol_pc_pct']:.1f}%" if pc.get("vol_pc_pct") is not None else ""
        tile_5 = _fut_tile("選擇權 P/C Ratio", f"{pc_v:.2f}%", pc_dir, f"{pc_bias}<br>{vol_txt}")
    else:
        tile_5 = _fut_tile("選擇權 P/C Ratio", "N/A", None, "期交所 OpenAPI 暫無回傳")

    if rm:
        tile_6 = _fut_tile(
            "散戶小台多空比",
            f"{rm['ratio_pct']:+.2f}%",
            rm["ratio_pct"],
            f"淨部位 {rm['retail_net']:+,} 口<br>總 OI {rm['total_oi']:,}",
        )
    else:
        tile_6 = _fut_tile("散戶小台多空比", "N/A", None, "需 FinMind MTX 資料")

    _render_html(
        f"""<div class="dash-panel">
        <div class="panel-header">
            <div class="panel-title">三大法人台指期 & 期權</div>
            <span class="date-pill">{fut['date']}</span>
        </div>
        <div class="stat-grid-2">{tile_1}{tile_2}{tile_3}{tile_4}{tile_5}{tile_6}</div>
        <div class="card-sub">※ 期交所每日盤後合併前日夜盤＋當日日盤公布三大法人期貨口數；散戶小台多空比通常視為反向指標。</div>
        </div>"""
    )

    tx_h = fut.get("tx_history", pd.DataFrame())
    if not tx_h.empty:
        fig_f = go.Figure(
            go.Bar(
                x=tx_h.index.strftime("%m/%d"),
                y=tx_h["open_interest_net"],
                marker_color=["#ff5c5c" if v >= 0 else "#2ecc71" for v in tx_h["open_interest_net"]],
                name="外資台指期未平倉淨口數",
            )
        )
        fig_f.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0a101d",
            plot_bgcolor="#131d2e",
            height=260,
            title="近 15 日外資台指期未平倉淨口數變化",
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_f, use_container_width=True, config={"displayModeBar": False})


# =========================================================
# 頁面 6：熱力圖（類股漲跌熱力圖：台股類股 / 電子族群 / 美股板塊）
# =========================================================
elif cur_page == "熱力圖":
    st.markdown("#### 🔥 類股漲跌熱力圖")
    hm_mode = st.radio(
        "熱力圖切換",
        options=["🏛️ 台股類股", "⚡ 電子族群", "🇺🇸 美股板塊"],
        horizontal=True,
        label_visibility="collapsed",
    )

    tiles_data: List[Dict] = []
    if hm_mode == "🇺🇸 美股板塊":
        with st.spinner("正在載入美股 12 大板塊 ETF 漲跌幅..."):
            tiles_data = fetch_us_sector_heatmap()
    else:
        with st.spinner("正在計算全台股類股與族群最新漲跌熱力圖..."):
            day_df = fetch_tw_stock_day_changes()
            if not day_df.empty:
                if hm_mode == "⚡ 電子族群":
                    for grp_name, codes in TECH_THEME_GROUPS.items():
                        sub = day_df[day_df["stock_id"].isin(codes)]
                        if not sub.empty:
                            avg_p = float(sub["pct"].mean())
                            tiles_data.append(
                                {
                                    "name": grp_name,
                                    "pct": round(avg_p, 2),
                                    "sub": f"{len(sub)} 檔",
                                    "members": sub.sort_values("pct", ascending=False),
                                }
                            )
                else:
                    ind_map = fetch_tw_industry_map(token_now)
                    if ind_map:
                        day_df["cat"] = day_df["stock_id"].map(ind_map)
                        valid_cat = day_df.dropna(subset=["cat"])
                        for cat_nm, grp in valid_cat.groupby("cat"):
                            if len(grp) < 4:
                                continue
                            # 依成交金額加權近似類股指數表現
                            w = grp["trade_value"].clip(lower=1.0)
                            w_pct = float(np.average(grp["pct"], weights=w))
                            tiles_data.append(
                                {
                                    "name": cat_nm,
                                    "pct": round(w_pct, 2),
                                    "sub": f"{len(grp)} 檔",
                                    "members": grp.sort_values("pct", ascending=False),
                                }
                            )
                    else:
                        # 若 FinMind 分類表暫無回應，改用熱門族群呈現
                        for grp_name, codes in TECH_THEME_GROUPS.items():
                            sub = day_df[day_df["stock_id"].isin(codes)]
                            if not sub.empty:
                                tiles_data.append(
                                    {
                                        "name": grp_name,
                                        "pct": round(float(sub["pct"].mean()), 2),
                                        "sub": f"{len(sub)} 檔",
                                        "members": sub.sort_values("pct", ascending=False),
                                    }
                                )
        tiles_data.sort(key=lambda x: x["pct"], reverse=True)

    if not tiles_data:
        st.warning("目前無法取得即時漲跌資料，請稍後點選『更新即時資料』。")
    else:
        html_tiles = []
        for t in tiles_data[:18]:
            bg = _heat_tile_bg(t["pct"])
            html_tiles.append(
                f'<div class="heat-tile" style="background:{bg};">'
                f'<div class="heat-name">{t["name"]}</div>'
                f'<div class="heat-pct">{t["pct"]:+.2f}%</div>'
                f'<div class="heat-sub">{t["sub"]}</div>'
                f'</div>'
            )
        _render_html(
            f"""<div class="dash-panel">
            <div class="panel-header">
                <div class="panel-title">選擇下方類股可展開成分股明細</div>
                <span style="font-size:0.75rem; color:#9fb0c7;">跌 🟩⬛🟥 漲</span>
            </div>
            <div class="heat-grid">{"".join(html_tiles)}</div>
            </div>"""
        )

        # 展開特定類股成分股
        if hm_mode != "🇺🇸 美股板塊":
            sel_sec = st.selectbox("展開類股／族群成分股明細", options=[t["name"] for t in tiles_data[:18]])
            match_t = next((t for t in tiles_data if t["name"] == sel_sec), None)
            if match_t and isinstance(match_t["members"], pd.DataFrame) and not match_t["members"].empty:
                m_df = match_t["members"][["stock_id", "stock_name", "close", "pct"]].head(20).copy()
                m_df.columns = ["代號", "名稱", "收盤價", "漲跌幅(%)"]
                st.dataframe(m_df, use_container_width=True, hide_index=True)


# =========================================================
# 頁面 7：選股（籌碼篩選：外資連買 / 投信連買 / 投信首買 / 外資翻多 / 連賣）
# =========================================================
elif cur_page == "選股":
    st.markdown("#### 🎯 籌碼篩選（全市場盤後連買連賣雷達）")
    s_c1, s_c2 = st.columns([2.5, 1.3])
    with s_c1:
        sig_choice = st.radio(
            "選擇籌碼訊號",
            options=["🔴 外資連買", "🔴 投信連買", "🔴 投信首買", "🔴 外資翻多", "🟢 外資連賣", "🟢 投信連賣"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with s_c2:
        excl_etf = st.checkbox("不含 ETF / 特別股", value=True, key="chip_excl_etf")

    with st.spinner("正在掃描近 10 個交易日全市場三大法人買賣超紀錄..."):
        streak_df, t86_date = fetch_twse_t86_streaks(lookback_days=10)

    if streak_df.empty:
        st.warning(f"暫時無法取得證交所 T86 連買資料（{t86_date}），可改用『💎 價值Top10』或『🔍 個股』進行深度分析。")
    else:
        st.caption(f"※ 以最新法人盤後資料為準（{t86_date}）")
        sub = streak_df[~streak_df["is_etf_or_pref"]].copy() if excl_etf else streak_df.copy()

        if "外資連買" in sig_choice:
            sub = sub[sub["f_buy_days"] >= 3].sort_values(["f_buy_days", "f_buy_cum"], ascending=False)
            disp = sub[["代號", "名稱", "f_buy_days", "f_buy_cum", "f_today", "close", "pct"]].head(30)
            disp.columns = ["代號", "股票", "連續(日)", "累計(張)", "今日(張)", "收盤價", "漲跌(%)"]
        elif "投信連買" in sig_choice:
            sub = sub[sub["t_buy_days"] >= 3].sort_values(["t_buy_days", "t_buy_cum"], ascending=False)
            disp = sub[["代號", "名稱", "t_buy_days", "t_buy_cum", "t_today", "close", "pct"]].head(30)
            disp.columns = ["代號", "股票", "連續(日)", "累計(張)", "今日(張)", "收盤價", "漲跌(%)"]
        elif "投信首買" in sig_choice:
            sub = sub[sub["t_first_buy"]].sort_values("t_today", ascending=False)
            disp = sub[["代號", "名稱", "t_today", "f_today", "close", "pct"]].head(30)
            disp.columns = ["代號", "股票", "投信今日(張)", "外資今日(張)", "收盤價", "漲跌(%)"]
        elif "外資翻多" in sig_choice:
            sub = sub[sub["f_turn_bull"]].sort_values("f_today", ascending=False)
            disp = sub[["代號", "名稱", "f_today", "t_today", "close", "pct"]].head(30)
            disp.columns = ["代號", "股票", "外資今日(張)", "投信今日(張)", "收盤價", "漲跌(%)"]
        elif "外資連賣" in sig_choice:
            sub = sub[sub["f_sell_days"] >= 3].sort_values(["f_sell_days", "f_sell_cum"], ascending=[False, True])
            disp = sub[["代號", "名稱", "f_sell_days", "f_sell_cum", "f_today", "close", "pct"]].head(30)
            disp.columns = ["代號", "股票", "連賣(日)", "累計(張)", "今日(張)", "收盤價", "漲跌(%)"]
        else:
            sub = sub[sub["t_sell_days"] >= 3].sort_values(["t_sell_days", "t_sell_cum"], ascending=[False, True])
            disp = sub[["代號", "名稱", "t_sell_days", "t_sell_cum", "t_today", "close", "pct"]].head(30)
            disp.columns = ["代號", "股票", "連賣(日)", "累計(張)", "今日(張)", "收盤價", "漲跌(%)"]

        st.markdown(f"**共篩出 {len(sub)} 檔（顯示前 {len(disp)} 檔）**")
        st.dataframe(disp, use_container_width=True, hide_index=True)

        if not disp.empty:
            q_col1, q_col2 = st.columns([3, 1.2])
            with q_col1:
                pick_to_diag = st.selectbox(
                    "一鍵跳轉至『個股體質診斷』深度檢視",
                    options=[f"{r['代號']} {r['股票']}" for _, r in disp.iterrows()],
                    label_visibility="collapsed",
                )
            with q_col2:
                if st.button("🔍 深度診斷此股", type="primary", use_container_width=True):
                    _jump_to_stock(pick_to_diag.split()[0])
                    st.rerun()


# =========================================================
# 頁面 8：價值Top10（v14.0 前 10 日整體數據 × 籌碼 × 未來因子 績優價值佈局 Top 10）
# =========================================================
elif cur_page == "價值Top10":
    today_str = datetime.date.today().strftime("%Y-%m-%d")
    st.markdown(f"#### 💎 績優價值佈局股 Top 10｜前 10 日數據 × 籌碼 × 未來因子（{today_str}）")
    st.caption(
        "捨棄單日雜訊，結合【靜態體質 30% ＋ 近 10 日籌碼 25% ＋ 未來前瞻 25% ＋ 近 10 日趨勢風控 20%】評選最具護城河與續航力的前 10 檔。"
    )

    with st.expander("⚙️ 進階 10 日評估門檻與排序微調（預設已最佳化）", expanded=False):
        v_col1, v_col2, v_col3 = st.columns(3)
        with v_col1:
            val_scope = st.selectbox("掃描市場範圍", options=["全市場（上市＋上櫃）", "僅上市中大型股"], index=0)
            val_sort_by = st.selectbox(
                "Top 10 排序主軸",
                options=["10日多維綜合分（體質＋10日籌碼＋未來因子）", "靜態體質分數優先（需符合10日達標）"],
                index=0,
            )
            val_scan_limit = st.select_slider("第二關深度評估池檔數", options=[25, 35, 45], value=35)
        with v_col2:
            val_min_q = st.slider("達標最低靜態體質分數", min_value=60, max_value=80, value=68, step=2)
            val_min_fwd = st.slider("達標最低未來前瞻分數", min_value=45, max_value=70, value=54, step=2)
        with v_col3:
            val_min_chip10 = st.slider("達標最低 10 日籌碼分數", min_value=40, max_value=70, value=50, step=2)
            val_max_pe = st.slider("第一關本益比上限 (PE)", min_value=16, max_value=40, value=28, step=2)
            val_min_yield = st.slider("第一關殖利率初篩 (%)", min_value=0.0, max_value=5.0, value=2.0, step=0.5)

    if st.button("⚡ 一鍵產生【10日數據×籌碼×未來因子】績優價值 Top 10", type="primary", use_container_width=True):
        st_box = st.empty()
        p_bar = st.progress(0)

        st_box.caption("📡 [第一階段] 正在向證交所／櫃買中心擷取全台股估值、殖利率與流動性快照...")
        mkt_df, mkt_snap_msg = fetch_tw_market_snapshot()
        p_bar.progress(0.12)

        def _on_val_progress(cur_i: int, tot_n: int, tid_str: str):
            st_box.caption(f"🔬 [第二階段 10日多維評估] ({cur_i}/{tot_n}) 正在計算 {tid_str} 前10日數據、籌碼健康與未來前瞻...")
            p_bar.progress(0.12 + 0.88 * (cur_i / max(tot_n, 1)))

        top10_picks, all_val_picks = value_scanner.run_top10_scan(
            market_df=mkt_df,
            market_scope=val_scope,
            max_pe=float(val_max_pe),
            min_yield=float(val_min_yield),
            scan_limit=int(val_scan_limit),
            min_quality_score=int(val_min_q),
            min_outlook_score=int(val_min_fwd),
            min_chip_10d_score=int(val_min_chip10),
            sort_by=val_sort_by,
            progress_cb=_on_val_progress,
        )
        p_bar.empty()
        st_box.empty()

        st.session_state["daily_value_top10_v15"] = {
            "run_date": today_str,
            "run_time": datetime.datetime.now().strftime("%H:%M:%S"),
            "snap_msg": mkt_snap_msg,
            "sort_by": val_sort_by,
            "scanned_cnt": len(all_val_picks),
            "strict_cnt": sum(1 for p in all_val_picks if p.is_strict_qualified),
            "top10": top10_picks,
            "all_picks": all_val_picks,
        }

    if "daily_value_top10_v15" in st.session_state:
        dv = st.session_state["daily_value_top10_v15"]
        top10: List[ValueTopPick] = dv["top10"]
        st.caption(
            f"評估時間：{dv['run_date']} {dv['run_time']} ｜ 排序：{dv['sort_by']} ｜ 完成 {dv['scanned_cnt']} 檔（嚴格達標 {dv['strict_cnt']} 檔）"
        )
        if top10:
            summary_rows = []
            for rank_idx, p in enumerate(top10, start=1):
                a, q, td = p.analysis, p.analysis.static_quality, p.analysis.ten_day_metrics
                tgt_pct = (a.target_p / a.close - 1.0) * 100.0
                summary_rows.append(
                    {
                        "名次": rank_idx,
                        "標的": p.display_name,
                        "狀態": p.tier_badge,
                        "10日多維分": p.value_10d_score,
                        "體質(30%)": p.quality_score,
                        "10日籌碼(25%)": p.chip_10d_score,
                        "前瞻(25%)": p.outlook_score,
                        "10日趨勢(20%)": p.trend_10d_score,
                        "ROE(%)": q.roe_pct,
                        "PE(x)": q.pe,
                        "殖利率(%)": q.div_yield_pct,
                        "收盤價": a.close,
                        "觀察買點": f"{a.entry_zone_low:.1f}~{a.entry_zone_high:.1f}",
                        "目標價": f"{a.target_p:.1f} ({tgt_pct:+.1f}%)",
                    }
                )
            top10_df = pd.DataFrame(summary_rows)
            st.dataframe(top10_df, use_container_width=True, hide_index=True)

            st.download_button(
                label="📥 下載 10日多維績優價值 Top 10 報表 (.csv)",
                data=top10_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"tw_value_10d_top10_{dv['run_date']}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            for rank_idx, p in enumerate(top10, start=1):
                render_value_top10_card(rank_idx, p)


# =========================================================
# 頁面 9：主動ETF（2×3 主動式 ETF 看板 ＋ 0056 / 主動ETF 未來 3～6 個月潛力換股預測）
# =========================================================
elif cur_page == "主動ETF":
    st.markdown("#### 🤖 主動式 ETF 追蹤 & 潛力換股預測")

    if "selected_active_etf" not in st.session_state:
        st.session_state["selected_active_etf"] = "00981A"

    # 2x3 主動式 ETF 卡片網格（還原截圖版面）
    etf_cards_html = []
    for item in ACTIVE_ETF_SHOWCASE:
        is_act = (st.session_state["selected_active_etf"] == item["code"])
        cls_extra = " etf-mini-card-active" if is_act else ""
        etf_cards_html.append(
            f'<div class="etf-mini-card{cls_extra}">'
            f'<div class="etf-code">{item["code"]} {item["name"]}</div>'
            f'<div class="etf-meta">{item["style"]}</div>'
            f'</div>'
        )
    _render_html(f'<div class="etf-mini-grid">{"".join(etf_cards_html)}</div>')

    # 快速切換欲檢視的主動 ETF 或 0056
    etf_options = [f"{x['code']} {x['name']}" for x in ACTIVE_ETF_SHOWCASE] + ["0056 元大高股息（被動規則模擬）"]
    sel_etf_lbl = st.selectbox("切換檢視與模擬之目標 ETF", options=etf_options)
    sel_code = sel_etf_lbl.split()[0]
    st.session_state["selected_active_etf"] = sel_code

    # 即時市價卡片
    etf_px_df = _fetch_yf(f"{sel_code}.TW", (datetime.date.today() - datetime.timedelta(days=20)).strftime("%Y-%m-%d"), (datetime.date.today() + datetime.timedelta(days=1)).strftime("%Y-%m-%d"))
    if not etf_px_df.empty and "Close" in etf_px_df.columns:
        c_s = pd.to_numeric(etf_px_df["Close"], errors="coerce").dropna()
        if len(c_s) >= 2:
            p_now, p_prev = float(c_s.iloc[-1]), float(c_s.iloc[-2])
            d_p = p_now - p_prev
            d_pct = (d_p / p_prev * 100.0) if p_prev > 0 else 0.0
            vol_lots = int(round(float(etf_px_df["Volume"].iloc[-1]) / 1000.0)) if "Volume" in etf_px_df else 0
            p_cls = _tw_color_cls(d_p)
            _render_html(
                f"""<div class="dash-panel">
                <div class="panel-header">
                    <div class="panel-title">💰 {sel_etf_lbl} 最新市價快照</div>
                    <span class="date-pill">{c_s.index[-1].strftime('%Y/%m/%d')}</span>
                </div>
                <div class="stat-grid-2">
                    <div class="stat-tile">
                        <div class="st-lbl">收盤市價</div>
                        <div class="st-val {p_cls}">{p_now:.2f}</div>
                        <div class="st-sub {p_cls}">{d_p:+.2f} ({d_pct:+.2f}%)</div>
                    </div>
                    <div class="stat-tile">
                        <div class="st-lbl">前日收盤 / 成交量</div>
                        <div class="st-val" style="font-size:1.25rem;">{p_prev:.2f}</div>
                        <div class="st-sub">成交 {vol_lots:,} 張</div>
                    </div>
                </div>
                </div>"""
            )

    # 銜接 v14.0 的 ETF 未來 3～6 個月潛力換股預測引擎
    matched_showcase = next((x for x in ACTIVE_ETF_SHOWCASE if x["code"] == sel_code), None)
    if sel_code == "0056":
        preset = ETF_PRESETS["0056 元大高股息（被動規則模擬）"]
        default_hold = preset["default_holdings"]
    else:
        preset = ETF_PRESETS[matched_showcase["preset_key"]]
        default_hold = matched_showcase["default_holdings"]

    st.info(f"**預測邏輯**：{preset['desc']}")
    ep1, ep2 = st.columns(2)
    with ep1:
        top_k = st.slider("輸出未來 3～6 個月潛力入選檔數", min_value=1, max_value=5, value=5, step=1)
    with ep2:
        scan_depth = st.select_slider("第二關深度精算規模", options=[12, 18, 25], value=18)

    holdings_text = st.text_area(
        f"{sel_code} 現有核心持股（自動排除並作為 DNA 學習範本，可隨時從官網複製最新持股貼上）",
        value=default_hold,
        height=80,
        key=f"v15_hold_{sel_code}",
    )
    extra_pool_text = st.text_input(
        "額外指定強制評分的口袋名單（選填，逗號分隔）",
        value="",
        placeholder="例如：2383, 6274, 3324",
    )

    if st.button(f"🚀 啟動 {sel_code} 未來 3～6 個月潛力換股預測", type="primary", use_container_width=True):
        holding_ids = etf_predictor.parse_ticker_set(holdings_text)
        extra_ids = [x for x in etf_predictor.parse_ticker_set(extra_pool_text) if x not in set(holding_ids)]

        status_box = st.empty()
        prog_bar = st.progress(0)
        status_box.caption("📡 [第一階段] 正在向證交所／櫃買中心批次擷取全台股估值與流動性快照...")
        market_df, snap_msg = fetch_tw_market_snapshot()
        prog_bar.progress(0.15)

        dna_profile: Optional[ETFDnaProfile] = None
        if preset["mode"] == "active_dna":
            dna_profile = etf_predictor.extract_active_dna(
                holding_ids=holding_ids,
                style_bias=preset.get("style_bias", "growth_tech"),
                status_callback=lambda m: status_box.caption(m),
            )
        prog_bar.progress(0.38)

        shortlist = etf_predictor.pre_filter_candidates(
            market_df=market_df,
            exclude_ids=holding_ids,
            mode=preset["mode"],
            dna=dna_profile,
            scan_limit=scan_depth,
        )
        final_pool = list(dict.fromkeys(extra_ids + shortlist))[: max(scan_depth, len(extra_ids) + 8)]

        candidates: List[ETFPredictionCandidate] = []
        total_eval = max(len(final_pool), 1)
        for idx, tid in enumerate(final_pool):
            status_box.caption(f"🔬 [第二階段深度精算] ({idx + 1}/{len(final_pool)}) 評估候選股 {tid} 前瞻動能與投信買盤...")
            try:
                res_item = engine.run_analysis(tid, lookback_days=25, fast_batch=True)
                candidates.append(etf_predictor.score_candidate(res_item, mode=preset["mode"], dna=dna_profile))
            except Exception:
                pass
            prog_bar.progress(0.38 + 0.62 * ((idx + 1) / total_eval))

        prog_bar.empty()
        status_box.empty()
        candidates.sort(key=lambda x: (x.match_score, x.analysis.total_score), reverse=True)
        st.session_state["etf_pred_result_v15"] = {
            "etf_name": sel_etf_lbl,
            "snap_msg": snap_msg,
            "excluded_cnt": len(holding_ids),
            "evaluated_cnt": len(candidates),
            "dna": dna_profile,
            "top_picks": candidates[:top_k],
            "all_candidates": candidates,
        }

    if "etf_pred_result_v15" in st.session_state:
        pred = st.session_state["etf_pred_result_v15"]
        st.caption(
            f"資料來源：{pred['snap_msg']} ｜ 排除現有持股 {pred['excluded_cnt']} 檔 ｜ 完成深度精算 {pred['evaluated_cnt']} 檔"
        )
        if pred["dna"] is not None:
            render_etf_dna_card(pred["etf_name"], pred["dna"])
        for rank_i, cand in enumerate(pred["top_picks"], start=1):
            render_etf_prediction_card(rank_i, cand)


# =========================================================
# 頁面 10：批量（自選股追蹤 ＋ 多股批量選股排行）
# =========================================================
elif cur_page == "批量":
    st.markdown("#### ⭐ 自選股管理 & 多股批量選股排行")
    default_batch_str = ", ".join(st.session_state["watchlist"])
    batch_input = st.text_area(
        "輸入或編輯自選候選股（支援逗號、空白或換行分隔，自動依四維綜合選股總分排序）",
        value=default_batch_str,
        height=76,
    )
    b1, b2 = st.columns([2.2, 1.2])
    with b1:
        run_batch = st.button("🚀 開始多股四維評比排行", type="primary", use_container_width=True)
    with b2:
        if st.button("💾 儲存為自選清單", use_container_width=True):
            parsed_wl = etf_predictor.parse_ticker_set(batch_input)
            if parsed_wl:
                st.session_state["watchlist"] = parsed_wl
                st.success(f"已更新自選清單（共 {len(parsed_wl)} 檔）")

    if run_batch:
        tickers = etf_predictor.parse_ticker_set(batch_input)
        if not tickers:
            st.warning("請先輸入至少一檔台股代號。")
        else:
            rows = []
            prog = st.progress(0)
            status_txt = st.empty()
            for idx, tid in enumerate(tickers):
                status_txt.caption(f"正在評比 ({idx + 1}/{len(tickers)})：{tid} ...")
                try:
                    r = engine.run_analysis(tid, lookback_days=20, fast_batch=True)
                    g_i, g_lbl, _, _ = get_selection_grade(r.total_score)
                    r_i, _, _, _ = get_risk_light(r.risk_control.sri_risk)
                    tgt_pct = (r.target_p / r.close - 1) * 100

                    tags = []
                    if r.dynamic_momentum.is_squeeze_breakout:
                        tags.append("🔥壓縮突破")
                    if r.dynamic_momentum.is_stealth_accum:
                        tags.append("💎法人吸納")
                    if r.dynamic_momentum.trust_consec_buy >= 3:
                        tags.append(f"🏦投信連買{r.dynamic_momentum.trust_consec_buy}日")
                    if r.dynamic_momentum.rs_new_high_60d:
                        tags.append("📈RS創高")

                    rows.append(
                        {
                            "_sort_score": r.total_score,
                            "標的": r.display_name,
                            "綜合總分": f"{g_i} {r.total_score} ({g_lbl.split()[0]})",
                            "簡短劇本": r.brief_advice.archetype_title.split("｜")[0],
                            "體質(25%)": r.static_quality.quality_score,
                            "動能(30%)": r.dynamic_momentum.dynamic_score,
                            "前瞻(25%)": r.forward_outlook.outlook_score,
                            "風控(20%)": f"{r_i} {r.risk_control.risk_safety_score}",
                            "10日籌碼": r.ten_day_metrics.chip_10d_score,
                            "亮點訊號": " ".join(tags) if tags else "-",
                            "收盤價": r.close,
                            "觀察布局區": f"{r.entry_zone_low:.1f}~{r.entry_zone_high:.1f}",
                            "波段目標": f"{r.target_p:.1f} ({tgt_pct:+.1f}%)",
                            "防守價": r.stop_p,
                        }
                    )
                except Exception as e:
                    rows.append(
                        {
                            "_sort_score": -1,
                            "標的": tid,
                            "綜合總分": f"失敗({str(e)[:12]})",
                            "簡短劇本": "-",
                            "體質(25%)": None,
                            "動能(30%)": None,
                            "前瞻(25%)": None,
                            "風控(20%)": "-",
                            "10日籌碼": None,
                            "亮點訊號": "-",
                            "收盤價": None,
                            "觀察布局區": "-",
                            "波段目標": "-",
                            "防守價": None,
                        }
                    )
                prog.progress((idx + 1) / len(tickers))
            prog.empty()
            status_txt.empty()
            res_df = pd.DataFrame(rows).sort_values("_sort_score", ascending=False).drop(columns=["_sort_score"])
            st.session_state["batch_results_v15"] = res_df

    if "batch_results_v15" in st.session_state and not st.session_state["batch_results_v15"].empty:
        st.dataframe(st.session_state["batch_results_v15"], use_container_width=True, hide_index=True)
