import io
import os
import re
import json
import shutil
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from datetime import date
from PIL import Image

st.set_page_config(
    page_title="Chip Image Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.5rem;
        padding-left: 1.6rem;
        padding-right: 1.6rem;
    }
    h1 { font-size: 1.7rem !important; margin-bottom: 0.2rem !important; }
    h2 { font-size: 1.2rem !important; margin-top: 0.4rem !important; }
    h3 { font-size: 1.05rem !important; margin-top: 0.3rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# 本機持久化路徑（在本機執行時會永久保存紀錄與已歸檔圖檔）
DB_FILE = "experiment_records.json"
IMAGE_STORE_DIR = "saved_experiments"
VALID_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


# ==========================================
# 0. 完整預設實驗參數資料庫與歷史紀錄讀寫
# ==========================================

DEFAULT_WEEK_PROTOCOLS = [
    {
        "Week": "Week 1",
        "Experiment_Date": "2026-10-01",
        "Condition_Tag": "PureCol_2.0_Indirect_2.2mm",
        "Collagen_Type": "PureCol EZ Gel (Cat.5074, Lot A323, Exp.2026/08 已過期)",
        "Stock_Conc": "~5.0 mg/mL (預中和 DMEM/F-12)",
        "Final_Conc_mg_mL": 2.0,
        "Neutralization_Recipe": "原液以培養基直接稀釋至 2.0 mg/mL (無需額外加 NaOH)",
        "Target_pH": "7.2 - 7.4 (預中和)",
        "Polymerization_Cond": "37C 培養箱 30-45 min (全流道注完統一固化)",
        "Chip_Geometry": "3平行流道 / 中道寬1.4mm / 高0.4mm / 矩形微柱0.6mm間隙0.6mm",
        "Surface_Hydrophobicity": "氧電漿鍵合後靜置回復疏水性",
        "Sterilization_Method": "UV 照射 15-30 min",
        "Channel_1_Content": "Huh7-GFP + 2.0 mg/mL PureCol (1% FBS)",
        "Channel_2_Content": "無細胞純膠屏障 2.0 mg/mL PureCol (1% FBS)",
        "Channel_3_Content": "HAAF (NF/CAF) + 2.0 mg/mL PureCol (10% FBS) 或 10% FBS 培養基",
        "Diffusion_Gap_mm": 2.2,
        "Injection_Order": "依序連續灌注 Ch1 -> Mid -> Ch3 (流道間未先預固化)",
        "Injection_Volume_Method": "約 10-15 uL/道 / P20 微量移液器冰上操作",
        "Cancer_Cell_Info": "Huh7-GFP / 1x10^6 cells/mL",
        "Stromal_Cell_Info": "HAAF (NF / TGF-beta 10 ng/mL 72hr 誘導 CAF) / 1x10^6 cells/mL",
        "Fluorescence_Labeling": "單色標記 (僅 Huh7-GFP)",
        "Serum_Maintenance": "Ch1: 1% FBS, Ch3: 10% FBS / 每24hr換液 / 培養皿周圍加 3 mL PBS 保濕",
        "Imaging_Setup": "Leica 倒立螢光顯微鏡 / 500 um 比例尺 / 每24hr拍攝 (Day 0 - Day 5)",
        "Observation_Result": "有效組(C1-2, CAF1)均無跨介面遷移；C1-1 氣泡與結塊、NF1-1 溢流、NF1-2 結塊。",
    },
    {
        "Week": "Week 2",
        "Experiment_Date": "2026-10-08",
        "Condition_Tag": "PureCol_2.0_Indirect_2.2mm",
        "Collagen_Type": "PureCol EZ Gel (Cat.5074, Lot A323, Exp.2026/08 已過期)",
        "Stock_Conc": "~5.0 mg/mL (預中和 DMEM/F-12)",
        "Final_Conc_mg_mL": 2.0,
        "Neutralization_Recipe": "原液以培養基直接稀釋至 2.0 mg/mL (無需額外加 NaOH)",
        "Target_pH": "7.2 - 7.4 (預中和)",
        "Polymerization_Cond": "37C 培養箱 30-45 min (全流道注完統一固化)",
        "Chip_Geometry": "3平行流道 / 中道寬1.4mm / 高0.4mm / 矩形微柱0.6mm間隙0.6mm",
        "Surface_Hydrophobicity": "氧電漿鍵合後靜置回復疏水性",
        "Sterilization_Method": "UV 照射 15-30 min",
        "Channel_1_Content": "Huh7-GFP + 2.0 mg/mL PureCol (1% FBS)",
        "Channel_2_Content": "無細胞純膠屏障 2.0 mg/mL PureCol (1% FBS)",
        "Channel_3_Content": "HAAF (NF/CAF) + 2.0 mg/mL PureCol (10% FBS) 或 10% FBS 培養基",
        "Diffusion_Gap_mm": 2.2,
        "Injection_Order": "依序連續灌注 Ch1 -> Mid -> Ch3 (流道間未先預固化)",
        "Injection_Volume_Method": "約 10-15 uL/道 / P20 微量移液器冰上操作",
        "Cancer_Cell_Info": "Huh7-GFP / 1x10^6 cells/mL",
        "Stromal_Cell_Info": "HAAF (NF / TGF-beta 10 ng/mL 72hr 誘導 CAF) / 1x10^6 cells/mL",
        "Fluorescence_Labeling": "單色標記 (僅 Huh7-GFP)",
        "Serum_Maintenance": "Ch1: 1% FBS, Ch3: 10% FBS / 每24hr換液 / 培養皿周圍加 3 mL PBS 保濕",
        "Imaging_Setup": "Leica 倒立螢光顯微鏡 / 500 um 比例尺 / 每24hr拍攝 (Day 0 - Day 5)",
        "Observation_Result": "CAF2-2 有效但無遷移；C2 有氣泡至 D4-5 消去、NF2 癌細胞溢流、CAF2-1 注入量過少。",
    },
    {
        "Week": "Week 3",
        "Experiment_Date": "2026-10-15",
        "Condition_Tag": "PureCol_2.0_Adjacent_0.6mm",
        "Collagen_Type": "PureCol EZ Gel (Cat.5074, Lot A323, Exp.2026/08 已過期)",
        "Stock_Conc": "~5.0 mg/mL (預中和 DMEM/F-12)",
        "Final_Conc_mg_mL": 2.0,
        "Neutralization_Recipe": "原液以培養基直接稀釋至 2.0 mg/mL (無 Control 組)",
        "Target_pH": "7.2 - 7.4 (預中和)",
        "Polymerization_Cond": "37C 培養箱 30-45 min (全流道注完統一固化)",
        "Chip_Geometry": "3平行流道 / 中道寬1.4mm / 高0.4mm / 矩形微柱0.6mm間隙0.6mm",
        "Surface_Hydrophobicity": "氧電漿鍵合後靜置回復疏水性",
        "Sterilization_Method": "UV 照射 15-30 min",
        "Channel_1_Content": "Huh7-GFP + 2.0 mg/mL PureCol (1% FBS)",
        "Channel_2_Content": "HAAF (NF/CAF) + 2.0 mg/mL PureCol (10% FBS)",
        "Channel_3_Content": "純膠 2.0 mg/mL PureCol (10% FBS)",
        "Diffusion_Gap_mm": 0.6,
        "Injection_Order": "依序連續灌注 Ch1 -> Mid -> Ch3 (流道間未先預固化)",
        "Injection_Volume_Method": "約 10-15 uL/道 / P20 微量移液器冰上操作",
        "Cancer_Cell_Info": "Huh7-GFP / 1x10^6 cells/mL",
        "Stromal_Cell_Info": "HAAF (NF / CAF) / 1x10^6 cells/mL",
        "Fluorescence_Labeling": "單色標記 (僅 Huh7-GFP)",
        "Serum_Maintenance": "Ch1: 1% FBS, Mid/Ch3: 10% FBS / 每24hr換液",
        "Imaging_Setup": "Leica 倒立螢光顯微鏡 / 500 um 比例尺 / 每24hr拍攝",
        "Observation_Result": "誘導源移至相鄰道縮短擴散距至 0.6 mm，但過期膠材良率極低(NF3空隙氣泡、CAF3-1空道、CAF3-2未混膠)，皆無遷移。",
    },
    {
        "Week": "Week 4",
        "Experiment_Date": "2026-10-22",
        "Condition_Tag": "SigmaBovine_1.5_NoPreCure",
        "Collagen_Type": "Sigma Bovine Skin Type I (Cat.C4243, Lot 0000446698, Exp.2027/01)",
        "Stock_Conc": "2.9-3.2 mg/mL (0.01M HCl 酸性原液)",
        "Final_Conc_mg_mL": 1.5,
        "Neutralization_Recipe": "50% Collagen + 10% 10X PBS + 1% NaOH + 39% 細胞懸液 (冰上中和)",
        "Target_pH": "7.2 - 7.4 (酚紅呈淺粉紅色)",
        "Polymerization_Cond": "37C 培養箱 45-60 min (未分階段預固化)",
        "Chip_Geometry": "3平行流道 / 中道寬1.4mm / 高0.4mm / 矩形微柱0.6mm間隙0.6mm",
        "Surface_Hydrophobicity": "氧電漿鍵合後靜置回復疏水性",
        "Sterilization_Method": "UV 照射 15-30 min",
        "Channel_1_Content": "Huh7-GFP + 1.5 mg/mL Bovine Collagen (1% FBS)",
        "Channel_2_Content": "HAAF (NF/CAF) 或純膠 + 1.5 mg/mL Bovine Collagen (10% FBS)",
        "Channel_3_Content": "純膠 1.5 mg/mL Bovine Collagen (10% FBS)",
        "Diffusion_Gap_mm": 0.6,
        "Injection_Order": "Mid -> Ch1 -> Ch3 (流道間未先預固化即連續灌注)",
        "Injection_Volume_Method": "約 10-15 uL/道 / P20 微量移液器冰上操作",
        "Cancer_Cell_Info": "Huh7-GFP / 1x10^6 cells/mL",
        "Stromal_Cell_Info": "HAAF (NF / CAF) / 1x10^6 cells/mL",
        "Fluorescence_Labeling": "單色標記 (僅 Huh7-GFP)",
        "Serum_Maintenance": "Ch1: 1% FBS, Mid/Ch3: 10% FBS / 每24hr換液 / 皿周 3 mL PBS",
        "Imaging_Setup": "Leica 倒立螢光顯微鏡 / 500 um 比例尺 / 每24hr拍攝",
        "Observation_Result": "更換新鮮牛膠原蛋白後首度觀察到 Huh7 主動移動與彼此聚集(NF4朝溢流NF集中)；C4小氣泡於D2-3消去、NF4溢流、CAF4結塊。",
    },
    {
        "Week": "Week 5",
        "Experiment_Date": "2026-10-29",
        "Condition_Tag": "SigmaBovine_1.5_MidCure60m",
        "Collagen_Type": "Sigma Bovine Skin Type I (Cat.C4243, Lot 0000446698, Exp.2027/01)",
        "Stock_Conc": "2.9-3.2 mg/mL (0.01M HCl 酸性原液)",
        "Final_Conc_mg_mL": 1.5,
        "Neutralization_Recipe": "50% Collagen + 10% 10X PBS + 1% NaOH + 39% 細胞懸液 (冰上中和)",
        "Target_pH": "7.2 - 7.4 (酚紅呈淺粉紅色)",
        "Polymerization_Cond": "Ch3+Mid 37C 預固化 60 min -> 注 Ch1 後再固化 45-60 min",
        "Chip_Geometry": "3平行流道 / 中道寬1.4mm / 高0.4mm / 矩形微柱0.6mm間隙0.6mm",
        "Surface_Hydrophobicity": "氧電漿鍵合後靜置回復疏水性",
        "Sterilization_Method": "UV 照射 15-30 min",
        "Channel_1_Content": "Huh7-GFP + 1.5 mg/mL Bovine Collagen (1% FBS)",
        "Channel_2_Content": "HAAF (NF/CAF) 或純膠 + 1.5 mg/mL Bovine Collagen (10% FBS)",
        "Channel_3_Content": "純膠 1.5 mg/mL Bovine Collagen (10% FBS)",
        "Diffusion_Gap_mm": 0.6,
        "Injection_Order": "Ch3 -> Mid -> 37C 固化 60 min -> Ch1",
        "Injection_Volume_Method": "約 10-15 uL/道 / P20 微量移液器冰上操作",
        "Cancer_Cell_Info": "Huh7-GFP / 1x10^6 cells/mL",
        "Stromal_Cell_Info": "HAAF (NF / CAF) / 1x10^6 cells/mL",
        "Fluorescence_Labeling": "單色標記 (僅 Huh7-GFP)",
        "Serum_Maintenance": "Ch1: 1% FBS, Mid/Ch3: 10% FBS / 每24hr換液 / 皿周 3 mL PBS",
        "Imaging_Setup": "Leica 倒立螢光顯微鏡 / 500 um 比例尺 / 每24hr拍攝",
        "Observation_Result": "無細胞對照組(C5)完全無溢流；含纖維母細胞組(NF5/CAF5)在 1.5 mg/mL 軟膠固化期間因細胞收縮產生微縫，注入 Ch1 癌細胞時發生溢流。",
    },
    {
        "Week": "Week 6",
        "Experiment_Date": "2026-11-05",
        "Condition_Tag": "SigmaBovine_2.0_Ch1First_SOP",
        "Collagen_Type": "Sigma Bovine Skin Type I (Cat.C4243, Lot 0000446698, Exp.2027/01)",
        "Stock_Conc": "2.9-3.2 mg/mL (0.01M HCl 酸性原液)",
        "Final_Conc_mg_mL": 2.0,
        "Neutralization_Recipe": "高比例 Collagen + 10% 10X PBS + NaOH + 細胞懸液 -> 最終 2.0 mg/mL (冰上中和)",
        "Target_pH": "7.2 - 7.4 (酚紅呈淺粉紅色)",
        "Polymerization_Cond": "先注 Ch1 37C 固化 45-60 min -> 再注 Mid 37C 固化 45-60 min",
        "Chip_Geometry": "3平行流道 / 中道寬1.4mm / 高0.4mm / 矩形微柱0.6mm間隙0.6mm",
        "Surface_Hydrophobicity": "氧電漿鍵合後 80-100C 烘箱疏水回復 1-2 hr",
        "Sterilization_Method": "UV 照射 15-30 min",
        "Channel_1_Content": "Huh7-GFP + 2.0 mg/mL Bovine Collagen (1% FBS)",
        "Channel_2_Content": "HAAF (NF/CAF) 或純膠 + 2.0 mg/mL Bovine Collagen (1% FBS)",
        "Channel_3_Content": "純液態 1% FBS 營養補給培養基 (不加膠體)",
        "Diffusion_Gap_mm": 0.6,
        "Injection_Order": "Ch1 (固化 45-60m) -> Mid (固化 45-60m) -> Ch3 液態補液",
        "Injection_Volume_Method": "約 10-15 uL/道 / P20 微量移液器冰上緩慢推注",
        "Cancer_Cell_Info": "Huh7-GFP / 1x10^6 cells/mL",
        "Stromal_Cell_Info": "HAAF (NF / TGF-beta 10 ng/mL 72hr 誘導 CAF) / 1x10^6 cells/mL",
        "Fluorescence_Labeling": "雙色或單色 (Huh7-GFP / 選配 HAAF CellTracker Red)",
        "Serum_Maintenance": "全系統統一 1% FBS 低血清基底 / 每24hr更換 Ch3 培養基 / 皿周 3 mL PBS",
        "Imaging_Setup": "Leica 倒立螢光顯微鏡 / 鎖定相同曝光與增益 / 500 um 比例尺 / 每24hr拍攝",
        "Observation_Result": "最終優化 SOP：2.0 mg/mL 提升抗收縮模數，先固化 Ch1 癌細胞防止微縫溢流，全系統統一 1% FBS 消除血清趨化競爭。",
    },
]

DEFAULT_CHIP_QC = {
    "C1-1": ["Excluded", "氣泡與細胞結塊 (Bubbles & Clumping)", "Week 1 對照組：有氣泡且癌細胞混合不均結塊。"],
    "C1-2": ["Valid", "無瑕疵 (Clean)", "Week 1 有效對照組：微柱介面清晰，無跨介面遷移。"],
    "NF1-1": ["Excluded", "灌注溢流 (Channel Overflow)", "Week 1 NF 組：纖維母細胞溢流至中間純膠道。"],
    "NF1-2": ["Excluded", "細胞結塊 (Cell Clumping)", "Week 1 NF 組：第一道癌細胞注入時結塊。"],
    "CAF1": ["Valid", "無瑕疵 (Clean)", "Week 1 有效 CAF 組：製程正常，無跨介面遷移。"],
    "C2": ["Caution", "氣泡干擾 (Transient Bubbles)", "Week 2 對照組：氣泡於 Day 4-5 消去，僅取遠離氣泡視野。"],
    "NF2": ["Excluded", "灌注溢流 (Channel Overflow)", "Week 2 NF 組：癌細胞跨微柱溢流至中間道。"],
    "CAF2-1": ["Excluded", "漏注/細胞量不足 (Under-loading)", "Week 2 CAF 組：纖維母細胞注入量過少。"],
    "CAF2-2": ["Valid", "無瑕疵 (Clean)", "Week 2 有效 CAF 組：製程正常，無跨介面遷移。"],
    "NF3": ["Excluded", "注膠空隙與氣泡 (Voids & Bubbles)", "Week 3 NF 組：注膠不良，多空隙與氣泡。"],
    "CAF3-1": ["Excluded", "空道漏注 (Empty Channel)", "Week 3 CAF 組：中間道幾乎未注入（空道）。"],
    "CAF3-2": ["Excluded", "未混膠直接注入 (Unmixed Gel)", "Week 3 CAF 組：纖維母細胞未混膠直接注入。"],
    "C4": ["Caution", "氣泡干擾 (Transient Bubbles)", "Week 4 對照組：小氣泡於 Day 2-3 消去，取乾淨視野分析。"],
    "NF4": ["Excluded", "灌注溢流 (Qualitative Motility Evidence)", "Week 4 NF 組：NF 溢流至第一道，觀察到 Huh7 朝溢流 NF 移動聚集（質性佐證）。"],
    "CAF4": ["Excluded", "細胞結塊 (Cell Clumping)", "Week 4 CAF 組：癌細胞混勻不佳聚集結塊。"],
    "C5": ["Valid", "無瑕疵 (Clean Acellular Control)", "Week 5 對照組：中間道純膠固化 60 分鐘後注 Ch1 完全無溢流。"],
    "NF5": ["Excluded", "基質收縮微縫溢流 (Contraction Overflow)", "Week 5 NF 組：1.5 mg/mL 軟膠固化期間因細胞收縮微縫導致 Ch1 溢流。"],
    "CAF5": ["Excluded", "基質收縮微縫溢流 (Contraction Overflow)", "Week 5 CAF 組：1.5 mg/mL 軟膠固化期間因 CAF 牽引收縮微縫導致 Ch1 溢流。"],
}

DEFECT_OPTIONS = [
    "無瑕疵 (Clean)",
    "無瑕疵 (Clean Acellular Control)",
    "氣泡干擾 (Transient Bubbles)",
    "氣泡與細胞結塊 (Bubbles & Clumping)",
    "細胞結塊 (Cell Clumping)",
    "灌注溢流 (Channel Overflow)",
    "灌注溢流 (Qualitative Motility Evidence)",
    "基質收縮微縫溢流 (Contraction Overflow)",
    "注膠空隙與氣泡 (Voids & Bubbles)",
    "空道漏注 (Empty Channel)",
    "未混膠直接注入 (Unmixed Gel)",
    "漏注/細胞量不足 (Under-loading)",
]


def load_database() -> tuple:
    """從本機 JSON 載入歷史實驗參數與晶片品管紀錄，若不存在則建立預設資料庫"""
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            protos = data.get("protocols", DEFAULT_WEEK_PROTOCOLS)
            chip_qc = data.get("chip_qc", DEFAULT_CHIP_QC)
            return pd.DataFrame(protos), chip_qc
        except Exception:
            pass
    return pd.DataFrame(DEFAULT_WEEK_PROTOCOLS), dict(DEFAULT_CHIP_QC)


def save_database(df_protocols: pd.DataFrame, chip_qc: dict) -> bool:
    """將實驗參數與晶片品管紀錄永久存檔至 experiment_records.json"""
    payload = {
        "protocols": df_protocols.to_dict(orient="records"),
        "chip_qc": chip_qc,
    }
    try:
        with open(DB_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def combo_select(label: str, history_values: list, default_val: str, key: str) -> str:
    """可選擇所有歷史紀錄、亦可即時輸入自訂新值的組合式下拉選單"""
    options = []
    for v in history_values:
        s = str(v).strip()
        if s and s.lower() != "nan" and s not in options:
            options.append(s)

    def_s = str(default_val).strip() if pd.notna(default_val) else ""
    if def_s and def_s not in options:
        options.insert(0, def_s)

    custom_tag = "[新增自訂內容...]"
    full_opts = options + [custom_tag]
    idx = full_opts.index(def_s) if def_s in full_opts else 0

    chosen = st.selectbox(label, options=full_opts, index=idx, key=f"{key}_sel")
    if chosen == custom_tag:
        typed = st.text_input(f"輸入新的「{label}」", value="", key=f"{key}_custom")
        return typed.strip() if typed.strip() else def_s
    return chosen


def safe_float(val, default=0.0) -> float:
    try:
        f = float(val)
        return default if np.isnan(f) else f
    except Exception:
        return default


# ==========================================
# 1. 檔名解析與多來源影像讀取 (支援中文路徑與網頁上傳)
# ==========================================

def lookup_chip_qc(chip_id: str, chip_qc_db: dict) -> tuple:
    key = chip_id.upper().strip()
    if key in chip_qc_db:
        rec = chip_qc_db[key]
        return rec[0], rec[1], rec[2]
    base_key = key.split("-")[0]
    if base_key in chip_qc_db:
        rec = chip_qc_db[base_key]
        return rec[0], rec[1], rec[2]
    return ("Valid", "無瑕疵 (Clean)", "預設正常（請依實際 Day 0 觀測確認）")


def parse_filename_metadata(filename: str, fallback_idx: int, chip_qc_db: dict, force_week: str = "") -> dict:
    """自動解析檔名中的週次、組別 (C/NF/CAF)、晶片編號、左/中/右視野與天數"""
    stem = os.path.splitext(filename)[0]
    work = stem

    day_num = float(fallback_idx)
    time_label = f"T{fallback_idx}"

    m_day_hr = re.search(
        r"(?:day|d)[\s_-]*(\d+)\s*[\(\[\{]?\s*(\d+\s*(?:hr|h))\s*[\)\]\}]?",
        work,
        flags=re.IGNORECASE,
    )
    if m_day_hr:
        d_val = int(m_day_hr.group(1))
        hr_str = m_day_hr.group(2).replace(" ", "")
        day_num = float(d_val)
        time_label = f"D{d_val} ({hr_str})"
        work = work[: m_day_hr.start()] + " " + work[m_day_hr.end() :]
    else:
        m_day = re.search(
            r"(?:^|[\s_\-\(\[])(?:day|d)[\s_-]*(\d+)(?:$|[\s_\-\)\]])",
            work,
            flags=re.IGNORECASE,
        )
        if m_day:
            d_val = int(m_day.group(1))
            day_num = float(d_val)
            time_label = f"D{d_val}"
            work = work[: m_day.start()] + " " + work[m_day.end() :]
        else:
            m_hr = re.search(r"(\d+)\s*(?:hr|h)\b", work, flags=re.IGNORECASE)
            if m_hr:
                hr_val = int(m_hr.group(1))
                day_num = round(hr_val / 24.0, 2)
                time_label = f"{hr_val}hr"
                work = work[: m_hr.start()] + " " + work[m_hr.end() :]

    group = "Unknown"
    week_num = 0
    chip_id = "Unknown"

    m_chip = re.search(
        r"(?:^|[\s_\-\(\[])(CAF|NF|Control|C)\s*(\d+)(?:\s*[-_]\s*(\d+))?(?:$|[\s_\-\)\]])",
        work,
        flags=re.IGNORECASE,
    )
    if m_chip:
        raw_grp = m_chip.group(1).upper()
        if raw_grp in ["C", "CONTROL"]:
            group = "Control"
            short_grp = "C"
        elif raw_grp == "NF":
            group = "NF"
            short_grp = "NF"
        else:
            group = "CAF"
            short_grp = "CAF"

        week_num = int(m_chip.group(2))
        rep_part = m_chip.group(3)
        chip_id = f"{short_grp}{week_num}-{rep_part}" if rep_part else f"{short_grp}{week_num}"
        work = work[: m_chip.start()] + " " + work[m_chip.end() :]
    else:
        if re.search(r"\bCAF\b", work, flags=re.IGNORECASE):
            group = "CAF"
            chip_id = "CAF"
        elif re.search(r"\bNF\b", work, flags=re.IGNORECASE):
            group = "NF"
            chip_id = "NF"
        elif re.search(r"\b(?:Control|C)\b", work, flags=re.IGNORECASE):
            group = "Control"
            chip_id = "C"

    position = "Single"
    tokens = [t.lower() for t in re.split(r"[\s_\-\(\)\[\]\.]+", work) if t]
    for tok in tokens:
        if tok in ["left", "l"]:
            position = "Left"
            break
        elif tok in ["middle", "mid", "m"]:
            position = "Middle"
            break
        elif tok in ["right", "r"]:
            position = "Right"
            break

    if force_week:
        week_label = force_week
    else:
        week_label = f"Week {week_num}" if week_num > 0 else "Unassigned"

    qc_status, defect_cat, qc_note = lookup_chip_qc(chip_id, chip_qc_db)

    return {
        "Filename": filename,
        "Week": week_label,
        "Group": group,
        "Chip_ID": chip_id,
        "Position": position,
        "Day": day_num,
        "Time_Label": time_label,
        "QC_Status": qc_status,
        "Defect_Category": defect_cat,
        "QC_Note": qc_note,
    }


def load_image_rgb(source_entry: dict) -> np.ndarray:
    """統一讀取「網頁上傳物件」或「電腦硬碟路徑 (完整支援中文資料夾路徑)」並轉為 8-bit RGB"""
    if source_entry["type"] == "path":
        raw_bytes = np.fromfile(source_entry["data"], dtype=np.uint8)
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        if img is None:
            img = np.array(Image.open(source_entry["data"]).convert("RGB"))
            return img
    else:
        raw_bytes = np.frombuffer(source_entry["data"], dtype=np.uint8)
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        if img is None:
            img = np.array(Image.open(io.BytesIO(source_entry["data"])).convert("RGB"))
            return img

    if img.dtype == np.uint16:
        max_val = np.max(img)
        if max_val > 0:
            img = (img.astype(np.float32) / max_val * 255.0).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def scan_folder_images(folder_path: str, include_subfolders: bool = True) -> dict:
    """直接掃描本機資料夾中的所有顯微圖檔，不需透過瀏覽器上傳"""
    found = {}
    if not folder_path or not os.path.isdir(folder_path):
        return found

    if include_subfolders:
        for root, _, files in os.walk(folder_path):
            for f in sorted(files):
                if f.lower().endswith(VALID_EXTS):
                    full_p = os.path.join(root, f)
                    key = f if f not in found else os.path.relpath(full_p, folder_path)
                    found[key] = {"type": "path", "data": full_p}
    else:
        for f in sorted(os.listdir(folder_path)):
            full_p = os.path.join(folder_path, f)
            if os.path.isfile(full_p) and f.lower().endswith(VALID_EXTS):
                found[f] = {"type": "path", "data": full_p}
    return found


def list_saved_projects() -> list:
    """列出已歸檔於 saved_experiments/ 內的實驗週次資料夾"""
    if not os.path.isdir(IMAGE_STORE_DIR):
        return []
    return sorted(
        [d for d in os.listdir(IMAGE_STORE_DIR) if os.path.isdir(os.path.join(IMAGE_STORE_DIR, d))]
    )


def save_uploaded_to_project(uploaded_files: list, project_name: str) -> int:
    """將網頁上傳的圖片歸檔至本機 saved_experiments/<project_name>/，下次開啟直接載入免重傳"""
    safe_name = re.sub(r'[\\/:*?"<>|]+', "_", project_name.strip()) or "Default_Project"
    target_dir = os.path.join(IMAGE_STORE_DIR, safe_name)
    os.makedirs(target_dir, exist_ok=True)
    count = 0
    for uf in uploaded_files:
        out_path = os.path.join(target_dir, uf.name)
        with open(out_path, "wb") as f:
            f.write(uf.getvalue())
        count += 1
    return count


# ==========================================
# 2. 核心影像校正、微柱對齊與定量分析函式
# ==========================================

def detect_scale_bar(img_rgb: np.ndarray, region: str = "右下角", expected_um: float = 500.0):
    h, w = img_rgb.shape[:2]
    y_start = int(h * 0.80)
    if region == "右下角":
        x_start, x_end = int(w * 0.50), w
    elif region == "左下角":
        x_start, x_end = 0, int(w * 0.50)
    else:
        x_start, x_end = 0, w

    roi = img_rgb[y_start:h, x_start:x_end]
    white_mask = (
        (roi[:, :, 0] > 230) & (roi[:, :, 1] > 230) & (roi[:, :, 2] > 230)
    ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_bar = None
    best_width = 0

    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect_ratio = bw / max(bh, 1)
        if bw >= 25 and bh <= 30 and aspect_ratio >= 4.0:
            if bw > best_width:
                best_width = bw
                best_bar = (x_start + bx, y_start + by, bw, bh)

    if best_bar is not None:
        return best_width, expected_um / float(best_width), best_bar
    return None, None, None


def get_structure_channel(img_rgb: np.ndarray, img_mode: str) -> np.ndarray:
    if img_mode == "明視野 + 綠色螢光疊圖 (Merged)":
        return np.minimum(img_rgb[:, :, 0], img_rgb[:, :, 2])
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    return clahe.apply(gray)


def align_image_to_reference(
    ref_rgb: np.ndarray,
    mov_rgb: np.ndarray,
    img_mode: str,
    align_mode: str = "平移 + 微幅旋轉 (Euclidean)",
):
    h, w = ref_rgb.shape[:2]
    if mov_rgb.shape[:2] != (h, w):
        mov_rgb = cv2.resize(mov_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    ref_s = get_structure_channel(ref_rgb, img_mode).astype(np.float32)
    mov_s = get_structure_channel(mov_rgb, img_mode).astype(np.float32)

    mask_h = int(h * 0.85)
    ds = 2 if max(h, w) > 800 else 1
    ref_small = cv2.resize(ref_s[:mask_h, :], (w // ds, mask_h // ds))
    mov_small = cv2.resize(mov_s[:mask_h, :], (w // ds, mask_h // ds))

    win = cv2.createHanningWindow((ref_small.shape[1], ref_small.shape[0]), cv2.CV_32F)
    (shift_x, shift_y), _ = cv2.phaseCorrelate(mov_small * win, ref_small * win)

    warp_matrix = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
    method_used = "PhaseCorrelate"

    if align_mode == "平移 + 微幅旋轉 (Euclidean)":
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
            _, warp_matrix = cv2.findTransformECC(
                ref_small, mov_small, warp_matrix, cv2.MOTION_EUCLIDEAN, criteria, None, 5
            )
            method_used = "ECC (Euclidean)"
        except cv2.error:
            method_used = "PhaseCorrelate (Fallback)"

    warp_full = warp_matrix.copy()
    warp_full[0, 2] *= ds
    warp_full[1, 2] *= ds

    aligned_rgb = cv2.warpAffine(
        mov_rgb,
        warp_full,
        (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    dx = float(warp_full[0, 2])
    dy = float(warp_full[1, 2])
    angle_deg = float(np.degrees(np.arctan2(warp_full[1, 0], warp_full[0, 0])))
    return aligned_rgb, dx, dy, angle_deg, method_used


def extract_calibrated_gfp(
    img_rgb: np.ndarray,
    img_mode: str,
    flat_field_correction: bool = True,
    bg_radius_px: int = 80,
) -> np.ndarray:
    r = img_rgb[:, :, 0].astype(np.float32)
    g = img_rgb[:, :, 1].astype(np.float32)
    b = img_rgb[:, :, 2].astype(np.float32)

    if img_mode == "明視野 + 綠色螢光疊圖 (Merged)":
        gfp = np.clip(g - 0.5 * (r + b), 0, 255)
    else:
        gfp = g

    if flat_field_correction:
        h, w = gfp.shape
        ds = 4 if min(h, w) >= 400 else 2
        small = cv2.resize(gfp, (max(w // ds, 16), max(h // ds, 16)), interpolation=cv2.INTER_AREA)
        k_small = max(5, (int(bg_radius_px / ds) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
        bg_small = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel)
        bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=k_small / 2.0)
        bg_surface = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        gfp = np.clip(gfp - bg_surface, 0, 255)

    return gfp


def analyze_single_image(
    img_rgb: np.ndarray,
    img_mode: str,
    um_per_px: float,
    baseline_pos: int,
    direction: str,
    thresh_mode: str,
    manual_thresh: int,
    min_area_um2: float,
    max_area_um2: float,
    cluster_thresh_um2: float,
    flat_field_correction: bool,
    bg_radius_px: int,
    exclude_bottom_pct: float = 0.12,
):
    h, w = img_rgb.shape[:2]
    gfp = extract_calibrated_gfp(img_rgb, img_mode, flat_field_correction, bg_radius_px)
    gfp_u8 = np.clip(gfp, 0, 255).astype(np.uint8)

    valid_roi = np.ones((h, w), dtype=np.uint8)
    if exclude_bottom_pct > 0:
        valid_roi[int(h * (1.0 - exclude_bottom_pct)) :, :] = 0

    valid_pixels = gfp[valid_roi > 0]
    bg_intensity = float(np.percentile(valid_pixels, 20)) if valid_pixels.size > 0 else 0.0

    masked_u8 = gfp_u8 * valid_roi
    if thresh_mode == "自動 Otsu 閾值":
        nonzero = masked_u8[valid_roi > 0]
        otsu_val, _ = cv2.threshold(nonzero, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        used_thresh = max(float(otsu_val), 10.0)
        binary = (masked_u8 >= used_thresh).astype(np.uint8) * 255
    else:
        used_thresh = float(manual_thresh)
        binary = (masked_u8 >= used_thresh).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    yy, xx = np.mgrid[0:h, 0:w]
    is_vertical_mig = direction in ["向下遷移 (上 -> 下)", "向上遷移 (下 -> 上)"]
    if direction == "向下遷移 (上 -> 下)":
        signed_dist_px = yy - baseline_pos
    elif direction == "向上遷移 (下 -> 上)":
        signed_dist_px = baseline_pos - yy
    elif direction == "向右遷移 (左 -> 右)":
        signed_dist_px = xx - baseline_pos
    else:
        signed_dist_px = baseline_pos - xx

    signed_dist_um = signed_dist_px * um_per_px
    migration_zone_mask = (signed_dist_px > 0) & (valid_roi > 0)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    px_area_um2 = um_per_px ** 2
    min_px = min_area_um2 / px_area_um2
    max_px = max_area_um2 / px_area_um2

    clean_cell_mask = np.zeros((h, w), dtype=np.uint8)
    vis_img = img_rgb.copy()

    single_cells = []
    invading_cell_count = 0
    invading_centroid_dists = []

    for idx, cnt in enumerate(contours):
        area_px = cv2.contourArea(cnt)
        if area_px < min_px or area_px > max_px:
            continue

        cell_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cell_mask, [cnt], -1, 255, -1)
        clean_cell_mask = cv2.bitwise_or(clean_cell_mask, cell_mask)

        cell_vals = gfp[cell_mask > 0]
        corr_vals = np.maximum(cell_vals - bg_intensity, 0.0)
        mean_int_corr = float(np.mean(corr_vals))
        ctcf = float(np.sum(corr_vals))

        area_um2 = area_px * px_area_um2
        perimeter_px = max(cv2.arcLength(cnt, True), 1e-5)
        circularity = float(np.clip((4.0 * np.pi * area_px) / (perimeter_px ** 2), 0.0, 1.0))

        hull = cv2.convexHull(cnt)
        hull_area = max(cv2.contourArea(hull), 1e-5)
        solidity = float(np.clip(area_px / hull_area, 0.0, 1.0))

        if len(cnt) >= 5:
            _, (d1, d2), _ = cv2.fitEllipse(cnt)
            major_px = max(d1, d2)
            minor_px = max(min(d1, d2), 1e-5)
        else:
            _, _, bw, bh = cv2.boundingRect(cnt)
            major_px = float(max(bw, bh))
            minor_px = float(max(min(bw, bh), 1e-5))

        major_axis_um = float(major_px * um_per_px)
        aspect_ratio = float(major_px / minor_px)

        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            theta_rad = 0.5 * np.arctan2(2.0 * M["mu11"], M["mu20"] - M["mu02"])
            angle_x_deg = abs(float(np.degrees(theta_rad)))
            alignment_angle_deg = (90.0 - angle_x_deg) if is_vertical_mig else angle_x_deg
        else:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx, cy = bx + bw / 2.0, by + bh / 2.0
            alignment_angle_deg = 45.0

        c_dist_um = float(signed_dist_um[int(np.clip(cy, 0, h - 1)), int(np.clip(cx, 0, w - 1))])
        is_invading = c_dist_um > 0.0
        leading_edge_um = float(np.max(signed_dist_um[cell_mask > 0]))
        is_cluster = area_um2 >= cluster_thresh_um2

        if is_invading:
            invading_cell_count += 1
            invading_centroid_dists.append(c_dist_um)
            color_draw = (255, 140, 0) if is_cluster else (255, 50, 50)
            cv2.drawContours(vis_img, [cnt], -1, color_draw, 2)
        else:
            cv2.drawContours(vis_img, [cnt], -1, (0, 210, 255), 1)

        single_cells.append(
            {
                "Cell_ID": idx + 1,
                "Area_um2": round(area_um2, 2),
                "Major_Axis_um": round(major_axis_um, 2),
                "Aspect_Ratio": round(aspect_ratio, 3),
                "Circularity": round(circularity, 3),
                "Solidity": round(solidity, 3),
                "Alignment_Angle_deg": round(alignment_angle_deg, 2),
                "Is_Cluster": is_cluster,
                "Mean_Intensity_Corr": round(mean_int_corr, 2),
                "CTCF": round(ctcf, 1),
                "Centroid_Dist_um": round(c_dist_um, 2),
                "Leading_Edge_um": round(leading_edge_um, 2),
                "Invaded": is_invading,
            }
        )

    offset_100 = int(round(100.0 / um_per_px))
    offset_200 = int(round(200.0 / um_per_px))
    sign = 1 if direction in ["向下遷移 (上 -> 下)", "向右遷移 (左 -> 右)"] else -1

    if is_vertical_mig:
        cv2.line(vis_img, (0, baseline_pos), (w - 1, baseline_pos), (255, 255, 0), 3)
        for off in [offset_100, offset_200]:
            pos_z = baseline_pos + sign * off
            if 0 <= pos_z < h:
                cv2.line(vis_img, (0, pos_z), (w - 1, pos_z), (120, 255, 120), 1)
    else:
        cv2.line(vis_img, (baseline_pos, 0), (baseline_pos, h - 1), (255, 255, 0), 3)
        for off in [offset_100, offset_200]:
            pos_z = baseline_pos + sign * off
            if 0 <= pos_z < w:
                cv2.line(vis_img, (pos_z, 0), (pos_z, h - 1), (120, 255, 120), 1)

    migrated_mask = (clean_cell_mask > 0) & migration_zone_mask
    migrated_px_count = int(np.sum(migrated_mask))
    total_mig_zone_px = int(np.sum(migration_zone_mask))

    total_migration_area_um2 = migrated_px_count * px_area_um2
    migration_area_fraction_pct = (
        (migrated_px_count / total_mig_zone_px * 100.0) if total_mig_zone_px > 0 else 0.0
    )

    zone_0_100_um2 = float(np.sum(migrated_mask & (signed_dist_um > 0) & (signed_dist_um <= 100.0)) * px_area_um2)
    zone_100_200_um2 = float(np.sum(migrated_mask & (signed_dist_um > 100.0) & (signed_dist_um <= 200.0)) * px_area_um2)
    zone_over_200_um2 = float(np.sum(migrated_mask & (signed_dist_um > 200.0)) * px_area_um2)

    if migrated_px_count > 0:
        mig_dists = signed_dist_um[migrated_mask]
        max_migration_dist_um = float(np.max(mig_dists))
        leading_edge_95_um = float(np.percentile(mig_dists, 95))
    else:
        max_migration_dist_um = 0.0
        leading_edge_95_um = 0.0

    mean_cell_mig_dist_um = float(np.mean(invading_centroid_dists)) if invading_centroid_dists else 0.0

    cell_weights = np.maximum(gfp - bg_intensity, 0.0) * (clean_cell_mask > 0)
    weight_sum = float(np.sum(cell_weights))
    intensity_com_um = float(np.sum(cell_weights * signed_dist_um) / weight_sum) if weight_sum > 0 else 0.0

    if single_cells:
        df_c = pd.DataFrame(single_cells)
        total_cell_count = len(df_c)
        mean_cell_area = float(df_c["Area_um2"].mean())
        mean_major_axis = float(df_c["Major_Axis_um"].mean())
        mean_aspect_ratio = float(df_c["Aspect_Ratio"].mean())
        mean_circularity = float(df_c["Circularity"].mean())
        mean_solidity = float(df_c["Solidity"].mean())
        mean_align_angle = float(df_c["Alignment_Angle_deg"].mean())
        cluster_ratio_pct = float(df_c["Is_Cluster"].mean() * 100.0)
        mean_fluo_int = float(df_c["Mean_Intensity_Corr"].mean())
        total_ctcf = float(df_c["CTCF"].sum())
    else:
        total_cell_count = 0
        mean_cell_area = mean_major_axis = mean_aspect_ratio = 0.0
        mean_circularity = mean_solidity = mean_align_angle = 0.0
        cluster_ratio_pct = mean_fluo_int = total_ctcf = 0.0

    summary = {
        "Used_Threshold": round(used_thresh, 1),
        "Background_Intensity": round(bg_intensity, 2),
        "Total_Object_Count": total_cell_count,
        "Mean_Fluorescence_Intensity": round(mean_fluo_int, 2),
        "Total_Fluorescence_CTCF": round(total_ctcf, 1),
        "Mean_Cell_Area_um2": round(mean_cell_area, 2),
        "Mean_Major_Axis_um": round(mean_major_axis, 2),
        "Mean_Aspect_Ratio": round(mean_aspect_ratio, 3),
        "Mean_Circularity": round(mean_circularity, 3),
        "Mean_Solidity": round(mean_solidity, 3),
        "Mean_Alignment_Angle_deg": round(mean_align_angle, 2),
        "Cluster_Ratio_pct": round(cluster_ratio_pct, 2),
        "Invading_Object_Count": invading_cell_count,
        "Total_Migration_Area_um2": round(total_migration_area_um2, 2),
        "Migration_Area_Fraction_pct": round(migration_area_fraction_pct, 3),
        "Zone_0_100um_Area_um2": round(zone_0_100_um2, 2),
        "Zone_100_200um_Area_um2": round(zone_100_200_um2, 2),
        "Zone_over_200um_Area_um2": round(zone_over_200_um2, 2),
        "Intensity_CoM_um": round(intensity_com_um, 2),
        "Mean_Migration_Distance_um": round(mean_cell_mig_dist_um, 2),
        "Leading_Edge_95pct_um": round(leading_edge_95_um, 2),
        "Max_Migration_Distance_um": round(max_migration_dist_um, 2),
    }
    return summary, single_cells, vis_img


def make_alignment_overlay(ref_rgb: np.ndarray, aligned_rgb: np.ndarray, img_mode: str) -> np.ndarray:
    s1 = get_structure_channel(ref_rgb, img_mode)
    s2 = get_structure_channel(aligned_rgb, img_mode)
    overlay = np.zeros_like(ref_rgb)
    overlay[:, :, 0] = s1
    overlay[:, :, 2] = s1
    overlay[:, :, 1] = s2
    overlay[:, :, 2] = np.maximum(overlay[:, :, 2], s2)
    return overlay


def evaluate_day0_image_qc(summary: dict) -> str:
    flags = []
    if summary["Invading_Object_Count"] >= 5 or summary["Migration_Area_Fraction_pct"] >= 5.0:
        flags.append("首日跨界訊號偏高(疑似溢流或基準線偏位)")
    if summary["Mean_Cell_Area_um2"] >= 2500.0 or summary["Cluster_Ratio_pct"] >= 50.0:
        flags.append("首日平均面積/團塊比例偏高(疑似細胞結塊)")
    return "；".join(flags) if flags else "首日影像檢核正常"


def generate_integrated_judgments(df_detail: pd.DataFrame, df_valid: pd.DataFrame, week_filter: str) -> list:
    notes = []
    sub_all = df_detail if week_filter == "全部納入週次 (跨條件總覽)" else df_detail[df_detail["Week"] == week_filter]
    sub_val = df_valid if week_filter == "全部納入週次 (跨條件總覽)" else df_valid[df_valid["Week"] == week_filter]

    conds = sub_all["Condition_Tag"].unique().tolist()
    n_total_chips = sub_all["Chip_ID"].nunique()
    n_excl_chips = sub_all[sub_all["QC_Status"] == "Excluded"]["Chip_ID"].nunique()
    defect_types = sorted(set(sub_all[sub_all["QC_Status"] == "Excluded"]["Defect_Category"].tolist()))
    defect_str = f"（主要瑕疵類型：{', '.join(defect_types)}）" if defect_types else ""

    notes.append(
        f"製程與品管統計：本視圖共分析 {len(sub_all)} 張影像（{n_total_chips} 片晶片），排除 {n_excl_chips} 片瑕疵晶片{defect_str}，納入統計條件：{', '.join(conds)}。"
    )

    suspect = sub_val[sub_val["Auto_D0_QC_Flag"] != "首日影像檢核正常"]
    if not suspect.empty:
        s_chips = sorted(suspect["Chip_ID"].unique().tolist())
        notes.append(
            f"影像反推警訊：晶片 {', '.join(s_chips)} 在品管表為納入狀態，但首日影像出現異常（{suspect.iloc[0]['Auto_D0_QC_Flag']}），建議至區塊 D 複查基準線或改標為 Excluded。"
        )

    if sub_val.empty:
        notes.append("統計判讀：目前檢視範圍無通過品管之晶片，僅保留完整明細與失敗模式分析，不進行組間定量推論。")
        return notes

    max_day = sub_val["Day"].max()
    end_rows = sub_val[sub_val["Day"] == max_day]
    max_dist_overall = float(end_rows["Max_Migration_Distance_um"].max())
    mean_exp_overall = float(end_rows["Area_Expansion_Rate_pct"].mean())
    mean_count_change = float(end_rows["Object_Count_Change_pct"].mean())

    if max_dist_overall >= 50.0:
        top_grp = end_rows.groupby("Group")["Max_Migration_Distance_um"].mean().idxmax()
        top_val = end_rows.groupby("Group")["Max_Migration_Distance_um"].mean().max()
        notes.append(
            f"跨介面遷移判讀：於終點 Day {max_day:g} 觀察到明確跨微柱侵襲（最高組別為 {top_grp}，平均最大遷移距離 {top_val:.1f} um）。"
        )
    elif mean_count_change <= -15.0 and mean_exp_overall >= 25.0:
        notes.append(
            f"流道內聚集判讀：終點最大跨界距離偏低（{max_dist_overall:.1f} um），但獨立物件數下降 {abs(mean_count_change):.1f}% 且單體面積擴張 {mean_exp_overall:.1f}%，符合流道內主動移動聚集特徵。"
        )
    else:
        notes.append(
            f"邊界侷限或對照基線判讀：於此條件下終點跨介面距離偏低（{max_dist_overall:.1f} um），可作為基質阻力受限或對照組無自發跨界之依據。"
        )

    if sub_val["Condition_Tag"].nunique() >= 2:
        cond_summary = sub_val.groupby("Condition_Tag")["Max_Migration_Distance_um"].mean().sort_values(ascending=False)
        notes.append(
            f"跨條件參數對比：在通過品管之晶片中，以 {cond_summary.index[0]} 平均最大遷移距離最高（{cond_summary.iloc[0]:.1f} um），優於 {cond_summary.index[-1]}（{cond_summary.iloc[-1]:.1f} um）。"
        )

    return notes


# ==========================================
# 3. 論文圖表繪製函式 (300 DPI)
# ==========================================

GROUP_COLORS = {"Control": "#4C72B0", "NF": "#DD8452", "CAF": "#C44E52", "Unknown": "#7F7F7F"}
GROUP_MARKERS = {"Control": "o", "NF": "s", "CAF": "^", "Unknown": "d"}


def plot_trend_grid(df_grouped: pd.DataFrame, df_valid: pd.DataFrame, week_name: str, metrics: list):
    wk_g = df_grouped[df_grouped["Week"] == week_name]
    wk_d = df_valid[df_valid["Week"] == week_name]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=300)
    axes = axes.flatten()
    rng = np.random.default_rng(42)

    for ax, (col_base, ylabel, title) in zip(axes, metrics):
        for g_name in ["Control", "NF", "CAF", "Unknown"]:
            g_df = wk_g[wk_g["Group"] == g_name].sort_values("Day")
            d_df = wk_d[wk_d["Group"] == g_name]
            if g_df.empty:
                continue
            color = GROUP_COLORS.get(g_name, "#333333")
            marker = GROUP_MARKERS.get(g_name, "o")

            jitter = rng.uniform(-0.08, 0.08, size=len(d_df))
            ax.scatter(d_df["Day"] + jitter, d_df[col_base], color=color, alpha=0.35, s=22, edgecolors="none")
            ax.errorbar(
                g_df["Day"],
                g_df[f"{col_base}_Mean"],
                yerr=g_df[f"{col_base}_SD"],
                label=g_name,
                color=color,
                marker=marker,
                linewidth=2.0,
                markersize=6.5,
                capsize=3.5,
            )

        ax.set_title(f"{title} ({week_name})", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Time (Day)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.22, linestyle="--")
        ax.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    return fig


def plot_spatial_zones(df_grouped: pd.DataFrame, week_name: str):
    wk_g = df_grouped[df_grouped["Week"] == week_name]
    max_day = wk_g["Day"].max()
    end_df = wk_g[wk_g["Day"] == max_day].copy()

    order = [g for g in ["Control", "NF", "CAF", "Unknown"] if g in end_df["Group"].values]
    end_df = end_df.set_index("Group").loc[order].reset_index()

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    x = np.arange(len(end_df))
    z1 = end_df["Zone_0_100um_Area_um2_Mean"].values
    z2 = end_df["Zone_100_200um_Area_um2_Mean"].values
    z3 = end_df["Zone_over_200um_Area_um2_Mean"].values

    ax.bar(x, z1, width=0.5, label="0 - 100 um (Front)", color="#8FAADC")
    ax.bar(x, z2, width=0.5, bottom=z1, label="100 - 200 um (Mid)", color="#F4B183")
    ax.bar(x, z3, width=0.5, bottom=z1 + z2, label="> 200 um (Deep)", color="#C55A11")

    ax.set_xticks(x)
    ax.set_xticklabels(end_df["Group"], fontsize=10.5)
    ax.set_ylabel("Migrated Area (um^2)", fontsize=10.5)
    ax.set_title(f"Spatial Invasion Depth at Day {max_day:g} ({week_name})", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=9.5)
    plt.tight_layout()
    return fig


def plot_endpoint_scatter(df_valid: pd.DataFrame, week_name: str, metric_col: str, ylabel: str):
    wk_d = df_valid[df_valid["Week"] == week_name]
    max_day = wk_d["Day"].max()
    end_d = wk_d[wk_d["Day"] == max_day]

    order = [g for g in ["Control", "NF", "CAF", "Unknown"] if g in end_d["Group"].values]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    rng = np.random.default_rng(7)

    for idx, g_name in enumerate(order):
        vals = end_d[end_d["Group"] == g_name][metric_col].values
        color = GROUP_COLORS.get(g_name, "#333333")
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full_like(vals, idx, dtype=float) + jitter, vals, color=color, s=48, alpha=0.85, zorder=3)
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ax.hlines(mean_v, idx - 0.22, idx + 0.22, color="#111111", linewidth=2.2, zorder=4)
        ax.errorbar(idx, mean_v, yerr=sd_v, color="#111111", capsize=5, linewidth=1.4, zorder=4)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(f"{ylabel} at Day {max_day:g} ({week_name})", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    plt.tight_layout()
    return fig


def plot_cross_condition_comparison(df_valid: pd.DataFrame, metric_col: str, ylabel: str):
    idx_end = df_valid.groupby(["Week", "Chip_ID", "Position"])["Day"].idxmax()
    end_all = df_valid.loc[idx_end].copy()

    conds = sorted(end_all["Condition_Tag"].unique().tolist())
    groups = [g for g in ["Control", "NF", "CAF", "Unknown"] if g in end_all["Group"].values]

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
    x = np.arange(len(conds))
    width = 0.72 / max(len(groups), 1)
    rng = np.random.default_rng(11)

    for g_idx, g_name in enumerate(groups):
        means = []
        sds = []
        pos_offsets = x + (g_idx - (len(groups) - 1) / 2.0) * width
        color = GROUP_COLORS.get(g_name, "#555555")

        for c_idx, c_tag in enumerate(conds):
            vals = end_all[(end_all["Condition_Tag"] == c_tag) & (end_all["Group"] == g_name)][metric_col].values
            if len(vals) > 0:
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                jitter = rng.uniform(-width * 0.2, width * 0.2, size=len(vals))
                ax.scatter(
                    np.full_like(vals, pos_offsets[c_idx], dtype=float) + jitter,
                    vals,
                    color="#222222",
                    s=24,
                    alpha=0.65,
                    zorder=4,
                )
            else:
                means.append(0.0)
                sds.append(0.0)

        ax.bar(pos_offsets, means, width=width * 0.9, yerr=sds, capsize=3.5, label=g_name, color=color, alpha=0.82, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=9.0, rotation=10)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title(f"Cross-Condition Endpoint Comparison: {ylabel} (QC Passed Only)", fontsize=11.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=9.5)
    plt.tight_layout()
    return fig


# ==========================================
# 4. 初始化 Session State 與左側邊欄設定
# ==========================================

if "protocols_df" not in st.session_state or "chip_qc_db" not in st.session_state:
    p_df, qc_db = load_database()
    st.session_state["protocols_df"] = p_df
    st.session_state["chip_qc_db"] = qc_db

if "loaded_images" not in st.session_state:
    st.session_state["loaded_images"] = {}  # {filename: {"type": "bytes"|"path", "data": ...}}

if "baselines_dict" not in st.session_state:
    st.session_state["baselines_dict"] = {}

st.title("Chip Image Analysis")
st.caption("3D 微流體晶片實驗參數資料庫、多來源影像管理與細胞遷移定量分析平台")

with st.sidebar:
    st.subheader("1. 紀錄檔備份與還原")
    db_json_str = json.dumps(
        {
            "protocols": st.session_state["protocols_df"].to_dict(orient="records"),
            "chip_qc": st.session_state["chip_qc_db"],
        },
        ensure_ascii=False,
        indent=2,
    )
    st.download_button(
        "匯出實驗參數紀錄檔 (.json)",
        data=db_json_str.encode("utf-8"),
        file_name="experiment_records.json",
        mime="application/json",
        use_container_width=True,
        help="雲端使用時建議下載保存；本機模式會自動存檔。",
    )
    up_db = st.file_uploader("還原歷史參數紀錄檔 (.json)", type=["json"], key="restore_db_file")
    if up_db is not None:
        try:
            restored = json.loads(up_db.getvalue().decode("utf-8"))
            if "protocols" in restored:
                st.session_state["protocols_df"] = pd.DataFrame(restored["protocols"])
            if "chip_qc" in restored:
                st.session_state["chip_qc_db"] = restored["chip_qc"]
            save_database(st.session_state["protocols_df"], st.session_state["chip_qc_db"])
            st.success("已成功還原歷史實驗參數紀錄。")
        except Exception as e:
            st.error(f"紀錄檔格式錯誤：{e}")

    st.divider()
    st.subheader("2. 影像與光照校正")
    img_mode = st.selectbox("影像類型", ["純綠色螢光圖 (Pure GFP)", "明視野 + 綠色螢光疊圖 (Merged)"])
    flat_field_correction = st.checkbox("啟用光照不均校正 (Pseudo Flat-Field)", value=True)
    bg_radius_px = st.slider("背景曲面平滑半徑 (px)", 30, 200, 80, 10, disabled=not flat_field_correction)

    st.divider()
    st.subheader("3. 比例尺與微柱對齊")
    align_mode = st.selectbox("對齊演算法", ["平移 + 微幅旋轉 (Euclidean)", "僅平移 (Translation)", "關閉自動對齊"])
    scale_um = st.number_input("比例尺長度 (um)", min_value=10.0, max_value=5000.0, value=500.0, step=50.0)
    scale_corner = st.selectbox("比例尺位置", ["右下角", "左下角", "底部全區"])
    manual_scale_px = st.number_input("手動覆寫比例尺像素 (0=自動)", min_value=0, max_value=3000, value=0, step=1)
    exclude_bottom_pct = st.slider("排除底部比例尺區 (%)", 0, 25, 12) / 100.0

    st.divider()
    st.subheader("4. 細胞分割與形態門檻")
    direction = st.selectbox(
        "癌細胞遷移方向",
        ["向下遷移 (上 -> 下)", "向上遷移 (下 -> 上)", "向右遷移 (左 -> 右)", "向左遷移 (右 -> 左)"],
    )
    thresh_mode = st.radio("閾值方式", ["手動閾值 (推薦統一各組標準)", "自動 Otsu 閾值"])
    manual_thresh = st.slider("手動螢光閾值 (0-255)", 5, 250, 35)
    min_area_um2 = st.number_input("最小細胞面積 (um^2)", min_value=1.0, max_value=5000.0, value=50.0, step=10.0)
    max_area_um2 = st.number_input("最大團塊面積 (um^2)", min_value=500.0, max_value=500000.0, value=100000.0, step=1000.0)
    cluster_thresh_um2 = st.number_input("多細胞團塊判定門檻 (um^2)", min_value=100.0, max_value=50000.0, value=1500.0, step=100.0)


# ==========================================
# 5. 上半部主工作區：左右分欄
# ==========================================

top_left, top_right = st.columns([1.2, 1.1], gap="medium")

with top_left:
    with st.container(border=True):
        st.subheader("區塊 A：匯入圖片、新增本次實驗參數與品管設定")
        tab_import, tab_new_exp, tab_all_proto = st.tabs(
            ["1. 匯入圖片與品管清單", "2. 輸入本次實驗參數 (歷史下拉)", "3. 完整歷史參數總表"]
        )

        df_proto = st.session_state["protocols_df"]
        existing_weeks = df_proto["Week"].astype(str).tolist()

        # ---------- 分頁 2：結構化實驗參數輸入表單 (下拉選單自動帶入所有歷史紀錄) ----------
        with tab_new_exp:
            st.caption("所有下拉選單皆自動彙整過去輸入過的紀錄；若要輸入全新條件，請在選單最下方選取「[新增自訂內容...]」。")

            tpl_col1, tpl_col2 = st.columns([1.3, 1.0])
            with tpl_col1:
                template_week = st.selectbox(
                    "帶入過去週次作為參數範本 (方便微調)",
                    options=existing_weeks,
                    index=len(existing_weeks) - 1,
                    key="exp_template_selector",
                )
            tpl_row = df_proto[df_proto["Week"] == template_week].iloc[0].to_dict()
            wk_key = re.sub(r"\W+", "_", template_week)

            with tpl_col2:
                next_wk_num = len(existing_weeks) + 1
                new_week_name = st.text_input(
                    "本次實驗週次/批次名稱 (同名則覆寫更新)",
                    value=f"Week {next_wk_num}",
                    key=f"f_{wk_key}_weekname",
                )

            f1, f2, f3 = st.columns(3)
            with f1:
                exp_date = st.text_input("實驗日期", value=str(date.today()), key=f"f_{wk_key}_date")
            with f2:
                cond_tag = combo_select("條件短標籤 (跨週比較用)", df_proto["Condition_Tag"].tolist(), tpl_row.get("Condition_Tag", ""), f"f_{wk_key}_tag")
            with f3:
                final_conc = st.number_input("最終膠體濃度 (mg/mL)", min_value=0.1, max_value=20.0, value=safe_float(tpl_row.get("Final_Conc_mg_mL", 2.0), 2.0), step=0.1, key=f"f_{wk_key}_conc")

            with st.expander("一、水膠種類、中和配方與固化條件", expanded=True):
                g1, g2 = st.columns(2)
                with g1:
                    collagen_type = combo_select("Collagen 種類 / 批號與效期", df_proto["Collagen_Type"].tolist(), tpl_row.get("Collagen_Type", ""), f"f_{wk_key}_coltype")
                    neut_recipe = combo_select("中和配方與緩衝液比例", df_proto["Neutralization_Recipe"].tolist(), tpl_row.get("Neutralization_Recipe", ""), f"f_{wk_key}_neut")
                    poly_cond = combo_select("聚合固化溫度與時間", df_proto["Polymerization_Cond"].tolist(), tpl_row.get("Polymerization_Cond", ""), f"f_{wk_key}_poly")
                with g2:
                    stock_conc = combo_select("原液濃度與溶劑", df_proto["Stock_Conc"].tolist(), tpl_row.get("Stock_Conc", ""), f"f_{wk_key}_stock")
                    target_ph = combo_select("中和後目標 pH 值", df_proto["Target_pH"].tolist(), tpl_row.get("Target_pH", ""), f"f_{wk_key}_ph")

            with st.expander("二、各流道內容物、灌注順序與晶片表面處理", expanded=True):
                ch1_content = combo_select("第一流道 (Channel 1) 內容物", df_proto["Channel_1_Content"].tolist(), tpl_row.get("Channel_1_Content", ""), f"f_{wk_key}_ch1")
                ch2_content = combo_select("中間流道 (Channel 2) 內容物", df_proto["Channel_2_Content"].tolist(), tpl_row.get("Channel_2_Content", ""), f"f_{wk_key}_ch2")
                ch3_content = combo_select("第三流道 (Channel 3) 內容物", df_proto["Channel_3_Content"].tolist(), tpl_row.get("Channel_3_Content", ""), f"f_{wk_key}_ch3")
                c_a, c_b = st.columns(2)
                with c_a:
                    inj_order = combo_select("灌注順序與分階段固化時序", df_proto["Injection_Order"].tolist(), tpl_row.get("Injection_Order", ""), f"f_{wk_key}_inj")
                    chip_geom = combo_select("晶片流道與微柱規格", df_proto["Chip_Geometry"].tolist(), tpl_row.get("Chip_Geometry", ""), f"f_{wk_key}_geom")
                    steril = combo_select("滅菌方式", df_proto["Sterilization_Method"].tolist(), tpl_row.get("Sterilization_Method", ""), f"f_{wk_key}_steril")
                with c_b:
                    inj_vol = combo_select("單道灌注體積與操作方式", df_proto["Injection_Volume_Method"].tolist(), tpl_row.get("Injection_Volume_Method", ""), f"f_{wk_key}_vol")
                    surf_hydro = combo_select("PDMS 疏水回復與表面處理", df_proto["Surface_Hydrophobicity"].tolist(), tpl_row.get("Surface_Hydrophobicity", ""), f"f_{wk_key}_surf")
                    diff_gap = st.number_input("細胞間擴散距離 (mm)", min_value=0.1, max_value=10.0, value=safe_float(tpl_row.get("Diffusion_Gap_mm", 0.6), 0.6), step=0.1, key=f"f_{wk_key}_gap")

            with st.expander("三、細胞密度、誘導條件、培養維護與顯微拍攝設定", expanded=False):
                b1, b2 = st.columns(2)
                with b1:
                    cancer_info = combo_select("癌細胞株 / 代數 / 種植密度", df_proto["Cancer_Cell_Info"].tolist(), tpl_row.get("Cancer_Cell_Info", ""), f"f_{wk_key}_cancer")
                    fluo_label = combo_select("螢光標記方式", df_proto["Fluorescence_Labeling"].tolist(), tpl_row.get("Fluorescence_Labeling", ""), f"f_{wk_key}_fluo")
                    img_setup = combo_select("顯微鏡倍率 / 曝光 / 拍攝間隔", df_proto["Imaging_Setup"].tolist(), tpl_row.get("Imaging_Setup", ""), f"f_{wk_key}_imgset")
                with b2:
                    stromal_info = combo_select("間質細胞來源 / 密度 / 誘導條件", df_proto["Stromal_Cell_Info"].tolist(), tpl_row.get("Stromal_Cell_Info", ""), f"f_{wk_key}_stromal")
                    serum_maint = combo_select("血清濃度 / 換液頻率 / 防蒸發措施", df_proto["Serum_Maintenance"].tolist(), tpl_row.get("Serum_Maintenance", ""), f"f_{wk_key}_serum")

            obs_result = st.text_area(
                "本次實驗整體觀測結果與異常紀錄 (氣泡、溢流、聚集、遷移現象)",
                value=str(tpl_row.get("Observation_Result", "")),
                height=75,
                key=f"f_{wk_key}_obs",
            )

            if st.button("儲存本次實驗參數至歷史資料庫", type="primary", use_container_width=True):
                new_rec = {
                    "Week": new_week_name.strip(),
                    "Experiment_Date": exp_date.strip(),
                    "Condition_Tag": cond_tag,
                    "Collagen_Type": collagen_type,
                    "Stock_Conc": stock_conc,
                    "Final_Conc_mg_mL": final_conc,
                    "Neutralization_Recipe": neut_recipe,
                    "Target_pH": target_ph,
                    "Polymerization_Cond": poly_cond,
                    "Chip_Geometry": chip_geom,
                    "Surface_Hydrophobicity": surf_hydro,
                    "Sterilization_Method": steril,
                    "Channel_1_Content": ch1_content,
                    "Channel_2_Content": ch2_content,
                    "Channel_3_Content": ch3_content,
                    "Diffusion_Gap_mm": diff_gap,
                    "Injection_Order": inj_order,
                    "Injection_Volume_Method": inj_vol,
                    "Cancer_Cell_Info": cancer_info,
                    "Stromal_Cell_Info": stromal_info,
                    "Fluorescence_Labeling": fluo_label,
                    "Serum_Maintenance": serum_maint,
                    "Imaging_Setup": img_setup,
                    "Observation_Result": obs_result.strip(),
                }
                cur_df = st.session_state["protocols_df"].copy()
                if new_rec["Week"] in cur_df["Week"].values:
                    cur_df = cur_df[cur_df["Week"] != new_rec["Week"]]
                cur_df = pd.concat([cur_df, pd.DataFrame([new_rec])], ignore_index=True)
                st.session_state["protocols_df"] = cur_df
                saved_ok = save_database(cur_df, st.session_state["chip_qc_db"])
                if saved_ok:
                    st.success(f"已儲存「{new_rec['Week']}」並寫入 {DB_FILE}，所有新輸入的選項已自動加入未來下拉選單。")
                else:
                    st.success(f"已儲存「{new_rec['Week']}」至本次工作階段（雲端環境請於左側欄點擊「匯出實驗參數紀錄檔」留存）。")

        # ---------- 分頁 3：歷史參數總表 (表格檢視與微調) ----------
        with tab_all_proto:
            st.caption("可直接檢視或雙擊微調所有歷史週次參數，修改後請按下儲存。")
            edited_proto_tbl = st.data_editor(
                st.session_state["protocols_df"],
                num_rows="dynamic",
                height=310,
                use_container_width=True,
                hide_index=True,
            )
            if st.button("更新並存檔歷史參數總表", use_container_width=True):
                st.session_state["protocols_df"] = edited_proto_tbl
                save_database(edited_proto_tbl, st.session_state["chip_qc_db"])
                st.success("歷史參數總表已更新存檔。")

        # ---------- 分頁 1：多來源匯入圖片 + 綁定本次實驗週次 + 品管清單 ----------
        with tab_import:
            source_mode = st.radio(
                "選擇圖片來源模式",
                [
                    "網頁上傳圖檔 (雲端與本機皆可用)",
                    "直接讀取電腦資料夾 (本機執行免上傳)",
                    "載入已歸檔實驗專案 (免重傳)",
                ],
                horizontal=True,
            )

            assign_col1, assign_col2 = st.columns([1.4, 1.0])
            with assign_col1:
                force_wk_choice = st.selectbox(
                    "新匯入圖片的週次歸屬（預設依檔名自動判別，亦可強制指定為新建週次）",
                    options=["依檔名自動解析 (如 C2-1 -> Week 2)"] + st.session_state["protocols_df"]["Week"].astype(str).tolist(),
                )
            force_wk_val = "" if force_wk_choice.startswith("依檔名") else force_wk_choice

            with assign_col2:
                st.write("")
                st.write("")
                if st.button("清空目前工作區已載入圖檔", use_container_width=True):
                    st.session_state["loaded_images"] = {}
                    st.rerun()

            if source_mode.startswith("網頁上傳"):
                uploaded_files = st.file_uploader(
                    "拖曳或選取顯微照片 (PNG, JPG, TIF)",
                    type=["png", "jpg", "jpeg", "tif", "tiff"],
                    accept_multiple_files=True,
                )
                if uploaded_files:
                    for uf in uploaded_files:
                        st.session_state["loaded_images"][uf.name] = {
                            "type": "bytes",
                            "data": uf.getvalue(),
                            "force_week": force_wk_val,
                        }
                    sv_c1, sv_c2 = st.columns([1.4, 1.0])
                    with sv_c1:
                        proj_save_name = st.text_input(
                            "歸檔專案名稱 (本機執行時可存進平台專案庫)",
                            value=force_wk_val if force_wk_val else "New_Experiment",
                        )
                    with sv_c2:
                        st.write("")
                        st.write("")
                        if st.button("將此次上傳圖檔存檔至專案庫", use_container_width=True):
                            n_saved = save_uploaded_to_project(uploaded_files, proj_save_name)
                            st.success(f"已將 {n_saved} 張圖檔存檔至 {IMAGE_STORE_DIR}/{proj_save_name}。")

            elif source_mode.startswith("直接讀取電腦"):
                st.caption("僅於自己電腦執行 `streamlit run app.py` 時可讀取本機硬碟路徑（完整支援中文路徑）。")
                dir_c1, dir_c2 = st.columns([2.2, 0.9])
                with dir_c1:
                    local_dir = st.text_input(
                        "貼上電腦照片資料夾完整路徑",
                        placeholder=r"例如：D:\論文實驗照片\Week6",
                    )
                with dir_c2:
                    st.write("")
                    st.write("")
                    inc_sub = st.checkbox("含子資料夾", value=True)
                if st.button("掃描並直接載入該資料夾圖檔", use_container_width=True):
                    scanned = scan_folder_images(local_dir.strip().strip('"'), inc_sub)
                    if scanned:
                        for fname, entry in scanned.items():
                            entry["force_week"] = force_wk_val
                            st.session_state["loaded_images"][fname] = entry
                        st.success(f"已從電腦資料夾直接載入 {len(scanned)} 張圖檔（無需複製上傳）。")
                    else:
                        st.error("找不到該資料夾或資料夾內沒有 PNG / JPG / TIF 圖檔（若目前在雲端網址，請改用本機模式或網頁上傳）。")

            else:
                saved_projs = list_saved_projects()
                if not saved_projs:
                    st.info(f"目前尚未歸檔任何實驗專案（{IMAGE_STORE_DIR}/ 為空）。請先由前兩種模式載入並存檔。")
                else:
                    picked_projs = st.multiselect("勾選要載入的已存檔實驗專案", options=saved_projs, default=saved_projs[-1:])
                    if st.button("載入選取之歷史專案圖檔", use_container_width=True):
                        loaded_cnt = 0
                        for pj in picked_projs:
                            p_dir = os.path.join(IMAGE_STORE_DIR, pj)
                            scanned = scan_folder_images(p_dir, True)
                            for fname, entry in scanned.items():
                                entry["force_week"] = force_wk_val
                                st.session_state["loaded_images"][fname] = entry
                                loaded_cnt += 1
                        st.success(f"已從專案庫直接載入 {loaded_cnt} 張圖檔。")

            file_map = st.session_state["loaded_images"]
            if not file_map:
                st.info("尚未載入任何圖檔。請於上方選擇圖片來源，或先切換至「2. 輸入本次實驗參數」建立新週次條件。")
                st.stop()

            df_meta_raw = pd.DataFrame(
                [
                    parse_filename_metadata(
                        fname,
                        idx,
                        st.session_state["chip_qc_db"],
                        force_week=entry.get("force_week", ""),
                    )
                    for idx, (fname, entry) in enumerate(file_map.items())
                ]
            )

            edited_meta = st.data_editor(
                df_meta_raw[
                    [
                        "Filename",
                        "Week",
                        "Group",
                        "Chip_ID",
                        "Position",
                        "Day",
                        "Time_Label",
                        "QC_Status",
                        "Defect_Category",
                        "QC_Note",
                    ]
                ],
                column_config={
                    "Filename": st.column_config.TextColumn("檔名", disabled=True),
                    "Week": st.column_config.SelectboxColumn(
                        "週次", options=st.session_state["protocols_df"]["Week"].astype(str).tolist() + ["Unassigned"]
                    ),
                    "Group": st.column_config.SelectboxColumn("組別", options=["Control", "NF", "CAF", "Unknown"]),
                    "Chip_ID": st.column_config.TextColumn("晶片編號"),
                    "Position": st.column_config.SelectboxColumn("視野", options=["Left", "Middle", "Right", "Single"]),
                    "Day": st.column_config.NumberColumn("天數", step=0.5),
                    "Time_Label": st.column_config.TextColumn("時間標籤"),
                    "QC_Status": st.column_config.SelectboxColumn("品管狀態", options=["Valid", "Caution", "Excluded"]),
                    "Defect_Category": st.column_config.SelectboxColumn("瑕疵分類", options=DEFECT_OPTIONS),
                    "QC_Note": st.column_config.TextColumn("逐片觀測紀錄"),
                },
                height=190,
                use_container_width=True,
                hide_index=True,
            )

            qc_c1, qc_c2, qc_c3 = st.columns([1.1, 1.1, 0.9])
            with qc_c1:
                exclude_defects = st.checkbox("統計自動排除 Excluded 晶片", value=True)
            with qc_c2:
                include_caution = st.checkbox("統計納入 Caution 晶片", value=True)
            with qc_c3:
                if st.button("記住上方晶片品管註記", use_container_width=True):
                    for _, r_qc in edited_meta.iterrows():
                        cid = str(r_qc["Chip_ID"]).upper().strip()
                        if cid and cid != "UNKNOWN":
                            st.session_state["chip_qc_db"][cid] = [
                                r_qc["QC_Status"],
                                r_qc["Defect_Category"],
                                r_qc["QC_Note"],
                            ]
                    save_database(st.session_state["protocols_df"], st.session_state["chip_qc_db"])
                    st.toast("已將晶片品管註記存入歷史紀錄。")

            available_weeks = sorted(edited_meta["Week"].unique().tolist())
            selected_weeks = st.multiselect("納入本次運算之週次", options=available_weeks, default=available_weeks)

            df_active = edited_meta[edited_meta["Week"].isin(selected_weeks)].copy()
            if df_active.empty:
                st.warning("請至少選擇一個週次。")
                st.stop()

            df_active["Series_Key"] = df_active["Week"] + " | " + df_active["Chip_ID"] + " | " + df_active["Position"]
            series_list = sorted(df_active["Series_Key"].unique().tolist())

        run_clicked = st.button("執行全自動微柱對齊、參數關聯與定量分析", type="primary", use_container_width=True)

with top_right:
    with st.container(border=True):
        st.subheader("區塊 B：比例尺校正、微柱基準線與參數對照")

        sel_col, btn_col = st.columns([2.2, 1.0])
        with sel_col:
            selected_series = st.selectbox("預覽晶片視野序列 (首日對齊基準)", options=series_list)

        series_df = df_active[df_active["Series_Key"] == selected_series].sort_values("Day")
        ref_row_preview = series_df.iloc[0]
        ref_filename = ref_row_preview["Filename"]
        ref_img = load_image_rgb(file_map[ref_filename])
        h, w = ref_img.shape[:2]

        wk_match = st.session_state["protocols_df"][
            st.session_state["protocols_df"]["Week"] == ref_row_preview["Week"]
        ]
        if not wk_match.empty:
            p_rec = wk_match.iloc[0]
            with st.expander(f"檢視 {ref_row_preview['Week']} 完整實驗參數 ({ref_row_preview['Chip_ID']})", expanded=False):
                st.markdown(
                    f"- **膠材與濃度**：{p_rec['Collagen_Type']} ｜ 最終 **{p_rec['Final_Conc_mg_mL']} mg/mL**（原液：{p_rec['Stock_Conc']}）\n"
                    f"- **中和與固化**：{p_rec['Neutralization_Recipe']} ｜ pH：{p_rec['Target_pH']} ｜ {p_rec['Polymerization_Cond']}\n"
                    f"- **三流道內容**：Ch1={p_rec['Channel_1_Content']} ｜ Ch2={p_rec['Channel_2_Content']} ｜ Ch3={p_rec['Channel_3_Content']}\n"
                    f"- **灌注與表面**：{p_rec['Injection_Order']}（{p_rec['Injection_Volume_Method']}）｜ {p_rec['Surface_Hydrophobicity']}\n"
                    f"- **細胞與維護**：{p_rec['Cancer_Cell_Info']} vs. {p_rec['Stromal_Cell_Info']} ｜ {p_rec['Serum_Maintenance']}\n"
                    f"- **拍攝與觀測**：{p_rec['Imaging_Setup']} ｜ {p_rec['Observation_Result']}"
                )

        if manual_scale_px > 0:
            bar_w = manual_scale_px
            um_per_px = scale_um / float(bar_w)
            bar_box = None
            scale_msg = f"手動比例尺：{bar_w} px = {scale_um:g} um ({um_per_px:.4f} um/px)"
            scale_ok = True
        else:
            bar_w, um_per_px, bar_box = detect_scale_bar(ref_img, scale_corner, scale_um)
            if um_per_px is None:
                um_per_px = 1.0
                scale_msg = "未偵測到白色比例尺，目前暫以 1.0 um/px 計算，請於左側欄手動覆寫像素值。"
                scale_ok = False
            else:
                scale_msg = f"自動比例尺：{bar_w} px = {scale_um:g} um ({um_per_px:.4f} um/px)"
                scale_ok = True

        max_axis = h - 1 if "下" in direction or "上" in direction else w - 1
        default_base = min(st.session_state["baselines_dict"].get(selected_series, max_axis // 2), max_axis)

        curr_baseline = st.slider(
            f"微柱基準線位置 ({ref_filename} | QC: {ref_row_preview['QC_Status']})",
            min_value=0,
            max_value=max_axis,
            value=default_base,
        )
        st.session_state["baselines_dict"][selected_series] = curr_baseline

        with btn_col:
            st.write("")
            st.write("")
            if st.button("套用基準線至全部視野", use_container_width=True):
                for s_key in series_list:
                    st.session_state["baselines_dict"][s_key] = curr_baseline
                st.toast(f"已套用基準線 ({curr_baseline} px) 至全部 {len(series_list)} 個視野。")

        if scale_ok:
            st.caption(f"{scale_msg} | 圖例：黃線=基準線、淡綠線=+100/+200 um、紅=單細胞、橘=團塊、青=未跨界")
        else:
            st.warning(scale_msg)

        preview = ref_img.copy()
        if bar_box is not None:
            bx, by, bw, bh = bar_box
            cv2.rectangle(preview, (bx - 3, by - 3), (bx + bw + 3, by + bh + 3), (255, 0, 255), 3)
        if "下" in direction or "上" in direction:
            cv2.line(preview, (0, curr_baseline), (w - 1, curr_baseline), (255, 255, 0), 3)
        else:
            cv2.line(preview, (curr_baseline, 0), (curr_baseline, h - 1), (255, 255, 0), 3)

        _, _, seg_preview = analyze_single_image(
            ref_img,
            img_mode,
            um_per_px,
            curr_baseline,
            direction,
            thresh_mode,
            manual_thresh,
            min_area_um2,
            max_area_um2,
            cluster_thresh_um2,
            flat_field_correction,
            bg_radius_px,
            exclude_bottom_pct,
        )

        p1, p2 = st.columns(2)
        with p1:
            st.image(preview, caption="原圖與基準線 / 比例尺", use_container_width=True)
        with p2:
            st.image(seg_preview, caption="校正後分割與侵襲深度區", use_container_width=True)


# ==========================================
# 6. 執行批次運算並整合完整參數資料庫
# ==========================================

if run_clicked:
    proto_lookup = {}
    for _, prow in st.session_state["protocols_df"].dropna(subset=["Week"]).iterrows():
        wk_k = str(prow["Week"]).strip()
        proto_lookup[wk_k] = prow.to_dict()

    all_detail_rows = []
    all_cell_rows = []
    visual_records = {}

    progress_bar = st.progress(0)
    total_imgs = len(df_active)
    done_cnt = 0

    for s_key in series_list:
        sub_df = df_active[df_active["Series_Key"] == s_key].sort_values("Day")
        visual_records[s_key] = []

        ref_row = sub_df.iloc[0]
        ref_rgb = load_image_rgb(file_map[ref_row["Filename"]])
        ref_h, ref_w = ref_rgb.shape[:2]
        ref_max_axis = ref_h - 1 if "下" in direction or "上" in direction else ref_w - 1

        if manual_scale_px > 0:
            s_um_per_px = scale_um / float(manual_scale_px)
        else:
            _, detected_mpp, _ = detect_scale_bar(ref_rgb, scale_corner, scale_um)
            s_um_per_px = detected_mpp if detected_mpp is not None else 1.0

        s_baseline = min(st.session_state["baselines_dict"].get(s_key, ref_max_axis // 2), ref_max_axis)

        d0_day = float(ref_row["Day"])
        d0_area = d0_major = d0_int = d0_com = d0_lead = d0_cnt = None
        series_d0_flag = "首日影像檢核正常"

        for idx, (_, row_meta) in enumerate(sub_df.iterrows()):
            fname = row_meta["Filename"]
            curr_rgb = load_image_rgb(file_map[fname])

            if idx == 0 or align_mode == "關閉自動對齊":
                aligned_rgb = curr_rgb
                dx, dy, angle_deg, method = 0.0, 0.0, 0.0, "Reference"
            else:
                aligned_rgb, dx, dy, angle_deg, method = align_image_to_reference(
                    ref_rgb, curr_rgb, img_mode, align_mode
                )

            summary, single_cells, vis_img = analyze_single_image(
                aligned_rgb,
                img_mode,
                s_um_per_px,
                s_baseline,
                direction,
                thresh_mode,
                manual_thresh,
                min_area_um2,
                max_area_um2,
                cluster_thresh_um2,
                flat_field_correction,
                bg_radius_px,
                exclude_bottom_pct,
            )

            if idx == 0:
                d0_area = summary["Mean_Cell_Area_um2"]
                d0_major = summary["Mean_Major_Axis_um"]
                d0_int = summary["Mean_Fluorescence_Intensity"]
                d0_com = summary["Intensity_CoM_um"]
                d0_lead = summary["Leading_Edge_95pct_um"]
                d0_cnt = summary["Total_Object_Count"]
                series_d0_flag = evaluate_day0_image_qc(summary)

            elapsed_days = float(row_meta["Day"]) - d0_day
            area_exp_pct = ((summary["Mean_Cell_Area_um2"] - d0_area) / d0_area * 100.0) if d0_area else 0.0
            major_exp_pct = ((summary["Mean_Major_Axis_um"] - d0_major) / d0_major * 100.0) if d0_major else 0.0
            cnt_chg_pct = ((summary["Total_Object_Count"] - d0_cnt) / d0_cnt * 100.0) if d0_cnt else 0.0
            rel_int_ratio = (summary["Mean_Fluorescence_Intensity"] / d0_int) if d0_int else 1.0
            com_shift_um = summary["Intensity_CoM_um"] - d0_com
            inv_velocity = (summary["Leading_Edge_95pct_um"] - d0_lead) / elapsed_days if elapsed_days > 0 else 0.0

            wk_str = str(row_meta["Week"]).strip()
            p_info = proto_lookup.get(wk_str, {})

            qc_st = row_meta["QC_Status"]
            included_in_stats = True
            if exclude_defects and qc_st == "Excluded":
                included_in_stats = False
            if (not include_caution) and qc_st == "Caution":
                included_in_stats = False

            out_row = {
                "Week": wk_str,
                "Condition_Tag": str(p_info.get("Condition_Tag", wk_str)),
                "Collagen_Type": str(p_info.get("Collagen_Type", "Unassigned")),
                "Final_Conc_mg_mL": safe_float(p_info.get("Final_Conc_mg_mL", 0.0)),
                "Polymerization_Cond": str(p_info.get("Polymerization_Cond", "Unassigned")),
                "Injection_Order": str(p_info.get("Injection_Order", "Unassigned")),
                "Channel_1_Content": str(p_info.get("Channel_1_Content", "Unassigned")),
                "Channel_2_Content": str(p_info.get("Channel_2_Content", "Unassigned")),
                "Channel_3_Content": str(p_info.get("Channel_3_Content", "Unassigned")),
                "Diffusion_Gap_mm": safe_float(p_info.get("Diffusion_Gap_mm", 0.0)),
                "Surface_Hydrophobicity": str(p_info.get("Surface_Hydrophobicity", "Unassigned")),
                "Serum_Maintenance": str(p_info.get("Serum_Maintenance", "Unassigned")),
                "Group": row_meta["Group"],
                "Chip_ID": row_meta["Chip_ID"],
                "Position": row_meta["Position"],
                "Day": row_meta["Day"],
                "Time_Label": row_meta["Time_Label"],
                "QC_Status": qc_st,
                "Defect_Category": row_meta["Defect_Category"],
                "Included_In_Stats": included_in_stats,
                "QC_Note": row_meta["QC_Note"],
                "Auto_D0_QC_Flag": series_d0_flag,
                "Filename": fname,
                "um_per_px": round(s_um_per_px, 4),
                "Align_Method": method,
                "Shift_X_px": round(dx, 2),
                "Shift_Y_px": round(dy, 2),
                "Rotation_deg": round(angle_deg, 3),
                "Relative_Intensity_vs_D0": round(rel_int_ratio, 3),
                "Area_Expansion_Rate_pct": round(area_exp_pct, 2),
                "Major_Axis_Change_Rate_pct": round(major_exp_pct, 2),
                "Object_Count_Change_pct": round(cnt_chg_pct, 2),
                "CoM_Shift_um": round(com_shift_um, 2),
                "Invasion_Velocity_um_per_day": round(inv_velocity, 2),
            }
            out_row.update(summary)
            all_detail_rows.append(out_row)

            for c_item in single_cells:
                c_item["Week"] = wk_str
                c_item["Condition_Tag"] = out_row["Condition_Tag"]
                c_item["Group"] = row_meta["Group"]
                c_item["Chip_ID"] = row_meta["Chip_ID"]
                c_item["Position"] = row_meta["Position"]
                c_item["Day"] = row_meta["Day"]
                c_item["QC_Status"] = qc_st
                c_item["Included_In_Stats"] = included_in_stats
                c_item["Filename"] = fname
                all_cell_rows.append(c_item)

            overlay_img = make_alignment_overlay(ref_rgb, aligned_rgb, img_mode)
            visual_records[s_key].append(
                (
                    row_meta["Time_Label"],
                    fname,
                    overlay_img,
                    vis_img,
                    dx,
                    dy,
                    angle_deg,
                    qc_st,
                    row_meta["Defect_Category"],
                    row_meta["QC_Note"],
                    series_d0_flag,
                )
            )

            done_cnt += 1
            progress_bar.progress(done_cnt / total_imgs)

    df_detail = pd.DataFrame(all_detail_rows)
    df_cells = pd.DataFrame(all_cell_rows)
    df_valid = df_detail[df_detail["Included_In_Stats"]].copy()

    agg_cols = [
        "Mean_Fluorescence_Intensity",
        "Relative_Intensity_vs_D0",
        "Total_Fluorescence_CTCF",
        "Mean_Cell_Area_um2",
        "Area_Expansion_Rate_pct",
        "Object_Count_Change_pct",
        "Mean_Major_Axis_um",
        "Mean_Aspect_Ratio",
        "Mean_Circularity",
        "Mean_Solidity",
        "Mean_Alignment_Angle_deg",
        "Cluster_Ratio_pct",
        "Invading_Object_Count",
        "Total_Migration_Area_um2",
        "Migration_Area_Fraction_pct",
        "Zone_0_100um_Area_um2",
        "Zone_100_200um_Area_um2",
        "Zone_over_200um_Area_um2",
        "CoM_Shift_um",
        "Invasion_Velocity_um_per_day",
        "Mean_Migration_Distance_um",
        "Leading_Edge_95pct_um",
        "Max_Migration_Distance_um",
    ]

    if not df_valid.empty:
        df_grouped = (
            df_valid.groupby(["Week", "Condition_Tag", "Group", "Day"], as_index=False)
            .agg(
                Valid_Image_Count=("Filename", "count"),
                **{f"{col}_Mean": (col, "mean") for col in agg_cols},
                **{f"{col}_SD": (col, "std") for col in agg_cols},
            )
            .fillna(0.0)
        )
    else:
        df_grouped = pd.DataFrame()

    yield_rows = []
    for wk_name, w_df in df_detail.groupby("Week"):
        chips_unique = w_df.drop_duplicates(subset=["Chip_ID"])
        total_c = len(chips_unique)
        valid_c = int((chips_unique["QC_Status"] == "Valid").sum())
        caut_c = int((chips_unique["QC_Status"] == "Caution").sum())
        excl_c = int((chips_unique["QC_Status"] == "Excluded").sum())
        yield_pct = ((valid_c + caut_c) / total_c * 100.0) if total_c > 0 else 0.0

        excl_chips = chips_unique[chips_unique["QC_Status"] == "Excluded"]
        excl_detail = " | ".join(
            [f"{r['Chip_ID']}[{r['Defect_Category']}]: {r['QC_Note']}" for _, r in excl_chips.iterrows()]
        )
        p_meta = proto_lookup.get(wk_name, {})
        yield_rows.append(
            {
                "Week": wk_name,
                "Collagen_Type": w_df.iloc[0]["Collagen_Type"],
                "Final_Conc_mg_mL": w_df.iloc[0]["Final_Conc_mg_mL"],
                "Injection_Order": w_df.iloc[0]["Injection_Order"],
                "Diffusion_Gap_mm": w_df.iloc[0]["Diffusion_Gap_mm"],
                "Total_Chips": total_c,
                "Valid": valid_c,
                "Caution": caut_c,
                "Excluded": excl_c,
                "Usable_Yield_pct": round(yield_pct, 1),
                "Excluded_Chips_Details": excl_detail if excl_detail else "無",
                "Observation_Result": str(p_meta.get("Observation_Result", "")),
            }
        )
    df_yield = pd.DataFrame(yield_rows)

    st.session_state["analysis_results"] = {
        "df_detail": df_detail,
        "df_valid": df_valid,
        "df_cells": df_cells,
        "df_grouped": df_grouped,
        "df_yield": df_yield,
        "proto_lookup": proto_lookup,
        "visual_records": visual_records,
        "series_list": series_list,
    }
    progress_bar.empty()


# ==========================================
# 7. 下半部結果總覽儀表板
# ==========================================

if "analysis_results" in st.session_state:
    res = st.session_state["analysis_results"]
    df_detail = res["df_detail"]
    df_valid = res["df_valid"]
    df_cells = res["df_cells"]
    df_grouped = res["df_grouped"]
    df_yield = res["df_yield"]
    proto_lookup = res["proto_lookup"]
    visual_records = res["visual_records"]
    res_series_list = res["series_list"]

    st.divider()
    st.subheader("區塊 C：量化總覽、實驗條件對照與自動判讀")

    weeks_done = sorted(df_detail["Week"].unique().tolist())
    dash_options = weeks_done + (["全部納入週次 (跨條件總覽)"] if len(weeks_done) > 1 else [])
    dash_wk = st.selectbox("選擇檢視週次或跨條件總覽", options=dash_options, key="dash_week_select")

    is_cross_view = dash_wk == "全部納入週次 (跨條件總覽)"
    wk_det = df_detail if is_cross_view else df_detail[df_detail["Week"] == dash_wk]
    wk_val = df_valid if is_cross_view else df_valid[df_valid["Week"] == dash_wk]
    wk_grp = df_grouped if (is_cross_view or df_grouped.empty) else df_grouped[df_grouped["Week"] == dash_wk]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("納入統計 / 總影像", f"{len(wk_val)} / {len(wk_det)} 張", f"排除 {len(wk_det) - len(wk_val)} 張瑕疵影像")

    if not wk_grp.empty:
        max_d = wk_grp["Day"].max()
        end_grp = wk_grp[wk_grp["Day"] == max_d]
        top_mig = end_grp.loc[end_grp["Max_Migration_Distance_um_Mean"].idxmax()]
        top_ar = end_grp.loc[end_grp["Mean_Aspect_Ratio_Mean"].idxmax()]
        best_align = end_grp.loc[end_grp["Mean_Alignment_Angle_deg_Mean"].idxmin()]
        k2.metric(f"終點最高最大遷移距離 (Day {max_d:g})", f"{top_mig['Max_Migration_Distance_um_Mean']:.1f} um", f"{top_mig['Group']} ({top_mig['Condition_Tag']})")
        k3.metric(f"終點最高極化長寬比 (Day {max_d:g})", f"{top_ar['Mean_Aspect_Ratio_Mean']:.2f}", f"{top_ar['Group']} ({top_ar['Condition_Tag']})")
        k4.metric(f"終點最佳趨化排列角 (Day {max_d:g})", f"{best_align['Mean_Alignment_Angle_deg_Mean']:.1f} deg", f"{best_align['Group']} (越近 0 越定向)")
    else:
        k2.metric("終點最高最大遷移距離", "無有效數據", "皆為 Excluded")
        k3.metric("終點最高極化長寬比", "無有效數據", "皆為 Excluded")
        k4.metric("終點最佳趨化排列角", "無有效數據", "皆為 Excluded")

    diag_c1, diag_c2 = st.columns([1.05, 1.1], gap="medium")
    with diag_c1:
        with st.container(border=True):
            st.markdown("**當前視圖完整實驗參數規格**")
            if not is_cross_view and dash_wk in proto_lookup:
                p_cur = proto_lookup[dash_wk]
                st.markdown(
                    f"- **膠材與濃度**：{p_cur.get('Collagen_Type')} ｜ **{p_cur.get('Final_Conc_mg_mL')} mg/mL**（pH：{p_cur.get('Target_pH')}）\n"
                    f"- **三流道內容**：Ch1={p_cur.get('Channel_1_Content')} ｜ Ch2={p_cur.get('Channel_2_Content')} ｜ Ch3={p_cur.get('Channel_3_Content')}\n"
                    f"- **灌注與固化**：{p_cur.get('Injection_Order')} ｜ {p_cur.get('Polymerization_Cond']}\n"
                    f"- **晶片與細胞**：{p_cur.get('Surface_Hydrophobicity')} ｜ {p_cur.get('Cancer_Cell_Info']} vs. {p_cur.get('Stromal_Cell_Info')}\n"
                    f"- **維護與拍攝**：{p_cur.get('Serum_Maintenance')} ｜ {p_cur.get('Imaging_Setup')}\n"
                    f"- **觀測與診斷**：{p_cur.get('Observation_Result')}"
                )
            else:
                st.markdown("跨週次總覽模式：涵蓋多種實驗參數條件，建議於右側選取「5. 跨週次實驗條件對比圖」檢視優化成效。")

    with diag_c2:
        with st.container(border=True):
            st.markdown("**整合實驗參數與影像特徵之自動判讀摘要**")
            for j_text in generate_integrated_judgments(df_detail, df_valid, dash_wk):
                st.markdown(f"- {j_text}")

    res_left, res_right = st.columns([1.05, 1.25], gap="medium")

    with res_left:
        with st.container(border=True):
            st.markdown("**量化報表、製程良率總表與 CSV 匯出**")
            t1, t2, t3, t4 = st.tabs(["組別統計 (品管通過)", "全影像明細 (含完整參數)", "各週製程良率表", "單細胞明細"])
            with t1:
                if wk_grp.empty:
                    st.warning("目前檢視範圍無通過品管（Valid/Caution）之晶片統計資料。")
                else:
                    st.dataframe(wk_grp, height=360, use_container_width=True, hide_index=True)
            with t2:
                st.dataframe(wk_det, height=360, use_container_width=True, hide_index=True)
            with t3:
                st.dataframe(df_yield, height=360, use_container_width=True, hide_index=True)
            with t4:
                wk_cells = df_cells if is_cross_view else df_cells[df_cells["Week"] == dash_wk]
                st.dataframe(wk_cells, height=360, use_container_width=True, hide_index=True)

            d1, d2, d3 = st.columns(3)
            d1.download_button(
                "下載組別彙總 CSV",
                data=df_grouped.to_csv(index=False).encode("utf-8-sig") if not df_grouped.empty else b"",
                file_name="Chip_Group_Summary_QC_Passed.csv",
                mime="text/csv",
                use_container_width=True,
                disabled=df_grouped.empty,
            )
            d2.download_button(
                "下載全影像明細 CSV",
                data=df_detail.to_csv(index=False).encode("utf-8-sig"),
                file_name="Chip_All_Images_Detailed.csv",
                mime="text/csv",
                use_container_width=True,
            )
            d3.download_button(
                "下載製程良率表 CSV",
                data=df_yield.to_csv(index=False).encode("utf-8-sig"),
                file_name="Chip_Weekly_Yield_Table.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with res_right:
        with st.container(border=True):
            st.markdown("**論文定量圖表預覽與匯出 (300 DPI，僅繪製通過品管之數據)**")
            if wk_val.empty:
                st.warning("目前檢視範圍無通過品管之晶片，無法繪製統計圖表。")
            else:
                chart_options = [
                    "1. 核心遷移與螢光趨勢圖 (含獨立數據點)",
                    "2. EMT 細胞極化形態與趨化夾角趨勢圖",
                    "3. 終點侵襲深度分區堆疊圖 (0-100 / 100-200 / >200 um)",
                    "4. 終點單點分布圖 (Univariate Scatter Plot)",
                    "5. 跨週次實驗條件對比圖 (不同膠材/濃度/SOP 比較)",
                ]
                chart_choice = st.selectbox("選擇圖表類型", chart_options, index=4 if is_cross_view else 0, key="chart_selector")
                plot_wk = weeks_done[0] if is_cross_view else dash_wk

                if chart_choice.startswith("5."):
                    cmp_map = {
                        "最大遷移距離 (Max Migration Distance, um)": ("Max_Migration_Distance_um", "Max Migration Distance (um)"),
                        "總遷移面積 (Total Migration Area, um^2)": ("Total_Migration_Area_um2", "Total Migration Area (um^2)"),
                        "面積擴張率 (Area Expansion Rate, %)": ("Area_Expansion_Rate_pct", "Area Expansion Rate (%)"),
                        "極化長寬比 (Aspect Ratio)": ("Mean_Aspect_Ratio", "Aspect Ratio"),
                    }
                    c_pick = st.selectbox("選擇跨條件比較指標", list(cmp_map.keys()), key="cross_cmp_metric")
                    m_col, m_label = cmp_map[c_pick]
                    fig_out = plot_cross_condition_comparison(df_valid, m_col, m_label)
                    dl_name = f"Chip_CrossCondition_{m_col}.png"
                elif chart_choice.startswith("1."):
                    core_metrics = [
                        ("Relative_Intensity_vs_D0", "Relative Intensity (vs. Day 0)", "Normalized Fluorescence Intensity"),
                        ("Mean_Cell_Area_um2", "Individual Cell Area (um^2)", "Individual Cell Area"),
                        ("Total_Migration_Area_um2", "Total Migration Area (um^2)", "Total Migration Area"),
                        ("Max_Migration_Distance_um", "Max Migration Distance (um)", "Max Migration Distance"),
                    ]
                    fig_out = plot_trend_grid(df_grouped, df_valid, plot_wk, core_metrics)
                    dl_name = f"Chip_{plot_wk.replace(' ', '_')}_Core_Trends.png"
                elif chart_choice.startswith("2."):
                    emt_metrics = [
                        ("Mean_Aspect_Ratio", "Aspect Ratio (Major / Minor)", "Cell Polarization (Aspect Ratio)"),
                        ("Mean_Circularity", "Circularity (0 - 1)", "Cell Circularity"),
                        ("Mean_Alignment_Angle_deg", "Alignment Angle (deg, 0=Directed)", "Chemotactic Alignment"),
                        ("Cluster_Ratio_pct", "Multicellular Cluster Ratio (%)", "Collective Invasion Ratio"),
                    ]
                    fig_out = plot_trend_grid(df_grouped, df_valid, plot_wk, emt_metrics)
                    dl_name = f"Chip_{plot_wk.replace(' ', '_')}_EMT_Morphology.png"
                elif chart_choice.startswith("3."):
                    fig_out = plot_spatial_zones(df_grouped, plot_wk)
                    dl_name = f"Chip_{plot_wk.replace(' ', '_')}_Spatial_Depth.png"
                else:
                    scatter_metric_map = {
                        "最大遷移距離 (Max Migration Distance, um)": ("Max_Migration_Distance_um", "Max Migration Distance (um)"),
                        "總遷移面積 (Total Migration Area, um^2)": ("Total_Migration_Area_um2", "Total Migration Area (um^2)"),
                        "螢光質心位移 (CoM Shift, um)": ("CoM_Shift_um", "Center of Mass Shift (um)"),
                        "極化長寬比 (Aspect Ratio)": ("Mean_Aspect_Ratio", "Aspect Ratio"),
                        "趨化排列夾角 (Alignment Angle, deg)": ("Mean_Alignment_Angle_deg", "Alignment Angle (deg)"),
                    }
                    s_choice = st.selectbox("選擇分布圖指標", list(scatter_metric_map.keys()), key="scatter_metric")
                    m_col, m_label = scatter_metric_map[s_choice]
                    fig_out = plot_endpoint_scatter(df_valid, plot_wk, m_col, m_label)
                    dl_name = f"Chip_{plot_wk.replace(' ', '_')}_{m_col}_Scatter.png"

                st.pyplot(fig_out)
                buf = io.BytesIO()
                fig_out.savefig(buf, format="png", dpi=300, bbox_inches="tight")
                plt.close(fig_out)
                st.download_button(
                    "下載目前圖表 (300 DPI PNG)",
                    data=buf.getvalue(),
                    file_name=dl_name,
                    mime="image/png",
                    use_container_width=True,
                )

    with st.container(border=True):
        v_head1, v_head2 = st.columns([1.4, 1.0])
        with v_head1:
            st.markdown("**區塊 D：各視野微柱對齊與細胞侵襲視覺驗證**")
        with v_head2:
            inspect_series = st.selectbox(
                "選擇檢視之晶片視野",
                options=res_series_list,
                key="vis_series_pick",
                label_visibility="collapsed",
            )

        records = visual_records.get(inspect_series, [])
        if records:
            st.caption(
                f"品管狀態：{records[0][7]} ｜ 分類：{records[0][8]} ｜ 觀測紀錄：{records[0][9]} ｜ 首日影像檢核：{records[0][10]}"
            )
            view_mode = st.radio(
                "顯示圖層",
                ["細胞分割與侵襲分區圖", "微柱對齊疊合圖 (品紅=首日, 青=當日, 白=重合)"],
                horizontal=True,
                key="vis_mode_radio",
            )
            cols_vis = st.columns(min(len(records), 4))
            for i, (t_label, fname, overlay_img, vis_img, dx, dy, ang, _, _, _, _) in enumerate(records):
                with cols_vis[i % len(cols_vis)]:
                    img_show = vis_img if view_mode.startswith("細胞分割") else overlay_img
                    st.image(
                        img_show,
                        caption=f"{t_label} | dx={dx:.1f}, dy={dy:.1f}, rot={ang:.2f} deg",
                        use_container_width=True,
                    )
