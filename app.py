import io
import os
import re
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Chip Image Analysis",
    layout="wide",
)

# ==========================================
# 檔名解析與影像處理函式
# ==========================================

def parse_filename_metadata(filename: str, fallback_idx: int) -> dict:
    """
    自動解析檔名中的實驗資訊：
    支援範例：C2-1_left_D3(48hr).tif, NF2_m_D1.png, CAF4_R_D3(48hr).jpg, C2-1_D0.tif
    """
    stem = os.path.splitext(filename)[0]
    work = stem

    # 1. 解析天數 / 時間點 (例如 D3(48hr), Day2, D0, 48hr)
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
        m_day = re.search(r"(?:^|[\s_\-\(\[])(?:day|d)[\s_-]*(\d+)(?:$|[\s_\-\)\]])", work, flags=re.IGNORECASE)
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

    # 2. 解析組別、週次與重複組 (例如 C2-1, c2-1, NF2, CAF2-1, Control2-1)
    group = "Unknown"
    week_num = 0
    rep_num = "1"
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
        rep_num = m_chip.group(3) if m_chip.group(3) else "1"
        chip_id = f"{short_grp}{week_num}-{rep_num}" if m_chip.group(3) else f"{short_grp}{week_num}"
        work = work[: m_chip.start()] + " " + work[m_chip.end() :]
    else:
        # 備用：僅偵測組別關鍵字
        if re.search(r"\bCAF\b", work, flags=re.IGNORECASE):
            group = "CAF"
            chip_id = "CAF"
        elif re.search(r"\bNF\b", work, flags=re.IGNORECASE):
            group = "NF"
            chip_id = "NF"
        elif re.search(r"\b(?:Control|C)\b", work, flags=re.IGNORECASE):
            group = "Control"
            chip_id = "C"

    # 3. 解析拍攝位置：左 (left/l)、中 (middle/m)、右 (right/r)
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

    week_label = f"Week {week_num}" if week_num > 0 else "Unassigned"
    series_key = f"{chip_id} | {position}"

    return {
        "Filename": filename,
        "Week": week_label,
        "Week_Num": week_num,
        "Group": group,
        "Chip_ID": chip_id,
        "Position": position,
        "Series_Key": series_key,
        "Day": day_num,
        "Time_Label": time_label,
    }


def load_image_rgb(uploaded_file) -> np.ndarray:
    """讀取 PNG/JPG/TIF (支援 8-bit 與 16-bit 顯微鏡影像) 並統一轉為 8-bit RGB"""
    file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if img is None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        return np.array(pil_img)

    if img.dtype == np.uint16:
        max_val = np.max(img)
        if max_val > 0:
            img = (img.astype(np.float32) / max_val * 255.0).astype(np.uint8)
        else:
            img = img.astype(np.uint8)

    if img.ndim == 2:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb


def detect_scale_bar(img_rgb: np.ndarray, region: str = "右下角", expected_um: float = 500.0):
    """自動偵測顯微鏡影像底部的白色水平比例尺，回傳 (像素寬度, um/px, 遮蔽框)"""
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
        um_per_px = expected_um / float(best_width)
        return best_width, um_per_px, best_bar
    return None, None, None


def get_structure_channel(img_rgb: np.ndarray, img_mode: str) -> np.ndarray:
    """提取用於微柱對齊的結構圖層"""
    if img_mode == "明視野 + 綠色螢光疊圖 (Merged)":
        struct = np.minimum(img_rgb[:, :, 0], img_rgb[:, :, 2])
    else:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
        struct = clahe.apply(gray)
    return struct


def align_image_to_reference(
    ref_rgb: np.ndarray,
    mov_rgb: np.ndarray,
    img_mode: str,
    align_mode: str = "平移 + 微幅旋轉 (Euclidean)",
):
    """以微柱結構將每日圖片對齊至該視野的 Day 0 基準圖"""
    h, w = ref_rgb.shape[:2]
    if mov_rgb.shape[:2] != (h, w):
        mov_rgb = cv2.resize(mov_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    ref_s = get_structure_channel(ref_rgb, img_mode).astype(np.float32)
    mov_s = get_structure_channel(mov_rgb, img_mode).astype(np.float32)

    mask_h = int(h * 0.85)
    ref_crop = ref_s[:mask_h, :]
    mov_crop = mov_s[:mask_h, :]

    ds = 2 if max(h, w) > 800 else 1
    ref_small = cv2.resize(ref_crop, (w // ds, mask_h // ds))
    mov_small = cv2.resize(mov_crop, (w // ds, mask_h // ds))

    win = cv2.createHanningWindow((ref_small.shape[1], ref_small.shape[0]), cv2.CV_32F)
    (shift_x, shift_y), _ = cv2.phaseCorrelate(mov_small * win, ref_small * win)

    warp_matrix = np.array(
        [[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32
    )

    method_used = "PhaseCorrelate"
    if align_mode == "平移 + 微幅旋轉 (Euclidean)":
        try:
            criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                80,
                1e-5,
            )
            _, warp_matrix = cv2.findTransformECC(
                ref_small,
                mov_small,
                warp_matrix,
                cv2.MOTION_EUCLIDEAN,
                criteria,
                None,
                5,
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


def extract_gfp_signal(img_rgb: np.ndarray, img_mode: str) -> np.ndarray:
    """提取純 GFP 綠色螢光訊號"""
    r = img_rgb[:, :, 0].astype(np.float32)
    g = img_rgb[:, :, 1].astype(np.float32)
    b = img_rgb[:, :, 2].astype(np.float32)
    if img_mode == "明視野 + 綠色螢光疊圖 (Merged)":
        gfp = np.clip(g - 0.5 * (r + b), 0, 255)
    else:
        gfp = g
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
    exclude_bottom_pct: float = 0.12,
):
    """分割螢光細胞並計算強度、個體面積、長軸、總遷移面積與遷移距離"""
    h, w = img_rgb.shape[:2]
    gfp = extract_gfp_signal(img_rgb, img_mode)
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
    if direction == "向下遷移 (上 → 下)":
        signed_dist_px = yy - baseline_pos
    elif direction == "向上遷移 (下 → 上)":
        signed_dist_px = baseline_pos - yy
    elif direction == "向右遷移 (左 → 右)":
        signed_dist_px = xx - baseline_pos
    else:
        signed_dist_px = baseline_pos - xx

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
        mean_int_corr = float(np.mean(cell_vals) - bg_intensity)
        ctcf = float(np.sum(np.maximum(cell_vals - bg_intensity, 0.0)))

        area_um2 = area_px * px_area_um2
        if len(cnt) >= 5:
            _, (d1, d2), _ = cv2.fitEllipse(cnt)
            major_axis_um = float(max(d1, d2) * um_per_px)
        else:
            _, _, bw, bh = cv2.boundingRect(cnt)
            major_axis_um = float(max(bw, bh) * um_per_px)

        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
        else:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx, cy = bx + bw / 2.0, by + bh / 2.0

        c_dist_px = float(signed_dist_px[int(np.clip(cy, 0, h - 1)), int(np.clip(cx, 0, w - 1))])
        c_dist_um = c_dist_px * um_per_px
        is_invading = c_dist_px > 0

        cell_dists_px = signed_dist_px[cell_mask > 0]
        leading_edge_um = float(np.max(cell_dists_px) * um_per_px)

        if is_invading:
            invading_cell_count += 1
            invading_centroid_dists.append(c_dist_um)
            cv2.drawContours(vis_img, [cnt], -1, (255, 60, 60), 2)
        else:
            cv2.drawContours(vis_img, [cnt], -1, (0, 220, 255), 1)

        single_cells.append(
            {
                "Cell_ID": idx + 1,
                "Area_um2": round(area_um2, 2),
                "Major_Axis_um": round(major_axis_um, 2),
                "Mean_Intensity_Corr": round(mean_int_corr, 2),
                "CTCF": round(ctcf, 1),
                "Centroid_Dist_um": round(c_dist_um, 2),
                "Leading_Edge_um": round(leading_edge_um, 2),
                "Invaded": is_invading,
            }
        )

    if direction in ["向下遷移 (上 → 下)", "向上遷移 (下 → 上)"]:
        cv2.line(vis_img, (0, baseline_pos), (w - 1, baseline_pos), (255, 255, 0), 3)
    else:
        cv2.line(vis_img, (baseline_pos, 0), (baseline_pos, h - 1), (255, 255, 0), 3)

    migrated_mask = (clean_cell_mask > 0) & migration_zone_mask
    migrated_px_count = int(np.sum(migrated_mask))
    total_mig_zone_px = int(np.sum(migration_zone_mask))

    total_migration_area_um2 = migrated_px_count * px_area_um2
    migration_area_fraction_pct = (
        (migrated_px_count / total_mig_zone_px * 100.0) if total_mig_zone_px > 0 else 0.0
    )

    if migrated_px_count > 0:
        mig_dists_um = signed_dist_px[migrated_mask] * um_per_px
        max_migration_dist_um = float(np.max(mig_dists_um))
        top5_migration_dist_um = float(np.percentile(mig_dists_um, 95))
        mean_pixel_mig_dist_um = float(np.mean(mig_dists_um))
    else:
        max_migration_dist_um = 0.0
        top5_migration_dist_um = 0.0
        mean_pixel_mig_dist_um = 0.0

    mean_cell_mig_dist_um = (
        float(np.mean(invading_centroid_dists)) if invading_centroid_dists else 0.0
    )

    if single_cells:
        df_c = pd.DataFrame(single_cells)
        total_cell_count = len(df_c)
        mean_cell_area = float(df_c["Area_um2"].mean())
        sd_cell_area = float(df_c["Area_um2"].std(ddof=0))
        mean_major_axis = float(df_c["Major_Axis_um"].mean())
        mean_fluo_int = float(df_c["Mean_Intensity_Corr"].mean())
        total_ctcf = float(df_c["CTCF"].sum())
    else:
        total_cell_count = 0
        mean_cell_area = 0.0
        sd_cell_area = 0.0
        mean_major_axis = 0.0
        mean_fluo_int = 0.0
        total_ctcf = 0.0

    summary = {
        "Used_Threshold": round(used_thresh, 1),
        "Background_Intensity": round(bg_intensity, 2),
        "Total_Cell_Count": total_cell_count,
        "Mean_Fluorescence_Intensity": round(mean_fluo_int, 2),
        "Total_Fluorescence_CTCF": round(total_ctcf, 1),
        "Mean_Cell_Area_um2": round(mean_cell_area, 2),
        "SD_Cell_Area_um2": round(sd_cell_area, 2),
        "Mean_Major_Axis_um": round(mean_major_axis, 2),
        "Invading_Cell_Count": invading_cell_count,
        "Total_Migration_Area_um2": round(total_migration_area_um2, 2),
        "Migration_Area_Fraction_pct": round(migration_area_fraction_pct, 3),
        "Mean_Migration_Distance_um": round(mean_cell_mig_dist_um, 2),
        "Mean_Pixel_Migration_Dist_um": round(mean_pixel_mig_dist_um, 2),
        "Leading_Edge_95pct_um": round(top5_migration_dist_um, 2),
        "Max_Migration_Distance_um": round(max_migration_dist_um, 2),
    }
    return summary, single_cells, vis_img


def make_alignment_overlay(ref_rgb: np.ndarray, aligned_rgb: np.ndarray, img_mode: str) -> np.ndarray:
    """產出對齊驗證圖：Day 0 為品紅色 (Magenta)，對齊後當日為青色 (Cyan)，完全重合處呈白色"""
    s1 = get_structure_channel(ref_rgb, img_mode)
    s2 = get_structure_channel(aligned_rgb, img_mode)
    overlay = np.zeros_like(ref_rgb)
    overlay[:, :, 0] = s1
    overlay[:, :, 2] = s1
    overlay[:, :, 1] = s2
    overlay[:, :, 2] = np.maximum(overlay[:, :, 2], s2)
    return overlay


# ==========================================
# Streamlit 網頁操作介面
# ==========================================

st.title("🔬 Chip Image Analysis")
st.caption("支援自動解析 C / NF / CAF、週次重複組、左/中/右視野與天數（如 D3(48hr)），進行微柱對齊與細胞遷移定量")

with st.sidebar:
    st.header("⚙️ 1. 影像與比例尺設定")
    img_mode = st.selectbox(
        "顯微影像類型",
        ["純綠色螢光圖 (Pure GFP)", "明視野 + 綠色螢光疊圖 (Merged)"],
        help="若照片有疊加明視野微柱，請選第二項，微柱對齊效果最佳。",
    )
    align_mode = st.selectbox(
        "微柱自動對齊模式",
        ["平移 + 微幅旋轉 (Euclidean)", "僅平移 (Translation)", "關閉自動對齊"],
    )
    scale_um = st.number_input("比例尺實際長度 (μm)", min_value=10.0, max_value=5000.0, value=500.0, step=50.0)
    scale_corner = st.selectbox("比例尺所在位置", ["右下角", "左下角", "底部全區"])
    manual_scale_px = st.number_input(
        "手動覆寫比例尺像素寬度 (填 0 代表自動偵測)",
        min_value=0,
        max_value=3000,
        value=0,
        step=1,
    )
    exclude_bottom_pct = st.slider("排除底部比例尺文字區比例 (%)", 0, 25, 12) / 100.0

    st.divider()
    st.header("🎯 2. 細胞分割與遷移設定")
    direction = st.selectbox(
        "癌細胞跨越微柱的遷移方向",
        ["向下遷移 (上 → 下)", "向上遷移 (下 → 上)", "向右遷移 (左 → 右)", "向左遷移 (右 → 左)"],
    )
    thresh_mode = st.radio("螢光閾值分割方式", ["手動閾值 (推薦統一各組標準)", "自動 Otsu 閾值"])
    manual_thresh = st.slider("手動螢光閾值 (0–255)", 5, 250, 35)
    min_area_um2 = st.number_input("最小有效細胞面積 (μm²，過濾雜訊)", min_value=1.0, max_value=5000.0, value=50.0, step=10.0)
    max_area_um2 = st.number_input("最大有效團塊面積 (μm²)", min_value=500.0, max_value=500000.0, value=100000.0, step=1000.0)

# ==========================================
# 步驟一：一次上傳所有照片並確認自動分類結果
# ==========================================
st.subheader("📂 步驟一：批量上傳實驗照片（自動解析組別、週次、左/中/右與天數）")
st.info(
    "💡 可直接全選多個資料夾或檔案一次拖曳上傳！系統會自動辨識檔名格式，例如：\n"
    "• `C2-1_left_D3(48hr).tif` → **Control 組 / Week 2 / C2-1 / Left / Day 3**\n"
    "• `NF2_m_D1.png` → **NF 組 / Week 2 / NF2 / Middle / Day 1**\n"
    "• `CAF4_r_D3(48hr).tif` → **CAF 組 / Week 4 / CAF4 / Right / Day 3**"
)

uploaded_files = st.file_uploader(
    "拖曳或選取所有顯微照片 (支援 PNG, JPG, TIF)",
    type=["png", "jpg", "jpeg", "tif", "tiff"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.warning("請先上傳顯微照片以開始自動分類與分析。")
    st.stop()

file_map = {f.name: f for f in uploaded_files}
parsed_rows = [parse_filename_metadata(f.name, idx) for idx, f in enumerate(uploaded_files)]
df_meta_raw = pd.DataFrame(parsed_rows)

st.markdown("**📋 自動分類結果確認表（若個別檔名有誤字，可直接在表格內雙擊修改）：**")
edited_meta = st.data_editor(
    df_meta_raw[["Filename", "Week", "Group", "Chip_ID", "Position", "Day", "Time_Label"]],
    column_config={
        "Filename": st.column_config.TextColumn("檔案名稱", disabled=True),
        "Week": st.column_config.TextColumn("週次 (Week)"),
        "Group": st.column_config.SelectboxColumn("實驗組別", options=["Control", "NF", "CAF", "Unknown"]),
        "Chip_ID": st.column_config.TextColumn("晶片/重複組編號 (如 C2-1)"),
        "Position": st.column_config.SelectboxColumn("拍攝視野", options=["Left", "Middle", "Right", "Single"]),
        "Day": st.column_config.NumberColumn("天數 (排序數值)", step=0.5),
        "Time_Label": st.column_config.TextColumn("時間點標籤"),
    },
    use_container_width=True,
    hide_index=True,
)

# 篩選要納入本次分析的週次（避免不小心把不同週次/不同膠濃度的實驗混在一起平均）
available_weeks = sorted(edited_meta["Week"].unique().tolist())
selected_weeks = st.multiselect(
    "選擇本次要分析與比較的週次 (Week)",
    options=available_weeks,
    default=available_weeks,
)

df_active = edited_meta[edited_meta["Week"].isin(selected_weeks)].copy()
if df_active.empty:
    st.warning("請至少勾選一個週次 (Week)。")
    st.stop()

# 建立獨立時間序列識別碼：同一顆晶片 + 同一個視野 (Left/Middle/Right) 才會互相對齊
df_active["Series_Key"] = df_active["Week"] + " | " + df_active["Chip_ID"] + " | " + df_active["Position"]
series_list = sorted(df_active["Series_Key"].unique().tolist())

# ==========================================
# 步驟二：確認比例尺與設定微柱邊界基準線
# ==========================================
st.subheader("📏 步驟二：確認比例尺與微柱邊界基準線 (Baseline)")

if "baselines_dict" not in st.session_state:
    st.session_state["baselines_dict"] = {}

selected_series = st.selectbox(
    "選擇要預覽與設定微柱基準線的「晶片視野序列」（每個獨立視野皆會自動對齊至該視野的 Day 0）",
    options=series_list,
)

series_df = df_active[df_active["Series_Key"] == selected_series].sort_values("Day")
ref_filename = series_df.iloc[0]["Filename"]
ref_img = load_image_rgb(file_map[ref_filename])
h, w = ref_img.shape[:2]

# 比例尺偵測
if manual_scale_px > 0:
    bar_w = manual_scale_px
    um_per_px = scale_um / float(bar_w)
    bar_box = None
    st.success(f"使用手動比例尺：{bar_w} px = {scale_um} μm（解析度：**{um_per_px:.4f} μm/px**）")
else:
    bar_w, um_per_px, bar_box = detect_scale_bar(ref_img, scale_corner, scale_um)
    if um_per_px is None:
        um_per_px = 1.0
        st.error("⚠️ 未自動偵測到純白色比例尺！請於左側欄「手動覆寫比例尺像素寬度」，否則目前暫以 1.0 μm/px 計算。")
    else:
        st.success(f"自動偵測比例尺成功：{bar_w} px = {scale_um} μm（解析度：**{um_per_px:.4f} μm/px**）")

max_axis = h - 1 if "下" in direction or "上" in direction else w - 1
default_base = st.session_state["baselines_dict"].get(selected_series, max_axis // 2)
default_base = min(default_base, max_axis)

b_col1, b_col2 = st.columns([3, 1])
with b_col1:
    curr_baseline = st.slider(
        f"拖動以對齊【{selected_series}】首日 ({ref_filename}) 的微柱邊界線 (pixel)",
        min_value=0,
        max_value=max_axis,
        value=default_base,
    )
    st.session_state["baselines_dict"][selected_series] = curr_baseline

with b_col2:
    st.write("")
    st.write("")
    if st.button("📌 套用此基準線至全部視野", use_container_width=True):
        for s_key in series_list:
            st.session_state["baselines_dict"][s_key] = curr_baseline
        st.toast(f"已將基準線 ({curr_baseline} px) 套用至全部 {len(series_list)} 個視野！")

preview = ref_img.copy()
if bar_box is not None:
    bx, by, bw, bh = bar_box
    cv2.rectangle(preview, (bx - 3, by - 3), (bx + bw + 3, by + bh + 3), (255, 0, 255), 3)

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
    exclude_bottom_pct,
)

c1, c2 = st.columns(2)
with c1:
    if "下" in direction or "上" in direction:
        cv2.line(preview, (0, curr_baseline), (w - 1, curr_baseline), (255, 255, 0), 3)
    else:
        cv2.line(preview, (curr_baseline, 0), (curr_baseline, h - 1), (255, 255, 0), 3)
    st.image(preview, caption=f"基準圖：{ref_filename}（黃線=微柱邊界、紫框=偵測比例尺）", use_container_width=True)
with c2:
    st.image(seg_preview, caption="即時細胞分割預覽（青框=未跨界、紅框=跨界遷移細胞）", use_container_width=True)

# ==========================================
# 步驟三：執行全組別自動對齊與批次量化
# ==========================================
st.divider()
if st.button("🚀 開始執行全自動微柱對齊與量化分析", type="primary", use_container_width=True):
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

        s_baseline = st.session_state["baselines_dict"].get(s_key, ref_max_axis // 2)
        s_baseline = min(s_baseline, ref_max_axis)

        day0_area = None
        day0_major = None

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
                exclude_bottom_pct,
            )

            if idx == 0:
                day0_area = summary["Mean_Cell_Area_um2"]
                day0_major = summary["Mean_Major_Axis_um"]

            area_exp_pct = (
                ((summary["Mean_Cell_Area_um2"] - day0_area) / day0_area * 100.0)
                if day0_area and day0_area > 0
                else 0.0
            )
            major_exp_pct = (
                ((summary["Mean_Major_Axis_um"] - day0_major) / day0_major * 100.0)
                if day0_major and day0_major > 0
                else 0.0
            )

            out_row = {
                "Week": row_meta["Week"],
                "Group": row_meta["Group"],
                "Chip_ID": row_meta["Chip_ID"],
                "Position": row_meta["Position"],
                "Day": row_meta["Day"],
                "Time_Label": row_meta["Time_Label"],
                "Filename": fname,
                "um_per_px": round(s_um_per_px, 4),
                "Align_Method": method,
                "Shift_X_px": round(dx, 2),
                "Shift_Y_px": round(dy, 2),
                "Rotation_deg": round(angle_deg, 3),
                "Area_Expansion_Rate_pct": round(area_exp_pct, 2),
                "Major_Axis_Change_Rate_pct": round(major_exp_pct, 2),
            }
            out_row.update(summary)
            all_detail_rows.append(out_row)

            for c_item in single_cells:
                c_item["Week"] = row_meta["Week"]
                c_item["Group"] = row_meta["Group"]
                c_item["Chip_ID"] = row_meta["Chip_ID"]
                c_item["Position"] = row_meta["Position"]
                c_item["Day"] = row_meta["Day"]
                c_item["Time_Label"] = row_meta["Time_Label"]
                c_item["Filename"] = fname
                all_cell_rows.append(c_item)

            overlay_img = make_alignment_overlay(ref_rgb, aligned_rgb, img_mode)
            visual_records[s_key].append(
                (row_meta["Time_Label"], fname, overlay_img, vis_img, dx, dy, angle_deg)
            )

            done_cnt += 1
            progress_bar.progress(done_cnt / total_imgs)

    df_detail = pd.DataFrame(all_detail_rows)
    df_cells = pd.DataFrame(all_cell_rows)

    # 自動整併同一 Week + Group + Day 下的不同重複組與 Left/Middle/Right 視野，計算 Mean 與 SD
    agg_cols = [
        "Mean_Fluorescence_Intensity",
        "Total_Fluorescence_CTCF",
        "Mean_Cell_Area_um2",
        "Mean_Major_Axis_um",
        "Area_Expansion_Rate_pct",
        "Major_Axis_Change_Rate_pct",
        "Invading_Cell_Count",
        "Total_Migration_Area_um2",
        "Migration_Area_Fraction_pct",
        "Mean_Migration_Distance_um",
        "Max_Migration_Distance_um",
    ]
    df_grouped = (
        df_detail.groupby(["Week", "Group", "Day"], as_index=False)
        .agg(
            Image_Count=("Filename", "count"),
            **{f"{col}_Mean": (col, "mean") for col in agg_cols},
            **{f"{col}_SD": (col, "std") for col in agg_cols},
        )
        .fillna(0.0)
    )

    st.success("✅ 全部分析完成！已整併重複組與左/中/右視野統計數據。")

    # ==========================================
    # 1. 量化數據總表與匯出
    # ==========================================
    st.subheader("📊 1. 量化數據報表（供 Excel 與 GraphPad Prism 使用）")
    tab_t1, tab_t2 = st.tabs(["組別統計彙總表 (Mean ± SD)", "單張影像完整明細表 (含左/中/右與重複組)"])

    with tab_t1:
        st.caption("已自動將同週次、同組別、同天數下的不同重複組（如 C2-1, C2-2）及左/中/右視野合併計算平均值與標準差。")
        st.dataframe(df_grouped, use_container_width=True)

    with tab_t2:
        st.dataframe(df_detail, use_container_width=True)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "⬇️ 下載組別統計彙總 (Group_Mean_SD.csv)",
            data=df_grouped.to_csv(index=False).encode("utf-8-sig"),
            file_name="Chip_Analysis_Group_Summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "⬇️ 下載每張影像明細 (All_Images_Detail.csv)",
            data=df_detail.to_csv(index=False).encode("utf-8-sig"),
            file_name="Chip_Analysis_All_Images.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            "⬇️ 下載單細胞原始數據 (Single_Cells.csv)",
            data=df_cells.to_csv(index=False).encode("utf-8-sig"),
            file_name="Chip_Analysis_Single_Cells.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # ==========================================
    # 2. 自動繪製 4 合 1 論文規格定量趨勢圖 (含 Mean ± SD Error Bars)
    # ==========================================
    st.subheader("📈 2. 自動生成量化趨勢圖（Mean ± SD, 300 DPI）")
    metrics_to_plot = [
        ("Mean_Fluorescence_Intensity", "Mean Fluorescence Intensity (a.u.)", "Fluorescence Intensity"),
        ("Mean_Cell_Area_um2", "Individual Cell Area (μm²)", "Individual Cell Area"),
        ("Total_Migration_Area_um2", "Total Migration Area (μm²)", "Total Migration Area"),
        ("Max_Migration_Distance_um", "Max Migration Distance (μm)", "Max Migration Distance"),
    ]
    colors = {"Control": "#4C72B0", "NF": "#DD8452", "CAF": "#C44E52", "Unknown": "#7F7F7F"}
    markers = {"Control": "o", "NF": "s", "CAF": "^", "Unknown": "d"}

    for wk_name, wk_df in df_grouped.groupby("Week"):
        st.markdown(f"#### 📅 {wk_name}")
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=300)
        axes = axes.flatten()

        for ax, (col_base, ylabel, title) in zip(axes, metrics_to_plot):
            for g_name in ["Control", "NF", "CAF", "Unknown"]:
                g_df = wk_df[wk_df["Group"] == g_name].sort_values("Day")
                if g_df.empty:
                    continue
                ax.errorbar(
                    g_df["Day"],
                    g_df[f"{col_base}_Mean"],
                    yerr=g_df[f"{col_base}_SD"],
                    label=g_name,
                    color=colors.get(g_name, "#333333"),
                    marker=markers.get(g_name, "o"),
                    linewidth=2.2,
                    markersize=7,
                    capsize=4,
                )
            ax.set_title(f"{title} ({wk_name})", fontsize=13, fontweight="bold")
            ax.set_xlabel("Time (Day)", fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(alpha=0.25, linestyle="--")
            ax.legend(frameon=False)

        plt.tight_layout()
        st.pyplot(fig)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
        st.download_button(
            f"⬇️ 下載 {wk_name} 高解析度圖表 (300 DPI PNG)",
            data=buf.getvalue(),
            file_name=f"Chip_Analysis_{wk_name.replace(' ', '_')}_Charts.png",
            mime="image/png",
            key=f"dl_fig_{wk_name}",
        )

    # ==========================================
    # 3. 逐視野微柱對齊與細胞分割視覺驗證
    # ==========================================
    st.subheader("🔍 3. 各視野微柱對齊與細胞偵測視覺驗證")
    st.caption("左圖：品紅 (首日基準) vs 青色 (當日)，微柱重合呈白色代表對齊準確。右圖：黃線為微柱基準線，紅框為跨介面遷移細胞。")

    inspect_series = st.selectbox("選擇要檢視對齊結果的晶片視野", options=series_list, key="vis_select")
    for t_label, fname, overlay_img, vis_img, dx, dy, ang in visual_records[inspect_series]:
        st.markdown(f"**{t_label} — `{fname}`** （校正偏移：`dx={dx:.1f} px`, `dy={dy:.1f} px`, `旋轉={ang:.2f}°`）")
        vc1, vc2 = st.columns(2)
        with vc1:
            st.image(overlay_img, caption="微柱對齊疊合驗證 (品紅=首日, 青=當日)", use_container_width=True)
        with vc2:
            st.image(vis_img, caption="細胞輪廓與遷移距離判讀結果", use_container_width=True)
