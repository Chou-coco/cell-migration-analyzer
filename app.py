import io
import re
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="3D 微流體細胞遷移與螢光自動分析平台",
    layout="wide",
)

# ==========================================
# 核心影像處理函式
# ==========================================

def load_image_rgb(uploaded_file) -> np.ndarray:
    """讀取 PNG/JPG/TIF (支援 8-bit 與 16-bit 顯微鏡影像) 並統一轉為 8-bit RGB"""
    file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    if img is None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        return np.array(pil_img)

    # 16-bit 影像線性壓縮至 8-bit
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


def extract_day_number(filename: str, fallback_idx: int) -> float:
    """從檔名自動解析天數或小時數（例如 Day0, D1, 24h），供自動排序用"""
    name = filename.lower()
    m_day = re.search(r"(?:day|d)[\s_-]*(\d+)", name)
    if m_day:
        return float(m_day.group(1))
    m_hr = re.search(r"(\d+)\s*(?:hr|h)\b", name)
    if m_hr:
        return float(m_hr.group(1)) / 24.0
    nums = re.findall(r"\d+", name)
    if nums:
        return float(nums[-1])
    return float(fallback_idx)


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
    # 比例尺通常為純白色 (R, G, B 皆高)
    white_mask = (
        (roi[:, :, 0] > 230) & (roi[:, :, 1] > 230) & (roi[:, :, 2] > 230)
    ).astype(np.uint8) * 255

    # 水平連接微小斷點
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_bar = None
    best_width = 0

    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect_ratio = bw / max(bh, 1)
        # 篩選細長水平線段（寬度至少 25 px、高度不超過 30 px、長寬比 >= 4）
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
        # 取 R 與 B 通道最小值可濾除綠色 GFP 細胞，只留下靜止的微柱與流道邊界
        struct = np.minimum(img_rgb[:, :, 0], img_rgb[:, :, 2])
    else:
        # 純螢光影像：轉灰階並使用 CLAHE 強化微柱暗影/微弱自發螢光輪廓
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
        struct = clahe.apply(gray)
    return struct


def align_image_to_reference(
    ref_rgb: np.ndarray,
    mov_rgb: np.ndarray,
    img_mode: str,
    align_mode: str = "平移 + 微幅旋轉 (Euclidean)",
    scale_bar_box=None,
):
    """以微柱結構將每日圖片對齊至 Day 0 基準圖"""
    h, w = ref_rgb.shape[:2]
    if mov_rgb.shape[:2] != (h, w):
        mov_rgb = cv2.resize(mov_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    ref_s = get_structure_channel(ref_rgb, img_mode).astype(np.float32)
    mov_s = get_structure_channel(mov_rgb, img_mode).astype(np.float32)

    # 排除底部比例尺區域，避免對齊演算法被固定不動的比例尺拉偏
    mask_h = int(h * 0.85)
    ref_crop = ref_s[:mask_h, :]
    mov_crop = mov_s[:mask_h, :]

    # 降採樣加速對齊運算
    ds = 2 if max(h, w) > 800 else 1
    ref_small = cv2.resize(ref_crop, (w // ds, mask_h // ds))
    mov_small = cv2.resize(mov_crop, (w // ds, mask_h // ds))

    # 先用相位相關估計初始平移量 (避免大偏移時 ECC 不收斂)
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
            # 若影像訊號太弱無法收斂，自動退回相位相關平移結果
            method_used = "PhaseCorrelate (Fallback)"

    # 將平移量還原回原始解析度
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
        # 扣除灰階明視野背景（明視野中 R≈G≈B，綠色螢光則 G >> R, B）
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

    # 建立有效分析遮罩（排除底部比例尺與文字區域）
    valid_roi = np.ones((h, w), dtype=np.uint8)
    if exclude_bottom_pct > 0:
        valid_roi[int(h * (1.0 - exclude_bottom_pct)) :, :] = 0

    # 估計背景螢光強度（取有效區域第 20 百分位數，穩健不受細胞比例影響）
    valid_pixels = gfp[valid_roi > 0]
    bg_intensity = float(np.percentile(valid_pixels, 20)) if valid_pixels.size > 0 else 0.0

    # 閾值分割
    masked_u8 = gfp_u8 * valid_roi
    if thresh_mode == "自動 Otsu 閾值":
        nonzero = masked_u8[valid_roi > 0]
        otsu_val, _ = cv2.threshold(nonzero, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        used_thresh = max(float(otsu_val), 10.0)
        binary = (masked_u8 >= used_thresh).astype(np.uint8) * 255
    else:
        used_thresh = float(manual_thresh)
        binary = (masked_u8 >= used_thresh).astype(np.uint8) * 255

    # 形態學去雜訊
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # 建立遷移區距離圖 (每個像素距離微柱基準線的垂直距離，正值代表已跨越基準線)
    yy, xx = np.mgrid[0:h, 0:w]
    if direction == "向下遷移 (上 → 下)":
        signed_dist_px = yy - baseline_pos
    elif direction == "向上遷移 (下 → 上)":
        signed_dist_px = baseline_pos - yy
    elif direction == "向右遷移 (左 → 右)":
        signed_dist_px = xx - baseline_pos
    else:  # 向左遷移 (右 → 左)
        signed_dist_px = baseline_pos - xx

    migration_zone_mask = (signed_dist_px > 0) & (valid_roi > 0)

    # 尋找個別細胞輪廓並過濾面積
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

        # 繪製單顆細胞遮罩
        cell_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cell_mask, [cnt], -1, 255, -1)
        clean_cell_mask = cv2.bitwise_or(clean_cell_mask, cell_mask)

        # 螢光強度計算 (背景扣減後)
        cell_vals = gfp[cell_mask > 0]
        mean_int_corr = float(np.mean(cell_vals) - bg_intensity)
        ctcf = float(np.sum(np.maximum(cell_vals - bg_intensity, 0.0)))

        # 面積與長軸長度 (Major Axis Length)
        area_um2 = area_px * px_area_um2
        if len(cnt) >= 5:
            _, (d1, d2), _ = cv2.fitEllipse(cnt)
            major_axis_um = float(max(d1, d2) * um_per_px)
        else:
            _, _, bw, bh = cv2.boundingRect(cnt)
            major_axis_um = float(max(bw, bh) * um_per_px)

        # 質心座標與跨介面判斷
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

        # 細胞最前緣 (Leading edge) 距離
        cell_dists_px = signed_dist_px[cell_mask > 0]
        leading_edge_um = float(np.max(cell_dists_px) * um_per_px)

        if is_invading:
            invading_cell_count += 1
            invading_centroid_dists.append(c_dist_um)
            cv2.drawContours(vis_img, [cnt], -1, (255, 60, 60), 2)  # 跨介面侵襲細胞：紅框
        else:
            cv2.drawContours(vis_img, [cnt], -1, (0, 220, 255), 1)  # 未跨介面細胞：青框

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

    # 繪製微柱基準線 (黃色)
    if direction in ["向下遷移 (上 → 下)", "向上遷移 (下 → 上)"]:
        cv2.line(vis_img, (0, baseline_pos), (w - 1, baseline_pos), (255, 255, 0), 3)
    else:
        cv2.line(vis_img, (baseline_pos, 0), (baseline_pos, h - 1), (255, 255, 0), 3)

    # 遷移區總體定量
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

    # 全圖細胞彙總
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
    overlay[:, :, 0] = s1  # Red -> Day 0
    overlay[:, :, 2] = s1  # Blue -> Day 0 (Magenta)
    overlay[:, :, 1] = s2  # Green -> Day t
    overlay[:, :, 2] = np.maximum(overlay[:, :, 2], s2)  # Blue -> Day t (Cyan)
    return overlay


# ==========================================
# Streamlit 網頁操作介面
# ==========================================

st.title("🔬 3D 微流體晶片細胞遷移與螢光自動分析平台")
st.caption("支援微柱自動對齊、比例尺尺度校正、螢光強度、個體形態（面積/長軸）、跨介面遷移面積與距離批量量化")

with st.sidebar:
    st.header("⚙️ 1. 影像與比例尺設定")
    img_mode = st.selectbox(
        "顯微影像類型",
        ["純綠色螢光圖 (Pure GFP)", "明視野 + 綠色螢光疊圖 (Merged)"],
        help="若你的照片有疊加明視野微柱，請選第二項，對齊與去背景效果最佳。",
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
# 上傳各組每日照片
# ==========================================
st.subheader("📂 步驟一：上傳各實驗組別的每日縮時照片")
st.info("💡 檔名建議包含天數（例如 `Control_Day0.tif`, `CAF_Day1.png`），系統會自動依天數排序並以各組第一張（Day 0）作為微柱對齊基準。")

col_g1, col_g2, col_g3 = st.columns(3)
with col_g1:
    files_ctrl = st.file_uploader("上傳 Control 組照片 (多選)", type=["png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=True, key="ctrl")
with col_g2:
    files_nf = st.file_uploader("上傳 NF 組照片 (多選)", type=["png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=True, key="nf")
with col_g3:
    files_caf = st.file_uploader("上傳 CAF 組照片 (多選)", type=["png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=True, key="caf")

groups_input = {}
if files_ctrl:
    groups_input["Control"] = sorted(files_ctrl, key=lambda f: extract_day_number(f.name, 0))
if files_nf:
    groups_input["NF"] = sorted(files_nf, key=lambda f: extract_day_number(f.name, 0))
if files_caf:
    groups_input["CAF"] = sorted(files_caf, key=lambda f: extract_day_number(f.name, 0))

if not groups_input:
    st.warning("請先於上方上傳至少一組顯微照片以啟動設定與分析。")
    st.stop()

# ==========================================
# 步驟二：確認比例尺與設定各組微柱基準線
# ==========================================
st.subheader("📏 步驟二：確認比例尺與各組微柱邊界基準線 (Baseline)")

group_baselines = {}
group_um_per_px = {}

tabs_setup = st.tabs([f"{g} 組基準設定" for g in groups_input.keys()])
for tab, (g_name, f_list) in zip(tabs_setup, groups_input.items()):
    with tab:
        ref_img = load_image_rgb(f_list[0])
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
        group_um_per_px[g_name] = um_per_px

        # 調整微柱基準線位置
        max_axis = h - 1 if "下" in direction or "上" in direction else w - 1
        baseline = st.slider(
            f"拖動以對齊【{g_name} 組】Day 0 的微柱邊界線 (pixel 座標)",
            min_value=0,
            max_value=max_axis,
            value=max_axis // 2,
            key=f"base_{g_name}",
        )
        group_baselines[g_name] = baseline

        # 即時預覽 Day 0 基準線、比例尺框與目前閾值分割效果
        preview = ref_img.copy()
        if bar_box is not None:
            bx, by, bw, bh = bar_box
            cv2.rectangle(preview, (bx - 3, by - 3), (bx + bw + 3, by + bh + 3), (255, 0, 255), 3)

        _, _, seg_preview = analyze_single_image(
            ref_img,
            img_mode,
            um_per_px,
            baseline,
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
                cv2.line(preview, (0, baseline), (w - 1, baseline), (255, 255, 0), 3)
            else:
                cv2.line(preview, (baseline, 0), (baseline, h - 1), (255, 255, 0), 3)
            st.image(preview, caption=f"{g_name} Day 0 原圖（黃線=微柱邊界、紫框=偵測到的比例尺）", use_container_width=True)
        with c2:
            st.image(seg_preview, caption=f"{g_name} Day 0 即時分割預覽（青框=未跨界細胞、紅框=跨界遷移細胞）", use_container_width=True)

# ==========================================
# 步驟三：執行全組別自動對齊與批次量化
# ==========================================
st.divider()
if st.button("🚀 開始執行全組別自動對齊與定量分析", type="primary", use_container_width=True):
    all_summary_rows = []
    all_cell_rows = []
    visual_records = {}

    progress_bar = st.progress(0)
    total_imgs = sum(len(fl) for fl in groups_input.values())
    done_cnt = 0

    for g_name, f_list in groups_input.items():
        ref_rgb = load_image_rgb(f_list[0])
        um_per_px = group_um_per_px[g_name]
        baseline = group_baselines[g_name]
        visual_records[g_name] = []

        day0_area = None
        day0_major = None

        for idx, up_file in enumerate(f_list):
            day_val = extract_day_number(up_file.name, idx)
            curr_rgb = load_image_rgb(up_file)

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
                um_per_px,
                baseline,
                direction,
                thresh_mode,
                manual_thresh,
                min_area_um2,
                max_area_um2,
                exclude_bottom_pct,
            )

            # 計算相對於首日 (Day 0) 的面積擴張率與相對長軸變化率 (%)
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

            row = {
                "Group": g_name,
                "Day": day_val,
                "Filename": up_file.name,
                "um_per_px": round(um_per_px, 4),
                "Align_Method": method,
                "Shift_X_px": round(dx, 2),
                "Shift_Y_px": round(dy, 2),
                "Rotation_deg": round(angle_deg, 3),
                "Area_Expansion_Rate_pct": round(area_exp_pct, 2),
                "Major_Axis_Change_Rate_pct": round(major_exp_pct, 2),
            }
            row.update(summary)
            all_summary_rows.append(row)

            for c_item in single_cells:
                c_item["Group"] = g_name
                c_item["Day"] = day_val
                c_item["Filename"] = up_file.name
                all_cell_rows.append(c_item)

            overlay_img = make_alignment_overlay(ref_rgb, aligned_rgb, img_mode)
            visual_records[g_name].append((day_val, up_file.name, overlay_img, vis_img, dx, dy, angle_deg))

            done_cnt += 1
            progress_bar.progress(done_cnt / total_imgs)

    df_summary = pd.DataFrame(all_summary_rows)
    df_cells = pd.DataFrame(all_cell_rows)

    st.success("✅ 全部分析完成！以下為量化數據表、論文等級趨勢圖與視覺驗證。")

    # ==========================================
    # 1. 數據表格與 CSV 下載 (供 GraphPad Prism 使用)
    # ==========================================
    st.subheader("📊 1. 量化數據總表（可直接匯入 Excel / GraphPad Prism）")
    st.dataframe(df_summary, use_container_width=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ 下載每日組別彙總表 (summary_results.csv)",
            data=df_summary.to_csv(index=False).encode("utf-8-sig"),
            file_name="microfluidic_summary_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "⬇️ 下載單一細胞完整原始數據 (single_cell_data.csv)",
            data=df_cells.to_csv(index=False).encode("utf-8-sig"),
            file_name="microfluidic_single_cell_data.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # ==========================================
    # 2. 自動繪製 4 合 1 論文規格定量圖表 (300 DPI)
    # ==========================================
    st.subheader("📈 2. 自動生成量化趨勢圖（300 DPI）")
    metrics_to_plot = [
        ("Mean_Fluorescence_Intensity", "Mean Fluorescence Intensity (a.u.)", "Fluorescence Intensity"),
        ("Mean_Cell_Area_um2", "Mean Individual Cell Area (μm²)", "Individual Cell Area"),
        ("Total_Migration_Area_um2", "Total Migration Area (μm²)", "Total Migration Area"),
        ("Max_Migration_Distance_um", "Max Migration Distance (μm)", "Max Migration Distance"),
    ]
    colors = {"Control": "#4C72B0", "NF": "#DD8452", "CAF": "#C44E52"}
    markers = {"Control": "o", "NF": "s", "CAF": "^"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=300)
    axes = axes.flatten()

    for ax, (col_name, ylabel, title) in zip(axes, metrics_to_plot):
        for g_name, g_df in df_summary.groupby("Group"):
            g_df = g_df.sort_values("Day")
            ax.plot(
                g_df["Day"],
                g_df[col_name],
                label=g_name,
                color=colors.get(g_name, "#333333"),
                marker=markers.get(g_name, "o"),
                linewidth=2.2,
                markersize=7,
            )
        ax.set_title(title, fontsize=13, fontweight="bold")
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
        "⬇️ 下載高解析度圖表 (300 DPI PNG)",
        data=buf.getvalue(),
        file_name="microfluidic_quantification_charts.png",
        mime="image/png",
    )

    # ==========================================
    # 3. 逐日微柱對齊與細胞分割視覺驗證
    # ==========================================
    st.subheader("🔍 3. 微柱對齊與細胞偵測視覺驗證")
    st.caption("左圖：品紅 (Day 0) vs 青色 (當日)，微柱邊界重合呈白色代表對齊準確。右圖：黃線為微柱基準線，紅框為跨介面遷移細胞。")
    vis_tabs = st.tabs([f"{g} 組驗證圖" for g in visual_records.keys()])
    for v_tab, (g_name, records) in zip(vis_tabs, visual_records.items()):
        with v_tab:
            for day_val, fname, overlay_img, vis_img, dx, dy, ang in records:
                st.markdown(f"**Day {day_val:g} — `{fname}`** （校正偏移：`dx={dx:.1f} px`, `dy={dy:.1f} px`, `旋轉={ang:.2f}°`）")
                vc1, vc2 = st.columns(2)
                with vc1:
                    st.image(overlay_img, caption="微柱對齊疊合驗證 (品紅=Day0, 青=當日)", use_container_width=True)
                with vc2:
                    st.image(vis_img, caption="細胞輪廓與遷移距離判讀結果", use_container_width=True)
