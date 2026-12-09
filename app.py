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
    initial_sidebar_state="expanded",
)

# 精簡頂部留白與卡片間距，讓單頁可容納更多核心資訊
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
        padding-left: 1.8rem;
        padding-right: 1.8rem;
    }
    h1 { font-size: 1.75rem !important; margin-bottom: 0.2rem !important; }
    h2 { font-size: 1.25rem !important; margin-top: 0.4rem !important; }
    h3 { font-size: 1.05rem !important; margin-top: 0.3rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 1. 檔名解析與影像前處理函式
# ==========================================

def parse_filename_metadata(filename: str, fallback_idx: int) -> dict:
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

    week_label = f"Week {week_num}" if week_num > 0 else "Unassigned"
    return {
        "Filename": filename,
        "Week": week_label,
        "Group": group,
        "Chip_ID": chip_id,
        "Position": position,
        "Day": day_num,
        "Time_Label": time_label,
    }


def load_image_rgb(uploaded_file) -> np.ndarray:
    """讀取 PNG/JPG/TIF (支援 8-bit 與 16-bit 顯微影像) 並統一轉為 8-bit RGB"""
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
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def detect_scale_bar(img_rgb: np.ndarray, region: str = "右下角", expected_um: float = 500.0):
    """自動偵測影像底部的白色水平比例尺"""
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
    """提取用於微柱對齊的靜止結構圖層"""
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
    """以微柱結構將每日圖片剛體對齊至該視野的首日基準圖"""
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
    """提取純 GFP 訊號並可選配偽平場光照不均校正 (Pseudo Flat-Field Correction)"""
    r = img_rgb[:, :, 0].astype(np.float32)
    g = img_rgb[:, :, 1].astype(np.float32)
    b = img_rgb[:, :, 2].astype(np.float32)

    if img_mode == "明視野 + 綠色螢光疊圖 (Merged)":
        gfp = np.clip(g - 0.5 * (r + b), 0, 255)
    else:
        gfp = g

    if flat_field_correction:
        # 降採樣 4 倍快速估計低頻光照曲面（消除暗角 Vignetting 且維持運算速度）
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


# ==========================================
# 2. 單張影像定量分析 (基礎 + 進階形態/空間指標)
# ==========================================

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
    """分割細胞並定量螢光、EMT 形態、趨化夾角、團塊比例、深度分區與質心位置"""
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

        # 螢光強度與 CTCF (背景扣減後)
        cell_vals = gfp[cell_mask > 0]
        corr_vals = np.maximum(cell_vals - bg_intensity, 0.0)
        mean_int_corr = float(np.mean(corr_vals))
        ctcf = float(np.sum(corr_vals))

        # 基礎幾何與 EMT 形態因子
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

        # 利用影像力矩計算主軸與遷移軸之趨化夾角 (0度=完全對準遷移方向, 90度=垂直)
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            theta_rad = 0.5 * np.arctan2(2.0 * M["mu11"], M["mu20"] - M["mu02"])
            angle_x_deg = abs(float(np.degrees(theta_rad)))  # 0 to 90 deg from X-axis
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
            color_draw = (255, 140, 0) if is_cluster else (255, 50, 50)  # 橘框=侵襲團塊, 紅框=單細胞侵襲
            cv2.drawContours(vis_img, [cnt], -1, color_draw, 2)
        else:
            cv2.drawContours(vis_img, [cnt], -1, (0, 210, 255), 1)  # 青框=未跨界細胞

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

    # 在預覽圖繪製微柱基準線 (黃線) 與 +100 um / +200 um 侵襲深度參考線 (淡綠線)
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

    # 遷移區空間分布定量
    migrated_mask = (clean_cell_mask > 0) & migration_zone_mask
    migrated_px_count = int(np.sum(migrated_mask))
    total_mig_zone_px = int(np.sum(migration_zone_mask))

    total_migration_area_um2 = migrated_px_count * px_area_um2
    migration_area_fraction_pct = (
        (migrated_px_count / total_mig_zone_px * 100.0) if total_mig_zone_px > 0 else 0.0
    )

    # 侵襲深度三區間面積 (0-100 um, 100-200 um, >200 um)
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

    # 螢光強度加權質心位置 (Intensity-weighted Center of Mass)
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
    """產出對齊驗證圖：首日為品紅色，當日為青色，微柱完全重合處呈白色"""
    s1 = get_structure_channel(ref_rgb, img_mode)
    s2 = get_structure_channel(aligned_rgb, img_mode)
    overlay = np.zeros_like(ref_rgb)
    overlay[:, :, 0] = s1
    overlay[:, :, 2] = s1
    overlay[:, :, 1] = s2
    overlay[:, :, 2] = np.maximum(overlay[:, :, 2], s2)
    return overlay


# ==========================================
# 3. 論文圖表繪製函式 (300 DPI, 疊加獨立數據點)
# ==========================================

GROUP_COLORS = {"Control": "#4C72B0", "NF": "#DD8452", "CAF": "#C44E52", "Unknown": "#7F7F7F"}
GROUP_MARKERS = {"Control": "o", "NF": "s", "CAF": "^", "Unknown": "d"}


def plot_trend_grid(df_grouped: pd.DataFrame, df_detail: pd.DataFrame, week_name: str, metrics: list):
    """繪製 2x2 趨勢折線圖 (Mean +/- SD) 並半透明疊加各視野原始數據點"""
    wk_g = df_grouped[df_grouped["Week"] == week_name]
    wk_d = df_detail[df_detail["Week"] == week_name]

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

            # 疊加單一視野散點 (遵循 PLoS Biology 小樣本透明呈現規範)
            jitter = rng.uniform(-0.08, 0.08, size=len(d_df))
            ax.scatter(
                d_df["Day"] + jitter,
                d_df[col_base],
                color=color,
                alpha=0.35,
                s=22,
                edgecolors="none",
            )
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
    """繪製終點天數之侵襲深度分區堆疊長條圖 (0-100, 100-200, >200 um)"""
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
    ax.set_title(f"Spatial Invasion Depth Profile at Day {max_day:g} ({week_name})", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=9.5)
    plt.tight_layout()
    return fig


def plot_endpoint_scatter(df_detail: pd.DataFrame, week_name: str, metric_col: str, ylabel: str):
    """繪製終點天數之單點分布圖 (Univariate Scatter Plot + Mean/SD 橫線)"""
    wk_d = df_detail[df_detail["Week"] == week_name]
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
    ax.set_title(f"{ylabel} Distribution at Day {max_day:g} ({week_name})", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    plt.tight_layout()
    return fig


# ==========================================
# 4. 頁面標題與左側參數欄
# ==========================================

st.title("Chip Image Analysis")
st.caption("3D 微流體晶片細胞遷移、EMT 形態與螢光自動化定量平台")

with st.sidebar:
    st.subheader("1. 影像與光照校正")
    img_mode = st.selectbox(
        "影像類型",
        ["純綠色螢光圖 (Pure GFP)", "明視野 + 綠色螢光疊圖 (Merged)"],
    )
    flat_field_correction = st.checkbox(
        "啟用光照不均校正 (Pseudo Flat-Field)",
        value=True,
        help="扣除顯微鏡暗角與膠原背景起伏，保留定量線性比例。",
    )
    bg_radius_px = st.slider(
        "背景曲面平滑半徑 (px)",
        min_value=30,
        max_value=200,
        value=80,
        step=10,
        disabled=not flat_field_correction,
    )

    st.divider()
    st.subheader("2. 比例尺與微柱對齊")
    align_mode = st.selectbox(
        "對齊演算法",
        ["平移 + 微幅旋轉 (Euclidean)", "僅平移 (Translation)", "關閉自動對齊"],
    )
    scale_um = st.number_input("比例尺長度 (um)", min_value=10.0, max_value=5000.0, value=500.0, step=50.0)
    scale_corner = st.selectbox("比例尺位置", ["右下角", "左下角", "底部全區"])
    manual_scale_px = st.number_input("手動覆寫比例尺像素 (0=自動)", min_value=0, max_value=3000, value=0, step=1)
    exclude_bottom_pct = st.slider("排除底部比例尺區 (%)", 0, 25, 12) / 100.0

    st.divider()
    st.subheader("3. 細胞分割與形態門檻")
    direction = st.selectbox(
        "癌細胞遷移方向",
        ["向下遷移 (上 -> 下)", "向上遷移 (下 -> 上)", "向右遷移 (左 -> 右)", "向左遷移 (右 -> 左)"],
    )
    thresh_mode = st.radio("閾值方式", ["手動閾值 (推薦統一各組標準)", "自動 Otsu 閾值"])
    manual_thresh = st.slider("手動螢光閾值 (0-255)", 5, 250, 35)
    min_area_um2 = st.number_input("最小細胞面積 (um^2)", min_value=1.0, max_value=5000.0, value=50.0, step=10.0)
    max_area_um2 = st.number_input("最大團塊面積 (um^2)", min_value=500.0, max_value=500000.0, value=100000.0, step=1000.0)
    cluster_thresh_um2 = st.number_input(
        "多細胞團塊判定門檻 (um^2)",
        min_value=100.0,
        max_value=50000.0,
        value=1500.0,
        step=100.0,
        help="面積大於此值者標記為集體侵襲團塊 (Cluster)。",
    )


# ==========================================
# 5. 上半部主工作區：左右分欄 (左=資料管理, 右=基準線與即時預覽)
# ==========================================

top_left, top_right = st.columns([1.05, 1.25], gap="medium")

with top_left:
    with st.container(border=True):
        st.subheader("區塊 A：影像上傳與自動分類")
        uploaded_files = st.file_uploader(
            "一次選取並上傳所有實驗照片 (自動解析 C / NF / CAF、週次、左/中/右與天數)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            accept_multiple_files=True,
        )

        if not uploaded_files:
            st.info("請上傳照片，例如 C2-1_left_D3(48hr).tif、NF2_m_D1.png、CAF4_r_D3(48hr).tif。")
            st.stop()

        file_map = {f.name: f for f in uploaded_files}
        df_meta_raw = pd.DataFrame(
            [parse_filename_metadata(f.name, idx) for idx, f in enumerate(uploaded_files)]
        )

        edited_meta = st.data_editor(
            df_meta_raw[["Filename", "Week", "Group", "Chip_ID", "Position", "Day", "Time_Label"]],
            column_config={
                "Filename": st.column_config.TextColumn("檔名", disabled=True),
                "Week": st.column_config.TextColumn("週次"),
                "Group": st.column_config.SelectboxColumn("組別", options=["Control", "NF", "CAF", "Unknown"]),
                "Chip_ID": st.column_config.TextColumn("晶片編號"),
                "Position": st.column_config.SelectboxColumn("視野", options=["Left", "Middle", "Right", "Single"]),
                "Day": st.column_config.NumberColumn("天數", step=0.5),
                "Time_Label": st.column_config.TextColumn("時間標籤"),
            },
            height=240,
            use_container_width=True,
            hide_index=True,
        )

        available_weeks = sorted(edited_meta["Week"].unique().tolist())
        selected_weeks = st.multiselect("納入分析之週次 (建議不同膠濃度分開勾選)", options=available_weeks, default=available_weeks)

        df_active = edited_meta[edited_meta["Week"].isin(selected_weeks)].copy()
        if df_active.empty:
            st.warning("請至少選擇一個週次。")
            st.stop()

        df_active["Series_Key"] = df_active["Week"] + " | " + df_active["Chip_ID"] + " | " + df_active["Position"]
        series_list = sorted(df_active["Series_Key"].unique().tolist())

        run_clicked = st.button("執行全自動微柱對齊與進階定量分析", type="primary", use_container_width=True)

with top_right:
    with st.container(border=True):
        st.subheader("區塊 B：比例尺校正與微柱基準線預覽")

        if "baselines_dict" not in st.session_state:
            st.session_state["baselines_dict"] = {}

        sel_col, btn_col = st.columns([2.2, 1.0])
        with sel_col:
            selected_series = st.selectbox("預覽晶片視野序列 (首日對齊基準)", options=series_list)

        series_df = df_active[df_active["Series_Key"] == selected_series].sort_values("Day")
        ref_filename = series_df.iloc[0]["Filename"]
        ref_img = load_image_rgb(file_map[ref_filename])
        h, w = ref_img.shape[:2]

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
                scale_msg = "未偵測到白色比例尺，目前暫以 1.0 um/px 計算，請於左側欄手動輸入像素值。"
                scale_ok = False
            else:
                scale_msg = f"自動比例尺：{bar_w} px = {scale_um:g} um ({um_per_px:.4f} um/px)"
                scale_ok = True

        max_axis = h - 1 if "下" in direction or "上" in direction else w - 1
        default_base = min(st.session_state["baselines_dict"].get(selected_series, max_axis // 2), max_axis)

        curr_baseline = st.slider(
            f"微柱邊界基準線位置 ({ref_filename})",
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
            st.caption(f"校正狀態：{scale_msg} | 預覽圖例：黃線=基準線、淡綠線=+100/+200 um、紅框=單細胞侵襲、橘框=團塊侵襲、青框=未跨界")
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
# 6. 執行批次運算並存入 Session State
# ==========================================

if run_clicked:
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
        d0_area = d0_major = d0_int = d0_com = d0_lead = None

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

            elapsed_days = float(row_meta["Day"]) - d0_day
            area_exp_pct = ((summary["Mean_Cell_Area_um2"] - d0_area) / d0_area * 100.0) if d0_area else 0.0
            major_exp_pct = ((summary["Mean_Major_Axis_um"] - d0_major) / d0_major * 100.0) if d0_major else 0.0
            rel_int_ratio = (summary["Mean_Fluorescence_Intensity"] / d0_int) if d0_int else 1.0
            com_shift_um = summary["Intensity_CoM_um"] - d0_com
            inv_velocity = (
                (summary["Leading_Edge_95pct_um"] - d0_lead) / elapsed_days if elapsed_days > 0 else 0.0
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
                "Relative_Intensity_vs_D0": round(rel_int_ratio, 3),
                "Area_Expansion_Rate_pct": round(area_exp_pct, 2),
                "Major_Axis_Change_Rate_pct": round(major_exp_pct, 2),
                "CoM_Shift_um": round(com_shift_um, 2),
                "Invasion_Velocity_um_per_day": round(inv_velocity, 2),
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

    agg_cols = [
        "Mean_Fluorescence_Intensity",
        "Relative_Intensity_vs_D0",
        "Total_Fluorescence_CTCF",
        "Mean_Cell_Area_um2",
        "Area_Expansion_Rate_pct",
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
    df_grouped = (
        df_detail.groupby(["Week", "Group", "Day"], as_index=False)
        .agg(
            Image_Count=("Filename", "count"),
            **{f"{col}_Mean": (col, "mean") for col in agg_cols},
            **{f"{col}_SD": (col, "std") for col in agg_cols},
        )
        .fillna(0.0)
    )

    st.session_state["analysis_results"] = {
        "df_detail": df_detail,
        "df_cells": df_cells,
        "df_grouped": df_grouped,
        "visual_records": visual_records,
        "series_list": series_list,
    }
    progress_bar.empty()


# ==========================================
# 7. 下半部結果總覽儀表板 (KPI + 左右分欄數據與圖表 + 橫向視覺驗證)
# ==========================================

if "analysis_results" in st.session_state:
    res = st.session_state["analysis_results"]
    df_detail = res["df_detail"]
    df_cells = res["df_cells"]
    df_grouped = res["df_grouped"]
    visual_records = res["visual_records"]
    res_series_list = res["series_list"]

    st.divider()
    st.subheader("區塊 C：量化分析總覽儀表板")

    # 頂部週次切換與 4 張摘要指標卡片
    weeks_done = sorted(df_grouped["Week"].unique().tolist())
    dash_wk = st.selectbox("檢視週次儀表板", options=weeks_done, key="dash_week_select")
    wk_det = df_detail[df_detail["Week"] == dash_wk]
    wk_grp = df_grouped[df_grouped["Week"] == dash_wk]
    max_d = wk_grp["Day"].max()
    end_grp = wk_grp[wk_grp["Day"] == max_d]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("已分析影像數", f"{len(wk_det)} 張", f"涵蓋 {wk_det['Group'].nunique()} 個組別")
    if not end_grp.empty:
        top_mig = end_grp.loc[end_grp["Max_Migration_Distance_um_Mean"].idxmax()]
        top_ar = end_grp.loc[end_grp["Mean_Aspect_Ratio_Mean"].idxmax()]
        best_align = end_grp.loc[end_grp["Mean_Alignment_Angle_deg_Mean"].idxmin()]
        k2.metric(
            f"終點最高最大遷移距離 (Day {max_d:g})",
            f"{top_mig['Max_Migration_Distance_um_Mean']:.1f} um",
            f"{top_mig['Group']} 組",
        )
        k3.metric(
            f"終點最高極化長寬比 (Day {max_d:g})",
            f"{top_ar['Mean_Aspect_Ratio_Mean']:.2f}",
            f"{top_ar['Group']} 組",
        )
        k4.metric(
            f"終點最佳趨化排列角 (Day {max_d:g})",
            f"{best_align['Mean_Alignment_Angle_deg_Mean']:.1f} deg",
            f"{best_align['Group']} 組 (越近 0 越定向)",
        )

    # 中段左右分欄：左 = 數據表與 CSV 匯出, 右 = 300 DPI 論文級互動圖表
    res_left, res_right = st.columns([1.05, 1.25], gap="medium")

    with res_left:
        with st.container(border=True):
            st.markdown("**量化報表與原始數據下載 (相容 GraphPad Prism)**")
            t1, t2, t3 = st.tabs(["組別統計 (Mean +/- SD)", "單張影像明細", "單細胞形態明細"])
            with t1:
                st.dataframe(wk_grp, height=380, use_container_width=True, hide_index=True)
            with t2:
                st.dataframe(wk_det, height=380, use_container_width=True, hide_index=True)
            with t3:
                wk_cells = df_cells[df_cells["Week"] == dash_wk] if not df_cells.empty else df_cells
                st.dataframe(wk_cells, height=380, use_container_width=True, hide_index=True)

            d1, d2, d3 = st.columns(3)
            d1.download_button(
                "下載組別彙總 CSV",
                data=df_grouped.to_csv(index=False).encode("utf-8-sig"),
                file_name="Chip_Group_Summary.csv",
                mime="text/csv",
                use_container_width=True,
            )
            d2.download_button(
                "下載全影像明細 CSV",
                data=df_detail.to_csv(index=False).encode("utf-8-sig"),
                file_name="Chip_All_Images.csv",
                mime="text/csv",
                use_container_width=True,
            )
            d3.download_button(
                "下載單細胞數據 CSV",
                data=df_cells.to_csv(index=False).encode("utf-8-sig"),
                file_name="Chip_Single_Cells.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with res_right:
        with st.container(border=True):
            st.markdown("**論文定量圖表預覽與匯出 (300 DPI)**")
            chart_choice = st.selectbox(
                "選擇圖表類型",
                [
                    "1. 核心遷移與螢光趨勢圖 (含獨立數據點)",
                    "2. EMT 細胞極化形態與趨化夾角趨勢圖",
                    "3. 終點侵襲深度分區堆疊圖 (0-100 / 100-200 / >200 um)",
                    "4. 終點單點分布圖 (Univariate Scatter Plot)",
                ],
                key="chart_selector",
            )

            if chart_choice.startswith("1."):
                core_metrics = [
                    ("Relative_Intensity_vs_D0", "Relative Intensity (vs. Day 0)", "Normalized Fluorescence Intensity"),
                    ("Mean_Cell_Area_um2", "Individual Cell Area (um^2)", "Individual Cell Area"),
                    ("Total_Migration_Area_um2", "Total Migration Area (um^2)", "Total Migration Area"),
                    ("Max_Migration_Distance_um", "Max Migration Distance (um)", "Max Migration Distance"),
                ]
                fig_out = plot_trend_grid(df_grouped, df_detail, dash_wk, core_metrics)
                dl_name = f"Chip_{dash_wk.replace(' ', '_')}_Core_Trends.png"
            elif chart_choice.startswith("2."):
                emt_metrics = [
                    ("Mean_Aspect_Ratio", "Aspect Ratio (Major / Minor)", "Cell Polarization (Aspect Ratio)"),
                    ("Mean_Circularity", "Circularity (0 - 1)", "Cell Circularity"),
                    ("Mean_Alignment_Angle_deg", "Alignment Angle (deg, 0=Directed)", "Chemotactic Alignment"),
                    ("Cluster_Ratio_pct", "Multicellular Cluster Ratio (%)", "Collective Invasion Ratio"),
                ]
                fig_out = plot_trend_grid(df_grouped, df_detail, dash_wk, emt_metrics)
                dl_name = f"Chip_{dash_wk.replace(' ', '_')}_EMT_Morphology.png"
            elif chart_choice.startswith("3."):
                fig_out = plot_spatial_zones(df_grouped, dash_wk)
                dl_name = f"Chip_{dash_wk.replace(' ', '_')}_Spatial_Depth.png"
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
                fig_out = plot_endpoint_scatter(df_detail, dash_wk, m_col, m_label)
                dl_name = f"Chip_{dash_wk.replace(' ', '_')}_{m_col}_Scatter.png"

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

    # 底段：同視野逐日橫向對齊與分割視覺驗證
    with st.container(border=True):
        v_head1, v_head2 = st.columns([1.4, 1.0])
        with v_head1:
            st.markdown("**區塊 D：各視野微柱對齊與細胞侵襲視覺驗證**")
        with v_head2:
            inspect_series = st.selectbox("選擇檢視之晶片視野", options=res_series_list, key="vis_series_pick", label_visibility="collapsed")

        view_mode = st.radio(
            "顯示圖層",
            ["細胞分割與侵襲分區圖", "微柱對齊疊合圖 (品紅=首日, 青=當日, 白=重合)"],
            horizontal=True,
            key="vis_mode_radio",
        )
        records = visual_records.get(inspect_series, [])
        if records:
            cols_vis = st.columns(min(len(records), 4))
            for i, (t_label, fname, overlay_img, vis_img, dx, dy, ang) in enumerate(records):
                with cols_vis[i % len(cols_vis)]:
                    img_show = vis_img if view_mode.startswith("細胞分割") else overlay_img
                    st.image(
                        img_show,
                        caption=f"{t_label} | dx={dx:.1f}, dy={dy:.1f}, rot={ang:.2f} deg",
                        use_container_width=True,
                    )
