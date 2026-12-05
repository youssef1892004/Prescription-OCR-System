from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


class MedicationSegmenter:
    """
    Stabilized prescription line segmenter with strict bounds validation:
    Stabilized prescription line & token segmenter:
    - Guarantees zero OpenCV `!src.empty()` crashes even on degenerate ROIs.
    - Identifies left-margin Rx / R/ indicators without clipping the leading letter of drug names.
    - Suppresses hand-drawn horizontal separator rules in general fallback mode so separate
      medications are not merged across divider lines.
    - Tightens left-margin Rx / Rp indicators onto undilated foreground pixels so adjacent
      leading drug letters ('M', 'A') are never clipped.
    - Applies local projection-variance deskewing and horizontal valley separation between
      slanted Latin drug lines and paired Arabic dosage instruction lines.
    - Supports horizontal whitespace compaction across wide multi-column prescription lines
      while retaining the original uncompacted bounding box for pharmacist inspection.
    """

    def __init__(self, pad_x: int = 12, pad_y: int = 10):
        self.pad_x = int(pad_x)
        self.pad_y = int(pad_y)

    @staticmethod
    def _clamp_roi(roi: Tuple[int, int, int, int], h: int, w: int) -> Optional[Tuple[int, int, int, int]]:
        if h <= 0 or w <= 0 or roi is None or len(roi) != 4:
            return None
        x1 = max(0, min(int(roi[0]), w - 1))
        y1 = max(0, min(int(roi[1]), h - 1))
        x2 = max(x1 + 1, min(int(roi[2]), w))
        y2 = max(y1 + 1, min(int(roi[3]), h))
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            return None
        return (x1, y1, x2, y2)

    @staticmethod
    def _rotate_bound(image: np.ndarray, angle_deg: float, border_val: int = 255) -> np.ndarray:
        if abs(angle_deg) < 0.15 or image is None or image.size == 0:
            return image
        ih, iw = image.shape[:2]
        M = cv2.getRotationMatrix2D((iw / 2.0, ih / 2.0), float(angle_deg), 1.0)
        val = (border_val, border_val, border_val) if image.ndim == 3 else border_val
        return cv2.warpAffine(
            image, M, (iw, ih), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=val
        )

    @classmethod
    def estimate_band_skew(cls, binary_band: np.ndarray) -> float:
        """Estimates local line slant in [-7.5, +4.0] deg by maximizing horizontal row-projection variance."""
        if binary_band is None or binary_band.size == 0 or np.count_nonzero(binary_band) < 40:
            return 0.0
        best_ang = 0.0
        best_var = -1.0
        for ang in np.linspace(-7.5, 4.0, 24):
            rot = cls._rotate_bound(binary_band, float(ang), border_val=0)
            v = float(np.var(np.mean(rot > 0, axis=1)))
            if v > best_var:
                best_var = v
                best_ang = float(ang)
        return round(best_ang, 2)

    def find_entry_indicators(self, mask: np.ndarray, roi: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, int]]:
        """
        Detects Rx symbols or bullet markers on the left margin strip with safe slice guards.
        Detects Rx / Rp symbols on the left margin strip using tight undilated foreground bounds
        so adjacent medication letters are not swallowed into rx_box.
        """
        if mask is None or mask.size == 0 or mask.ndim != 2:
            return []
        h, w = mask.shape[:2]
        safe_roi = self._clamp_roi(roi, h, w)
        if safe_roi is None:
            return []

        roi_x1, roi_y1, roi_x2, roi_y2 = safe_roi
        strip_x2 = min(155, max(24, int(w * 0.155)), roi_x2)
        strip_x2 = min(152, max(24, int(w * 0.145)), roi_x2)
        if strip_x2 <= 4 or roi_y2 <= roi_y1 + 4:
            return []

        left_strip = mask[roi_y1:roi_y2, :strip_x2].copy()
        if left_strip.size == 0 or np.count_nonzero(left_strip) == 0:
            return []

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (12, 12))
        dilated = cv2.dilate(left_strip, kernel, iterations=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 12))
        dilated = cv2.dilate(left_strip, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        symbols = []
        max_start_x = max(25, int(w * 0.11))
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bh > 42 and bw > 20 and x > 15:
                symbols.append((int(x), int(roi_y1 + y), int(bw), int(bh)))
            bx, by, bw, bh = cv2.boundingRect(cnt)
            pts = cv2.findNonZero(left_strip[by:by + bh, bx:bx + bw])
            if pts is None:
                continue
            ux, uy, uw, uh = cv2.boundingRect(pts)
            gx, gy = bx + ux, roi_y1 + by + uy
            if uh >= 34 and uw >= 18 and 12 <= gx < max_start_x:
                col_p = np.sum(mask[gy:gy + uh, gx:min(w, gx + uw + 4)] > 0, axis=0)
                cut_w = uw
                if uw > 55:
                    sub_c = col_p[36:]
                    zeros = np.where(sub_c <= 1)[0]
                    if len(zeros) > 0:
                        cut_w = 36 + int(zeros[0])
                symbols.append((int(gx), int(gy), int(cut_w), int(uh)))

        symbols.sort(key=lambda s: s[1])
        clean_symbols = []
        for s in symbols:
            if not clean_symbols or (s[1] - clean_symbols[-1][1]) > 50:
            if not clean_symbols or (s[1] - clean_symbols[-1][1]) > 55:
                clean_symbols.append(s)

        return clean_symbols

    def _suppress_horizontal_dividers(self, binary_roi: np.ndarray) -> np.ndarray:
        """
        Removes wide hand-drawn horizontal separator lines between medications in fallback mode.
        """
        if binary_roi is None or binary_roi.size == 0:
            return binary_roi
        rh, rw = binary_roi.shape[:2]
        if rw < 80 or rh < 20:
            return binary_roi
        h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, int(rw * 0.42)), 1))
        long_lines = cv2.morphologyEx(binary_roi, cv2.MORPH_OPEN, h_kern)
        long_lines = cv2.dilate(long_lines, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)), iterations=1)
        cleaned = binary_roi.copy()
        cleaned[long_lines > 0] = 0
        return cleaned

    def extract_compacted_line_crop(
        self,
        src_img: np.ndarray,
        mask: np.ndarray,
        band_box: Tuple[int, int, int, int],
        skew_deg: Optional[float] = None,
        gap_px: int = 32,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Deskews the medication entry band, isolates the upper Latin medication line above
        the valley separating it from the Arabic instruction line, and compacts wide blank
        horizontal gaps (>35px) between Brand / Strength / Form tokens so TrOCR's 384x384
        ViT encoder sees natural word spacing instead of a 12:1 crushed strip.
        """
        if src_img is None or src_img.size == 0:
            return np.full((60, 240, 3), 255, dtype=np.uint8), {"token_count": 0, "skew_deg": 0.0}

        h, w = src_img.shape[:2]
        bx, by, bw, bh = [int(v) for v in band_box]
        x1 = max(0, min(bx, w - 1))
        y1 = max(0, min(by, h - 1))
        x2 = max(x1 + 1, min(bx + max(bw, 1), w))
        y2 = max(y1 + 1, min(by + max(bh, 1), h))

        sub_src = src_img[y1:y2, x1:x2]
        if sub_src.ndim == 2:
            sub_src = cv2.cvtColor(sub_src, cv2.COLOR_GRAY2BGR)
        if mask is None or mask.shape[:2] != (h, w):
            return self.crop_padded(src_img, band_box), {"token_count": 1, "skew_deg": 0.0}

        sub_m = mask[y1:y2, x1:x2]
        if sub_m.size == 0 or np.count_nonzero(sub_m) < 20:
            return self.crop_padded(src_img, band_box), {"token_count": 0, "skew_deg": 0.0}

        ang = self.estimate_band_skew(sub_m) if skew_deg is None else float(skew_deg)
        rot_m = self._rotate_bound(sub_m, ang, border_val=0)
        rot_src = self._rotate_bound(sub_src, ang, border_val=255)

        proj = np.sum(rot_m > 0, axis=1).astype(np.float32)
        smooth = np.convolve(proj, np.ones(5) / 5.0, mode="same")
        act = np.where(smooth > 3.5)[0]
        first_r = int(act[0]) if len(act) else 0
        p1_win = smooth[first_r:min(len(smooth), first_r + 65)]
        peak_val = float(np.max(p1_win)) if len(p1_win) else 10.0
        peak_pos = first_r + int(np.argmax(p1_win))

        cut_r = min(len(smooth), first_r + 74)
        for r in range(peak_pos + 12, min(len(smooth), peak_pos + 76)):
            if smooth[r] <= max(2.0, 0.10 * peak_val):
                cut_r = r + 5
                break

        lat_y1 = max(0, first_r - 10)
        lat_m = rot_m[lat_y1:cut_r, :]
        if lat_m.size == 0 or np.count_nonzero(lat_m) < 15:
            return self.crop_padded(src_img, band_box), {"token_count": 1, "skew_deg": ang}

        td = cv2.dilate(lat_m, cv2.getStructuringElement(cv2.MORPH_RECT, (22, 11)), iterations=1)
        cnts, _ = cv2.findContours(td, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tboxes = []
        for c in cnts:
            tx, ty, tw, th = cv2.boundingRect(c)
            if tx < 6 and tw < 26:
                continue
            if np.count_nonzero(lat_m[ty:ty + th, tx:tx + tw]) >= 20 and tw >= 14 and th >= 14:
                tboxes.append((tx, lat_y1 + ty, tw, th))
        tboxes.sort(key=lambda b: b[0])

        if not tboxes:
            crop_fb = rot_src[lat_y1:cut_r, :]
            return (
                cv2.copyMakeBorder(crop_fb, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=(255, 255, 255)),
                {"token_count": 1, "skew_deg": ang},
            )

        parts = [
            rot_src[
                max(0, ty - 9):min(rot_src.shape[0], ty + th + 9),
                max(0, tx - 9):min(rot_src.shape[1], tx + tw + 9),
            ]
            for tx, ty, tw, th in tboxes
        ]
        mh = max(p.shape[0] for p in parts) + 16
        total_w = sum(p.shape[1] for p in parts) + gap_px * (len(parts) - 1) + 28
        canvas = np.full((mh, total_w, 3), 255, dtype=np.uint8)
        cx = 14
        for p in parts:
            yo = (mh - p.shape[0]) // 2
            canvas[yo:yo + p.shape[0], cx:cx + p.shape[1]] = p
            cx += p.shape[1] + gap_px

        return canvas, {"token_count": len(tboxes), "skew_deg": ang, "token_boxes_rel": tboxes}

    def segment_medication_entries(
        self,
        img_bgr: np.ndarray,
        mask: np.ndarray,
        roi: Tuple[int, int, int, int],
        divider_x: Optional[int] = None,
    ) -> List[Dict]:
        """
        Segments the prescription into structured entries safely.
        Never raises OpenCV empty-slice errors; returns [] when no valid entries exist.
        """
        if img_bgr is None or img_bgr.size == 0 or mask is None or mask.size == 0:
            return []
        h, w = img_bgr.shape[:2]
        if mask.shape[:2] != (h, w):
            return []

        safe_roi = self._clamp_roi(roi, h, w)
        if safe_roi is None:
            return []

        roi_x1, roi_y1, roi_x2, roi_y2 = safe_roi
        max_rx_x = min(w, int(divider_x)) if divider_x else roi_x2
        if max_rx_x <= roi_x1 + 20:
            max_rx_x = roi_x2

        indicators = self.find_entry_indicators(mask, safe_roi)
        entries: List[Dict] = []

        if len(indicators) >= 2:
            for idx, (rx_x, rx_y, rx_w, rx_h) in enumerate(indicators, 1):
                next_y = indicators[idx][1] if idx < len(indicators) else roi_y2

                drug_y1 = max(roi_y1, rx_y - 22)
                drug_y2 = min(roi_y2, rx_y + int(rx_h * 0.58))
                # Compensate slightly for 2x12px dilation in find_entry_indicators so first letter isn't clipped
                drug_x1 = min(max_rx_x - 20, max(roi_x1, rx_x + rx_w + 2))
                # Strictly stay below roi_y1 + 2 so header separator never bleeds into Entry #1
                band_y1 = max(roi_y1 + 2, rx_y - 34)
                band_y2 = min(roi_y2, next_y - 8)
                # Keep leading drug letter unclipped right after tight undilated Rx box
                rx_right = rx_x + rx_w
                drug_x1 = min(max_rx_x - 20, max(roi_x1, rx_right - 14 if rx_x >= int(w * 0.09) else rx_right - 2))
                drug_x2 = max(drug_x1 + 15, max_rx_x - 8)

                if drug_y2 <= drug_y1 + 6 or drug_x2 <= drug_x1 + 10:
                if band_y2 <= band_y1 + 10 or drug_x2 <= drug_x1 + 10:
                    continue

                inst_y1 = drug_y2
                inst_y2 = min(roi_y2, next_y - 12)
                inst_x1 = drug_x1
                inst_x2 = drug_x2
                # Estimate horizontal split between upper Latin line and lower Arabic instruction
                sub_m = mask[band_y1:band_y2, drug_x1:drug_x2]
                proj = np.sum(sub_m > 0, axis=1).astype(np.float32)
                smooth = np.convolve(proj, np.ones(5) / 5.0, mode="same")
                act = np.where(smooth > 3.5)[0]
                if len(act) > 0:
                    first_r = int(act[0])
                    p1_win = smooth[first_r:min(len(smooth), first_r + 60)]
                    peak_val = float(np.max(p1_win)) if len(p1_win) else 10.0
                    peak_pos = first_r + int(np.argmax(p1_win))
                    split_rel = min(len(smooth), first_r + 68)
                    for r in range(peak_pos + 12, min(len(smooth), peak_pos + 74)):
                        if smooth[r] <= max(2.0, 0.12 * peak_val):
                            split_rel = r + 4
                            break
                    drug_y1 = max(roi_y1 + 2, band_y1 + max(0, first_r - 8))
                    drug_y2 = min(band_y2, band_y1 + split_rel)
                else:
                    drug_y1 = max(roi_y1 + 2, rx_y - 20)
                    drug_y2 = min(band_y2, rx_y + rx_h + 6)

                if drug_y2 <= drug_y1 + 8:
                    drug_y2 = min(band_y2, drug_y1 + 48)

                drug_mask = mask[drug_y1:drug_y2, drug_x1:drug_x2]
                ink_pts = cv2.findNonZero(drug_mask) if drug_mask.size > 0 else None
                if ink_pts is not None and len(ink_pts) > 20:
                    bx, by, bw, bh = cv2.boundingRect(ink_pts)
                    drug_box = (
                        max(0, drug_x1 + bx - self.pad_x),
                        max(0, drug_y1 + by - self.pad_y),
                        min(w, bw + 2 * self.pad_x),
                        min(h, bh + 2 * self.pad_y),
                        max(roi_y1, drug_y1 + by - self.pad_y),
                        min(w - max(0, drug_x1 + bx - self.pad_x), bw + 2 * self.pad_x),
                        min(h - max(roi_y1, drug_y1 + by - self.pad_y), bh + 2 * self.pad_y),
                    )
                else:
                    drug_box = (drug_x1, drug_y1, drug_x2 - drug_x1, drug_y2 - drug_y1)

                inst_y1 = max(drug_y2 - 4, rx_y + int(rx_h * 0.55))
                inst_y2 = min(roi_y2, next_y - 10)
                has_instructions = False
                instruction_box = None
                if inst_y2 > inst_y1 + 15 and inst_x2 > inst_x1 + 15:
                    inst_mask = mask[inst_y1:inst_y2, inst_x1:inst_x2]
                if inst_y2 > inst_y1 + 14 and drug_x2 > drug_x1 + 15:
                    inst_mask = mask[inst_y1:inst_y2, drug_x1:drug_x2]
                    inst_pts = cv2.findNonZero(inst_mask) if inst_mask.size > 0 else None
                    if inst_pts is not None and len(inst_pts) > 25:
                        ix, iy, iw, ih = cv2.boundingRect(inst_pts)
                        instruction_box = (
                            max(0, inst_x1 + ix - self.pad_x),
                            max(0, drug_x1 + ix - self.pad_x),
                            max(0, inst_y1 + iy - self.pad_y),
                            min(w, iw + 2 * self.pad_x),
                            min(h, ih + 2 * self.pad_y),
                        )
                        has_instructions = True

                entries.append({
                    "entry_id": len(entries) + 1,
                    "segmentation_mode": "RX_ANCHORED",
                    "rx_box": (rx_x, rx_y, rx_w, rx_h),
                    "band_box": (drug_x1, band_y1, drug_x2 - drug_x1, band_y2 - band_y1),
                    "drug_box": drug_box,
                    "has_instructions": has_instructions,
                    "instruction_box": instruction_box,
                })
        else:
            rx_area = mask[roi_y1:roi_y2, roi_x1:max_rx_x]
            if rx_area.size == 0 or np.count_nonzero(rx_area) == 0:
                return []

            rx_clean = self._suppress_horizontal_dividers(rx_area)
            line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (36, 2))
            dilated = cv2.dilate(rx_clean, line_kernel, iterations=2)
            cnts, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            raw_boxes = []
            for c in cnts:
                x, y, bw, bh = cv2.boundingRect(c)
                if bw > 55 and 16 < bh < 160:
                    raw_boxes.append((roi_x1 + x, roi_y1 + y, bw, bh))

            raw_boxes.sort(key=lambda b: b[1])

            # Merge horizontally split pieces on the same vertical line, without merging distinct rows
            merged_rows: List[Tuple[int, int, int, int]] = []
            for bx, by, bw, bh in raw_boxes:
                if merged_rows:
                    px, py, pw, ph = merged_rows[-1]
                    y_overlap = min(py + ph, by + bh) - max(py, by)
                    if y_overlap > 0.45 * min(ph, bh):
                        nx1 = min(px, bx)
                        ny1 = min(py, by)
                        nx2 = max(px + pw, bx + bw)
                        ny2 = max(py + ph, by + bh)
                        merged_rows[-1] = (nx1, ny1, nx2 - nx1, ny2 - ny1)
                        continue
                merged_rows.append((bx, by, bw, bh))

            for idx, (bx, by, bw, bh) in enumerate(merged_rows, 1):
                dbox = (
                    max(0, bx - self.pad_x),
                    max(0, by - self.pad_y),
                    min(w, bw + 2 * self.pad_x),
                    min(h, bh + 2 * self.pad_y),
                )
                entries.append({
                    "entry_id": idx,
                    "segmentation_mode": "FALLBACK_LINE_PROJECTION",
                    "rx_box": None,
                    "drug_box": (
                        max(0, bx - self.pad_x),
                        max(0, by - self.pad_y),
                        min(w, bw + 2 * self.pad_x),
                        min(h, bh + 2 * self.pad_y),
                    ),
                    "band_box": dbox,
                    "drug_box": dbox,
                    "has_instructions": False,
                    "instruction_box": None,
                })

        return entries

    def crop_padded(self, image: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Crops region defined by (x, y, w, h) with safe bounds and clean white padding.
        Guaranteed never to return an empty array.
        """
        if image is None or image.size == 0 or box is None or len(box) != 4:
            return np.full((50, 150, 3), 255, dtype=np.uint8)

        h, w = image.shape[:2]
        x, y, bw, bh = [int(v) for v in box]

        x1 = max(0, min(x, w - 1))
        y1 = max(0, min(y, h - 1))
        x2 = max(x1 + 1, min(x + max(bw, 1), w))
        y2 = max(y1 + 1, min(y + max(bh, 1), h))

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return np.full((50, 150, 3), 255, dtype=np.uint8)

        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

        padded = cv2.copyMakeBorder(
            crop, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        return padded
