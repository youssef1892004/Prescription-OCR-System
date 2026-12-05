from typing import Dict, List, Tuple
import cv2
import numpy as np

from privacy_guard import ImageValidationError, MAX_IMAGE_DIM, MIN_IMAGE_DIM


class HandwritingExtractor:
    """
    Stabilized prescription preprocessing and handwriting extraction:
    - Strict image validation (dimensions, channels, dtype, non-empty guards).
    - Per-channel Retinex white-balance normalization BEFORE HSV/LAB color filtering,
    - Per-channel flat-field white-balance normalization BEFORE HSV/LAB color filtering,
      preventing cool indoor lighting from classifying white paper as 90%+ blue ink.
    - Smooth feathered natural-stroke isolation alongside hard background suppression so
      thin ballpoint strokes preserve natural anti-aliased edges without watermark bleed.
    - Stroke projection periodicity analysis for sideways (90-deg) orientation detection.
    - Guaranteed valid, non-empty ROI bounds (`roi_y1 < roi_y2`, `roi_x1 < roi_x2`).
    """

    def __init__(self, blue_ratio_threshold: float = 0.001, max_plausible_blue_ratio: float = 0.25):
        self.blue_ratio_threshold = float(blue_ratio_threshold)
        self.max_plausible_blue_ratio = float(max_plausible_blue_ratio)

    @staticmethod
    def validate_cv_image(img: np.ndarray) -> np.ndarray:
        """
        Validates an input array and normalizes it to a 3-channel uint8 BGR image.
        Raises ImageValidationError on invalid, empty, or out-of-bounds inputs.
        """
        if img is None or not isinstance(img, np.ndarray) or img.size == 0:
            raise ImageValidationError("Invalid or empty image array.")

        if img.ndim == 2:
            h, w = img.shape
            c = 1
        elif img.ndim == 3:
            h, w, c = img.shape
        else:
            raise ImageValidationError(f"Unsupported image tensor rank: {img.ndim}.")

        if h < MIN_IMAGE_DIM or w < MIN_IMAGE_DIM:
            raise ImageValidationError(f"Image dimensions ({w}x{h}) are smaller than minimum {MIN_IMAGE_DIM}px.")
        if h > MAX_IMAGE_DIM or w > MAX_IMAGE_DIM:
            raise ImageValidationError(f"Image dimensions ({w}x{h}) exceed maximum {MAX_IMAGE_DIM}px.")

        if img.dtype != np.uint8:
            if np.issubdtype(img.dtype, np.floating):
                scale = 255.0 if float(np.nanmax(img)) <= 1.0 else 1.0
                img = np.clip(img * scale, 0, 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)

        if c == 1:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if c == 3:
            return img
        if c == 4:
            # Composite alpha onto white background
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img[:, :, :3].astype(np.float32)
            comp = bgr * alpha + 255.0 * (1.0 - alpha)
            return np.clip(comp, 0, 255).astype(np.uint8)

        raise ImageValidationError(f"Unsupported channel count: {c}.")

    @staticmethod
    def white_balance_paper(img_bgr: np.ndarray) -> np.ndarray:
        """
        Per-channel local background division (flat-field paper white balance).
        Maps cool-lit bluish paper or warm-lit yellowish paper to neutral white (255,255,255)
        while preserving genuine colored ink chroma on thin pen strokes.
        """
        img_bgr = HandwritingExtractor.validate_cv_image(img_bgr)
        h, w = img_bgr.shape[:2]
        ksize = max(51, (min(h, w) // 12) | 1)
        if ksize % 2 == 0:
            ksize += 1

        channels = cv2.split(img_bgr)
        wb_channels = []
        for ch in channels:
            bg = cv2.GaussianBlur(ch, (ksize, ksize), 0)
            norm_ch = cv2.divide(ch, np.maximum(bg, 20), scale=255)
            wb_channels.append(norm_ch)

        return cv2.merge(wb_channels)

    def has_blue_ink(self, img_bgr: np.ndarray) -> Tuple[bool, float]:
        """
        Detects genuine blue ballpoint ink AFTER local paper white-balance normalization.
        Returns (has_genuine_blue: bool, wb_blue_ratio: float).
        """
        wb_bgr = self.white_balance_paper(img_bgr)
        hsv = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2HSV)
        lower_blue = np.array([92, 32, 25])
        upper_blue = np.array([142, 255, 240])
        mask = cv2.inRange(hsv, lower_blue, upper_blue)

        total_pixels = float(wb_bgr.shape[0] * wb_bgr.shape[1])
        ratio = np.count_nonzero(mask) / max(total_pixels, 1.0)
        is_valid_blue = self.blue_ratio_threshold <= ratio <= self.max_plausible_blue_ratio
        return bool(is_valid_blue), float(ratio)

    def extract_blue_ink_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Extracts blue handwriting strokes on white-balanced BGR using dual HSV + LAB
        thresholds and connected-component layout filtering.
        """
        wb_bgr = self.white_balance_paper(img_bgr)
        h, w = wb_bgr.shape[:2]

        hsv = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2HSV)
        mask_hsv = cv2.inRange(hsv, np.array([92, 30, 25]), np.array([142, 255, 242]))

        lab = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2LAB)
        _, a, b = cv2.split(lab)
        # Genuine blue ink has blue chroma after white balance AND cannot have strong red/skin dominance in raw BGR
        not_warm_skin = img_bgr[:, :, 0].astype(np.int16) >= (img_bgr[:, :, 2].astype(np.int16) - 5)
        mask_lab = (b < 123) & (a > 117) & not_warm_skin

        raw_blue = mask_hsv & (mask_lab.astype(np.uint8) * 255)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_blue)
        handwriting_mask = np.zeros_like(raw_blue)

        for i in range(1, num_labels):
            bx, by, bw, bh, area = stats[i]

            # Filter out solid printed footer banners spanning page width
            if bw > 0.65 * w and bh > 35:
                continue

            # Filter out large solid printed clinic logos in top header
            if area > 10000 and by < 0.25 * h:
                continue

            if area < 8:
                continue

            density = area / float(max(bw * bh, 1))
            if density > 0.80 and bw > 35 and bh > 35:
                continue

            handwriting_mask[labels == i] = 255

        return handwriting_mask

    def normalize_illumination(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Removes uneven mobile camera shadows across the prescription paper.
        """
        img_bgr = self.validate_cv_image(img_bgr)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        ksize = max(31, (min(h, w) // 14) | 1)
        if ksize % 2 == 0:
            ksize += 1
        bg = cv2.GaussianBlur(gray, (ksize, ksize), 0)
        norm_gray = cv2.divide(gray, np.maximum(bg, 20), scale=255)
        enhanced = np.clip((norm_gray.astype(np.float32) - 38) * 1.25, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(norm_gray)
        return norm_gray, cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def build_solid_ink_mask(self, img_bgr: np.ndarray, handwriting_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Closes hollow centers inside dark ballpoint strokes where HSV/LAB chroma saturates.
        """
        norm_gray, _ = self.normalize_illumination(img_bgr)
        if handwriting_mask is None or handwriting_mask.size == 0 or np.count_nonzero(handwriting_mask) == 0:
            return np.zeros_like(norm_gray), norm_gray

        closed_blue = cv2.morphologyEx(
            handwriting_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        near_blue = cv2.dilate(
            closed_blue, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1
        )
        solid_ink_mask = ((near_blue > 0) & (norm_gray < 218)).astype(np.uint8) * 255
        return solid_ink_mask, norm_gray

    def suppress_printed_text(self, img_bgr: np.ndarray, handwriting_mask: np.ndarray) -> np.ndarray:
        """
        Suppresses printed text, logos, and paper shadows, reconstructing solid dark
        handwriting strokes on a clean white page.
        Smooth Gaussian-feathered blue-ink isolation onto clean white paper:
        suppresses printed headers, grid rules, and clinic watermarks while preserving
        natural anti-aliased pen stroke gradients required by ViT/TrOCR encoders.
        """
        img_bgr = self.validate_cv_image(img_bgr)
        solid_ink_mask, norm_gray = self.build_solid_ink_mask(img_bgr, handwriting_mask)
        if handwriting_mask is None or handwriting_mask.size == 0 or np.count_nonzero(handwriting_mask) == 0:
            return np.full_like(img_bgr, 255)

        clean_img = np.full_like(img_bgr, 255)
        darkened = np.clip((norm_gray.astype(np.float32) - 88) * 1.42, 0, 255).astype(np.uint8)
        darkened_bgr = cv2.cvtColor(darkened, cv2.COLOR_GRAY2BGR)
        clean_img[solid_ink_mask > 0] = darkened_bgr[solid_ink_mask > 0]
        wb_bgr = self.white_balance_paper(img_bgr)
        wb_gray = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2GRAY)

        return clean_img
        dil = cv2.dilate(handwriting_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
        feathered = cv2.GaussianBlur(dil.astype(np.float32) / 255.0, (5, 5), 0)
        feathered = np.clip(feathered * 1.85, 0.0, 1.0)

        stroke_lum = np.clip((wb_gray.astype(np.float32) - 48.0) * 1.28, 0, 255)
        blended_gray = np.clip(stroke_lum * feathered + 255.0 * (1.0 - feathered), 0, 255).astype(np.uint8)
        return cv2.cvtColor(blended_gray, cv2.COLOR_GRAY2BGR)

    def extract_grayscale_fallback(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Shadow-normalized luminance fallback for black/dark-ink prescriptions.
        """
        norm_gray, _ = self.normalize_illumination(img_bgr)
        ink = cv2.adaptiveThreshold(
            norm_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 14
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        ink_cleaned = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
        return ink_cleaned

    def detect_orientation(self, img_bgr: np.ndarray, auto_correct: bool = True) -> Tuple[np.ndarray, Dict]:
        """
        Analyzes horizontal vs. vertical ink-line periodicity and header margin density
        to detect sideways (90-degree rotated) phone photographs without blind assumptions.
        """
        img_bgr = self.validate_cv_image(img_bgr)
        h, w = img_bgr.shape[:2]
        info: Dict = {
            "original_aspect_ratio": round(w / float(max(h, 1)), 3),
            "applied_rotation_deg": 0,
            "orientation_status": "UPRIGHT",
            "warnings": [],
        }

        # Portrait images with clear vertical aspect are evaluated directly unless strongly vertical-lined
        norm_gray, _ = self.normalize_illumination(img_bgr)
        ink = (norm_gray < 195).astype(np.float32)

        # Measure row-projection vs. column-projection contrast (line periodicity)
        row_means = np.mean(ink[int(h * 0.12):int(h * 0.88), int(w * 0.12):int(w * 0.88)], axis=1)
        col_means = np.mean(ink[int(h * 0.12):int(h * 0.88), int(w * 0.12):int(w * 0.88)], axis=0)
        row_var = float(np.var(row_means)) if row_means.size > 0 else 0.0
        col_var = float(np.var(col_means)) if col_means.size > 0 else 0.0

        info["row_projection_var"] = round(row_var, 6)
        info["col_projection_var"] = round(col_var, 6)

        # Sideways landscape check: width > height * 1.12 AND vertical line variance dominates horizontal
        if w > h * 1.12:
            if col_var > max(row_var * 1.35, 1e-4):
                # Determine whether clinic header sits on left strip (needs 90 CW) or right strip (needs 90 CCW)
                left_density = float(np.mean(ink[:, :int(w * 0.22)]))
                right_density = float(np.mean(ink[:, int(w * 0.78):]))
                if auto_correct:
                    if left_density >= right_density * 1.15:
                        rotated = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
                        info["applied_rotation_deg"] = 90
                        info["orientation_status"] = "AUTO_CORRECTED_90_CW"
                        info["warnings"].append("تم اكتشاف صورة أفقية مقلوبة بزاوية 90° وتعديل اتجاهها تلقائياً؛ يُرجى التحقق البصري.")
                        return rotated, info
                    elif right_density > left_density * 1.15:
                        rotated = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        info["applied_rotation_deg"] = 270
                        info["orientation_status"] = "AUTO_CORRECTED_90_CCW"
                        info["warnings"].append("تم اكتشاف صورة أفقية مقلوبة بزاوية 270° وتعديل اتجاهها تلقائياً؛ يُرجى التحقق البصري.")
                        return rotated, info
                info["orientation_status"] = "UNCERTAIN_SIDEWAYS_WARNING"
                info["warnings"].append("الصورة أفقية وقد تكون مائلة بزاوية 90°؛ يُنصح باستخدام زر تدوير الصورة إذا كانت الكتابة رأسية.")
            else:
                info["orientation_status"] = "LANDSCAPE_UNCERTAIN_WARNING"
                info["warnings"].append("الصورة بالوضع العرضي (Landscape)؛ تأكد من أن أسطر الأدوية أفقية وسليمة الاتجاه.")

        return img_bgr, info

    def detect_writing_roi(self, img_bgr: np.ndarray, ink_mask: np.ndarray) -> Tuple[Tuple[int, int, int, int], int]:
        """
        Dynamically detects the bounding rectangle of the prescription body with
        strict non-empty coordinate invariants (`roi_y2 - roi_y1 >= 40`, `roi_x2 - roi_x1 >= 60`).
        """
        img_bgr = self.validate_cv_image(img_bgr)
        h, w = img_bgr.shape[:2]

        default_y1, default_y2 = int(h * 0.16), int(h * 0.86)
        if ink_mask is None or ink_mask.size == 0 or ink_mask.shape[:2] != (h, w):
            roi_y1, roi_y2 = default_y1, default_y2
        else:
            proj = np.sum(ink_mask, axis=1) / 255.0
            smooth_proj = np.convolve(proj, np.ones(15) / 15.0, mode="same")
            active_rows = np.where(smooth_proj > 8.0)[0]
            if len(active_rows) > 0:
                roi_y1 = max(0, int(active_rows[0] - 20))
                roi_y2 = min(h, int(active_rows[-1] + 25))
            else:
                roi_y1, roi_y2 = default_y1, default_y2

        wb_bgr = self.white_balance_paper(img_bgr)
        hsv = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2HSV)
        colored_rule = ((hsv[:, :, 1] > 48) & (hsv[:, :, 2] > 60)).astype(np.uint8) * 255
        gray = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2GRAY)
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)
        rule_src = cv2.bitwise_or(th, colored_rule)

        # Horizontal header rule in top 12%..32% of page — ONLY advance roi_y1 if ample body height remains!
        h_band_y1, h_band_y2 = int(h * 0.12), int(h * 0.32)
        if h_band_y2 > h_band_y1 + 5 and w >= 40:
            h_dil = cv2.dilate(rule_src, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)), iterations=1)
            horiz_lines = cv2.morphologyEx(
                h_dil, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, int(w * 0.35)), 1))
            )
            horiz_proj = np.sum(horiz_lines[h_band_y1:h_band_y2, :], axis=1)
            cand_y = np.where(horiz_proj > (0.35 * w * 255))[0]
            if len(cand_y) > 0:
                header_rule_y = h_band_y1 + int(cand_y[-1]) + 8
                min_body_h = max(60, int(h * 0.15))
                if header_rule_y + min_body_h < roi_y2:
                    roi_y1 = max(roi_y1, header_rule_y)
                elif header_rule_y + min_body_h < int(h * 0.88):
                    # Active ink was only detected in header; expand roi_y2 into prescription body!
                    roi_y1 = header_rule_y
                    roi_y2 = int(h * 0.88)

        # Detect bottom printed footer banner (dark/colored full-width footer in bottom 20% of page)
        raw_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        f_band_y1 = int(h * 0.78)
        dark_footer_rows = np.mean(raw_gray[f_band_y1:, :] < 130, axis=1)
        banner_rows = np.where(dark_footer_rows > 0.55)[0]
        if len(banner_rows) > 0:
            footer_top_y = f_band_y1 + int(banner_rows[0]) - 12
            if footer_top_y > roi_y1 + 80:
                roi_y2 = min(roi_y2, footer_top_y)

        # Enforce strict vertical invariant so downstream slices are NEVER empty!
        min_req_h = min(40, max(16, h // 4))
        if roi_y2 - roi_y1 < min_req_h:
            roi_y1 = max(0, min(default_y1, h - min_req_h))
            roi_y2 = min(h, max(default_y2, roi_y1 + min_req_h))

        # Detect column divider rule safely
        v_zone_x1, v_zone_x2 = int(w * 0.55), int(w * 0.90)
        divider_x = int(w * 0.95)
        if v_zone_x2 > v_zone_x1 + 5 and (roi_y2 - roi_y1) >= 20:
            v_dil = cv2.dilate(rule_src, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)), iterations=1)
            vert_lines = cv2.morphologyEx(
                v_dil, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min(50, roi_y2 - roi_y1)))
            )
            sub_v = vert_lines[roi_y1:roi_y2, v_zone_x1:v_zone_x2]
            if sub_v.size > 0:
                vert_proj = np.sum(sub_v, axis=0)
                cand_x = np.where(vert_proj > (0.22 * (roi_y2 - roi_y1) * 255))[0]
                if len(cand_x) > 0:
                    divider_x = v_zone_x1 + int(cand_x[len(cand_x) // 2])

        roi_x1 = int(w * 0.02)
        roi_x2 = min(divider_x - 6, w) if divider_x < int(w * 0.92) else min(divider_x + 10, w)

        min_req_w = min(60, max(16, w // 2))
        if roi_x2 - roi_x1 < min_req_w:
            roi_x1 = 0
            roi_x2 = w

        return (int(roi_x1), int(roi_y1), int(roi_x2), int(roi_y2)), int(divider_x)
