import hashlib
import io
import os
import tempfile
from contextlib import contextmanager
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 6000
MAX_IMAGE_PIXELS = 25_000_000

# Only explicitly approved benchmark sample(s) may be loaded via /api/sample;
# raw patient WhatsApp prescriptions in Prescriptions/ are blocked from public listing.
APPROVED_DEMO_SAMPLES = {"Test.jpg"}

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
BMP_MAGIC = b"BM"


def _is_webp_magic(raw_bytes: bytes) -> bool:
    return len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"


class ImageValidationError(ValueError):
    """Raised when an uploaded or loaded prescription image fails validation."""


def sanitize_log_identifier(filename_or_path: Optional[str]) -> str:
    """
    Prevents leaking full filesystem paths or patient names in filenames to logs.
    Returns a short deterministic SHA-256 prefix + file extension.
    """
    if not filename_or_path:
        return "anonymous_upload"
    base = os.path.basename(str(filename_or_path).strip())
    _, ext = os.path.splitext(base)
    ext = ext.lower()[:6] if ext else ""
    if base in APPROVED_DEMO_SAMPLES:
        return base
    digest = hashlib.sha256(base.encode("utf-8", errors="replace")).hexdigest()[:10]
    return f"rx_{digest}{ext}"


def validate_uploaded_image_bytes(
    raw_bytes: bytes,
    filename: Optional[str] = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Tuple[np.ndarray, Dict]:
    """
    Validates raw uploaded bytes (non-empty, size cap, JPEG/PNG magic signature,
    valid PIL decode, safe dimensions) and returns a 3-channel uint8 BGR image + metadata.
    """
    if raw_bytes is None or len(raw_bytes) == 0:
        raise ImageValidationError("ملف الصورة فارغ (Empty file).")

    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(f"حجم الملف يتجاوز الحد الأقصى المسموح ({max_bytes // (1024 * 1024)} MB).")

    is_jpeg = raw_bytes.startswith(JPEG_MAGIC)
    is_png = raw_bytes.startswith(PNG_MAGIC)
    is_webp = _is_webp_magic(raw_bytes)
    is_bmp = raw_bytes.startswith(BMP_MAGIC)
    if not (is_jpeg or is_png or is_webp or is_bmp):
        raise ImageValidationError("صيغة الملف غير مدعومة؛ يُسمح فقط بصور JPEG و PNG و WEBP و BMP الحقيقية.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            w, h = pil_img.size
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                raise ImageValidationError(f"أبعاد الصورة صغيرة جداً ({w}x{h})؛ الحد الأدنى {MIN_IMAGE_DIM}px.")
            if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM or (w * h) > MAX_IMAGE_PIXELS:
                raise ImageValidationError(f"أبعاد الصورة كبيرة جداً ({w}x{h}).")
            rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("ملف الصورة تالف أو لا يمكن قراءته.") from exc

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    meta = {
        "sanitized_id": sanitize_log_identifier(filename),
        "format": "JPEG" if is_jpeg else "PNG",
        "width": int(w),
        "height": int(h),
        "size_bytes": len(raw_bytes),
    }
    return bgr, meta


def redact_sensitive_margins_copy(
    img_bgr: np.ndarray,
    header_y2: Optional[int] = None,
    redact_footer: bool = True,
) -> np.ndarray:
    """
    Returns a non-destructive copy of `img_bgr` with patient demographic header
    and clinic phone footer blurred/masked for safe preview/report display.
    Never modifies the input array or original file on disk.
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ImageValidationError("Cannot redact an empty image.")
    out = img_bgr.copy()
    h, w = out.shape[:2]

    # Blur patient name/age/date band above prescription body
    top_cut = int(header_y2) if (header_y2 and 20 < header_y2 < int(h * 0.40)) else int(h * 0.21)
    if top_cut > 10:
        roi_top = out[:top_cut, :]
        out[:top_cut, :] = cv2.GaussianBlur(roi_top, (51, 51), 0)
        cv2.rectangle(out, (0, int(top_cut * 0.62)), (w, top_cut), (235, 238, 242), -1)
        cv2.putText(
            out,
            "[Patient Header Redacted for Privacy]",
            (max(10, w // 6), max(22, top_cut - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (90, 95, 105),
            2,
        )

    if redact_footer:
        bot_y1 = int(h * 0.89)
        if bot_y1 < h - 10:
            out[bot_y1:, :] = cv2.GaussianBlur(out[bot_y1:, :], (45, 45), 0)

    return out


@contextmanager
def safe_temporary_image_file(suffix: str = ".jpg"):
    """
    Creates an isolated temporary file with restrictive permissions and guarantees
    deletion on context exit, even if an exception occurs.
    """
    fd, path = tempfile.mkstemp(prefix="rx_safe_", suffix=suffix)
    os.close(fd)
    try:
        yield path
    finally:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


def audit_prescriptions_directory_non_destructive(prescriptions_dir: str = "Prescriptions") -> Dict:
    """
    Inventories the Prescriptions/ directory without modifying any files or logging PII.
    Identifies valid images, non-image artifacts, and potential patient-header risk.
    """
    if not os.path.exists(prescriptions_dir):
        return {"exists": False, "valid_images": 0, "invalid_files": []}

    valid_count = 0
    invalid_files: List[str] = []
    for fn in sorted(os.listdir(prescriptions_dir)):
        fp = os.path.join(prescriptions_dir, fn)
        if not os.path.isfile(fp):
            continue
        try:
            with open(fp, "rb") as f:
                head = f.read(16)
            if not (head.startswith(JPEG_MAGIC) or head.startswith(PNG_MAGIC)):
                invalid_files.append(fn)
                continue
            with Image.open(fp) as im:
                im.verify()
            valid_count += 1
        except Exception:
            invalid_files.append(fn)

    return {
        "exists": True,
        "valid_images": valid_count,
        "invalid_files": invalid_files,
        "approved_public_demo_samples": sorted(list(APPROVED_DEMO_SAMPLES)),
        "pii_risk_classification": "UNREDACTED_PATIENT_HEADERS_PRESENT_ON_DISK_DO_NOT_COMMIT",
    }
