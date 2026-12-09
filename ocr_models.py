import math
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from dataset import CHARS, ctc_decode, transform as crnn_transform
from model import CRNN


class ModelCheckpointError(FileNotFoundError):
    """Raised when an explicitly configured model ID or local checkpoint is missing or invalid."""


@dataclass
class ModelProfile:
    model_id: str
    architecture: str
    checkpoint: str
    is_local_checkpoint: bool
    preprocessing_mode: str
    description: str


MODEL_PROFILES: Dict[str, ModelProfile] = {
    "trocr_base_handwritten": ModelProfile(
        model_id="trocr_base_handwritten",
        architecture="VisionEncoderDecoderModel (DeiT-Small + TrOCR Decoder)",
        checkpoint="microsoft/trocr-small-handwritten",
        is_local_checkpoint=False,
        preprocessing_mode="RGB_384x384_ViT_AspectPadded",
        description="Open-vocabulary pretrained English handwritten TrOCR-Small (default production OCR model)",
    ),
    "trocr_base_v2": ModelProfile(
        model_id="trocr_base_v2",
        architecture="VisionEncoderDecoderModel (ViT-Base + RoBERTa-Large TrOCR Decoder)",
        checkpoint="microsoft/trocr-base-handwritten",
        is_local_checkpoint=False,
        preprocessing_mode="RGB_384x384_ViT_AspectPadded",
        description="Stronger open-vocabulary English handwritten TrOCR-Base (~334M params)",
    ),
    "trocr_bd_finetuned": ModelProfile(
        model_id="trocr_bd_finetuned",
        architecture="VisionEncoderDecoderModel (ViT-Base + Fine-Tuned TrOCR-Base Decoder)",
        checkpoint="trocr_prescription_finetuned",
        is_local_checkpoint=True,
        preprocessing_mode="RGB_384x384_ViT_AspectPadded",
        description="TrOCR-Base fine-tuned on augmented Doctor's Handwritten Prescription BD dataset",
    ),
    "crnn_ctc_baseline": ModelProfile(
        model_id="crnn_ctc_baseline",
        architecture="CRNN (4xConv2d + 2xBiLSTM + CTC Greedy)",
        checkpoint="best_crnn.pth",
        is_local_checkpoint=True,
        preprocessing_mode="Grayscale_AspectRatioPad_32x128",
        description="Baseline word-level PyTorch CRNN+CTC (42-char Bangladeshi alphabet)",
    ),
}

# Explicit production default shared identically across Flask, Streamlit, and CLI
DEFAULT_PRODUCTION_MODEL_ID = os.environ.get("RX_OCR_MODEL_ID", "trocr_base_handwritten")


@dataclass
class OCRInferenceResult:
    model_id: str
    checkpoint: str
    raw_text: str
    normalized_text: str
    mean_token_probability: Optional[float]
    min_token_probability: Optional[float]
    decoding_mode: str = "greedy"
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def normalize_ocr_transcription(raw_text: str) -> str:
    """
    Cleans stray border punctuation and trailing Rx/circled-dosage flourishes
    while preserving internal slashes, commas in '1,2,3', numbers, and letters.
    """
    t = (raw_text or "").strip()
    if not t:
        return ""
    is_123 = bool(re.search(r'1\s*,\s*2\s*,\s*3', t))
    is_123 = bool(re.search(r"1\s*,\s*2\s*,\s*3", t))
    if not is_123:
        t = re.sub(r'[\:\;\_\(\)\"\']+', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip(" .,;-")
    # Remove trailing single flourish R/C attached to end of line crop
    t = re.sub(r'\s+[RCrc]$', '', t).strip()
    t = re.sub(r"[\:\;\_\(\)\"\']+", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" .,;-")
    t = re.sub(r"\s+[RCrc]$", "", t).strip()
    return t


def pad_for_trocr_line_aspect(pil_img: Image.Image, target_min_ratio: float = 5.2, target_max_ratio: float = 8.0) -> Image.Image:
    """
    Prevents severe aspect-ratio distortion when ViTImageProcessor resizes line crops to 384x384:
    pads narrow crops horizontally and ultra-wide crops vertically with clean white paper margin.
    """
    w, h = pil_img.size
    if w <= 0 or h <= 0:
        return pil_img
    arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    arr = cv2.copyMakeBorder(arr, 12, 12, 16, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    ch, cw = arr.shape[:2]
    ratio = cw / float(max(ch, 1))
    if ratio < target_min_ratio:
        extra_w = int(round(ch * target_min_ratio)) - cw
        pl = extra_w // 5
        pr = extra_w - pl
        arr = cv2.copyMakeBorder(arr, 0, 0, pl, pr, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    elif ratio > target_max_ratio:
        extra_h = int(round(cw / 7.0)) - ch
        pt = extra_h // 2
        pb = extra_h - pt
        arr = cv2.copyMakeBorder(arr, pt, pb, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return Image.fromarray(arr)


class UnifiedOCREngine:
    """
    Centralized model loader and inference wrapper ensuring Flask, Streamlit,
    and evaluation scripts use explicit, verifiable model configurations with
    zero silent model fallback.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_PRODUCTION_MODEL_ID,
        checkpoint_override: Optional[str] = None,
        device: Optional[str] = None,
    ):
        if model_id not in MODEL_PROFILES:
            raise ModelCheckpointError(
                f"Unknown model_id '{model_id}'. Valid profiles: {sorted(MODEL_PROFILES.keys())}"
            )

        self.profile = MODEL_PROFILES[model_id]
        self.model_id = model_id
        self.checkpoint = checkpoint_override if checkpoint_override is not None else self.profile.checkpoint
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.processor = None
        self.model = None
        self.status = "UNLOADED"
        self._load_strictly()

    def _load_strictly(self):
        # Enforce strict existence check whenever a local checkpoint is expected or overridden
        if self.profile.is_local_checkpoint or (
            self.checkpoint != self.profile.checkpoint and not self.checkpoint.startswith("microsoft/")
        ):
            if not os.path.exists(self.checkpoint):
                raise ModelCheckpointError(
                    f"Required checkpoint for model '{self.model_id}' not found at '{self.checkpoint}'. "
                    "Silent fallback to another model is disabled."
                )

        try:
            if self.model_id == "crnn_ctc_baseline":
                if not os.path.isfile(self.checkpoint):
                    raise ModelCheckpointError(f"CRNN checkpoint file not found: '{self.checkpoint}'")
                crnn = CRNN().to(self.device)
                state_dict = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
                crnn.load_state_dict(state_dict, strict=True)
                crnn.eval()
                self.model = crnn
            else:
                if self.profile.is_local_checkpoint:
                    req_file = os.path.join(self.checkpoint, "model.safetensors")
                    if not os.path.isdir(self.checkpoint) or not os.path.exists(req_file):
                        raise ModelCheckpointError(
                            f"Local TrOCR directory '{self.checkpoint}' is missing or incomplete."
                        )
                    self.processor = TrOCRProcessor.from_pretrained(self.checkpoint)
                    self.model = VisionEncoderDecoderModel.from_pretrained(self.checkpoint).to(self.device)
                else:
                    self.processor = TrOCRProcessor.from_pretrained(self.checkpoint)
                    self.model = VisionEncoderDecoderModel.from_pretrained(
                        self.checkpoint, use_safetensors=True
                    ).to(self.device)
                self.model.eval()
            self.status = "READY"
        except ModelCheckpointError:
            raise
        except Exception as exc:
            raise ModelCheckpointError(
                f"Failed to load model '{self.model_id}' from '{self.checkpoint}': {exc}"
            ) from exc

    def metadata(self) -> Dict:
        return {
            "model_id": self.model_id,
            "architecture": self.profile.architecture,
            "checkpoint": self.checkpoint,
            "is_local_checkpoint": self.profile.is_local_checkpoint,
            "preprocessing_mode": self.profile.preprocessing_mode,
            "device": str(self.device).upper(),
            "status": self.status,
            "description": self.profile.description,
        }

    def infer_crop(self, img_input) -> OCRInferenceResult:
        """
        Runs OCR inference on an OpenCV BGR array or PIL Image and extracts genuine
        sequence token probabilities from model logits.
        """
    def infer_crop(self, img_input, num_beams: int = 1, apply_line_aspect_pad: bool = False) -> OCRInferenceResult:
        if isinstance(img_input, Image.Image):
            pil_img = img_input.convert("RGB")
        elif isinstance(img_input, np.ndarray):
            if img_input.size == 0:
                return OCRInferenceResult(
                    model_id=self.model_id,
                    checkpoint=self.checkpoint,
                    raw_text="",
                    normalized_text="",
                    mean_token_probability=0.0,
                    min_token_probability=0.0,
                    decoding_mode="empty",
                    warnings=["Empty image crop passed to OCR engine."],
                )
            if img_input.ndim == 2:
                rgb = cv2.cvtColor(img_input, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(img_input[:, :, :3], cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
        else:
            raise ValueError("Unsupported image input type for UnifiedOCREngine.infer_crop()")

        warnings_list: List[str] = []

        if self.model_id == "crnn_ctc_baseline":
            tensor = crnn_transform(pil_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                log_probs = self.model(tensor)  # (T=32, 1, C)
                log_probs = self.model(tensor)
                decoded = ctc_decode(log_probs)
                raw_text = decoded[0].strip() if decoded else ""
                max_lp, max_idx = torch.max(log_probs[:, 0, :], dim=-1)  # (32,)
                max_lp, max_idx = torch.max(log_probs[:, 0, :], dim=-1)
                non_blank = max_lp[max_idx != 0]
                used_lp = non_blank if non_blank.numel() > 0 else max_lp
                mean_p = float(torch.exp(used_lp.mean()).item())
                min_p = float(torch.exp(used_lp.min()).item())
            warnings_list.append("CRNN baseline supports 42-char Bangladeshi alphabet only (no digits 0-9).")
            return OCRInferenceResult(
                model_id=self.model_id,
                checkpoint=self.checkpoint,
                raw_text=raw_text,
                normalized_text=normalize_ocr_transcription(raw_text),
                mean_token_probability=round(mean_p, 4),
                min_token_probability=round(min_p, 4),
                decoding_mode="ctc_greedy",
                warnings=warnings_list,
            )

        # TrOCR inference with genuine token probabilities
        if apply_line_aspect_pad and self.model_id == "trocr_base_handwritten":
            pil_img = pad_for_trocr_line_aspect(pil_img)

        pv = self.processor(pil_img, return_tensors="pt").pixel_values.to(self.device)
        beams = max(1, int(num_beams))
        with torch.no_grad():
            gen = self.model.generate(
                pv,
                max_new_tokens=22,
                num_beams=beams,
                early_stopping=(beams > 1),
                return_dict_in_generate=True,
                output_scores=True,
            )
            raw_text = self.processor.batch_decode(gen.sequences, skip_special_tokens=True)[0].strip()

            step_lps = [F.log_softmax(s, dim=-1) for s in gen.scores]
            seq_tokens = gen.sequences[0, 1:]
            tok_probs: List[float] = []
            for t_idx in range(min(len(step_lps), seq_tokens.shape[0])):
                tok_id = int(seq_tokens[t_idx].item())
                if tok_id == self.processor.tokenizer.pad_token_id:
                    break
                lp = float(step_lps[t_idx][0, tok_id].item())
                tok_probs.append(math.exp(lp))
                if tok_id == self.processor.tokenizer.eos_token_id:
                    break
            if beams > 1 and hasattr(gen, "sequences_scores") and gen.sequences_scores is not None:
                seq_prob = round(float(torch.exp(gen.sequences_scores[0]).item()), 4)
                mean_prob = seq_prob
                min_prob = seq_prob
            else:
                step_lps = [F.log_softmax(s, dim=-1) for s in gen.scores]
                seq_tokens = gen.sequences[0, 1:]
                tok_probs: List[float] = []
                for t_idx in range(min(len(step_lps), seq_tokens.shape[0])):
                    tok_id = int(seq_tokens[t_idx].item())
                    if tok_id == self.processor.tokenizer.pad_token_id:
                        break
                    lp = float(step_lps[t_idx][0, tok_id].item())
                    tok_probs.append(math.exp(lp))
                    if tok_id == self.processor.tokenizer.eos_token_id:
                        break
                mean_prob = round(float(np.mean(tok_probs)), 4) if tok_probs else 0.0
                min_prob = round(float(np.min(tok_probs)), 4) if tok_probs else 0.0

        mean_prob = round(float(np.mean(tok_probs)), 4) if tok_probs else 0.0
        min_prob = round(float(np.min(tok_probs)), 4) if tok_probs else 0.0
        norm_text = normalize_ocr_transcription(raw_text)

        if mean_prob < 0.50:
            warnings_list.append(f"احتمالية قراءة الحروف منخفضة ({mean_prob:.2f})؛ قد يكون الخط غير واضح.")

        return OCRInferenceResult(
            model_id=self.model_id,
            checkpoint=self.checkpoint,
            raw_text=raw_text,
            normalized_text=norm_text,
            mean_token_probability=mean_prob,
            min_token_probability=min_prob,
            decoding_mode=f"beam_{beams}" if beams > 1 else "greedy",
            warnings=warnings_list,
        )
