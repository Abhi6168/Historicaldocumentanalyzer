
import math
import re
import time
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class OCRModel:
    def __init__(self):
        self._processor = None
        self._model = None
        self._load_error = None
        self._model_name = "microsoft/trocr-base-handwritten"
        self.batch_size = 4

    @property
    def model_name(self):
        return self._model_name

    def _ensure_model_loaded(self):
        if self._processor is not None and self._model is not None:
            return

        from transformers import (
            TrOCRProcessor,
            VisionEncoderDecoderModel
        )

        checkpoint = self._model_name

        try:
            self._processor = TrOCRProcessor.from_pretrained(
                checkpoint,
                local_files_only=True
            )

            self._model = VisionEncoderDecoderModel.from_pretrained(
                checkpoint,
                local_files_only=True
            )

        except Exception:
            self._processor = TrOCRProcessor.from_pretrained(
                checkpoint
            )

            self._model = VisionEncoderDecoderModel.from_pretrained(
                checkpoint
            )

        self._model.eval()
        self._load_error = None

        logger.info("TrOCR model loaded successfully")

    def _preprocess_crop(
        self,
        crop: Union[np.ndarray, Image.Image]
    ) -> Image.Image:

        if isinstance(crop, Image.Image):
            crop_bgr = cv2.cvtColor(
                np.array(crop),
                cv2.COLOR_RGB2BGR
            )
        else:
            crop_bgr = crop

        if (
            crop_bgr is None
            or crop_bgr.size == 0
            or crop_bgr.shape[0] == 0
            or crop_bgr.shape[1] == 0
        ):
            return Image.new(
                "RGB",
                (100, 32),
                color=(255, 255, 255)
            )

        gray = cv2.cvtColor(
            crop_bgr,
            cv2.COLOR_BGR2GRAY
        )

        p_low, p_high = np.percentile(gray, (1, 99))

        stretched = np.clip(
            (gray - p_low)
            * (255.0 / max(p_high - p_low, 1.0)),
            0,
            255
        ).astype(np.uint8)

        blur = cv2.GaussianBlur(
            stretched,
            (0, 0),
            1.2
        )

        sharpened = cv2.addWeighted(
            stretched,
            1.3,
            blur,
            -0.3,
            0
        )

        return Image.fromarray(
            cv2.cvtColor(
                sharpened,
                cv2.COLOR_GRAY2RGB
            )
        )

    @torch.inference_mode()
    def _generate_batch(self, pil_images):

        pixel_values = self._processor(
            images=pil_images,
            return_tensors="pt"
        ).pixel_values

        pixel_values = pixel_values.to(self._model.device)

        outputs = self._model.generate(
            pixel_values,
            num_beams=4,
            early_stopping=True,
            max_new_tokens=64,
            return_dict_in_generate=True,
            output_scores=True
        )

        decoded_texts = self._processor.batch_decode(
            outputs.sequences,
            skip_special_tokens=True
        )

        transition_scores = self._model.compute_transition_scores(
            outputs.sequences,
            outputs.scores,
            outputs.beam_indices,
            normalize_logits=True
        )

        token_ids = outputs.sequences[
            :, -transition_scores.shape[1]:
        ]

        special_ids = set(
            self._processor.tokenizer.all_special_ids
        )

        results = []

        for idx, raw_text in enumerate(decoded_texts):

            clean_text = _format_punctuation(
                raw_text.strip()
            )

            valid_scores = []

            for token_id, score in zip(
                token_ids[idx].tolist(),
                transition_scores[idx].tolist()
            ):
                if (
                    token_id not in special_ids
                    and math.isfinite(score)
                ):
                    valid_scores.append(score)

            if valid_scores and clean_text:
                confidence = math.exp(
                    sum(valid_scores) / len(valid_scores)
                )
            else:
                confidence = 0.0

            confidence = max(
                0.0,
                min(1.0, confidence)
            )

            results.append({
                "text": clean_text,
                "confidence": round(confidence, 3)
            })

        return results

    def _predict_lines_trocr(
        self,
        detected_lines: List[Dict[str, Any]]
    ):

        results = []

        for start in range(
            0,
            len(detected_lines),
            self.batch_size
        ):

            batch = detected_lines[
                start:start + self.batch_size
            ]

            pil_images = [
                self._preprocess_crop(
                    line.get("crop_image")
                )
                for line in batch
            ]

            predictions = self._generate_batch(
                pil_images
            )

            for idx, (line, prediction) in enumerate(
                zip(batch, predictions)
            ):

                results.append({
                    "line_id": line.get(
                        "line_id",
                        start + idx + 1
                    ),
                    "bbox": line.get(
                        "bbox",
                        [0, 0, 0, 0]
                    ),
                    "text": prediction["text"],
                    "confidence": prediction["confidence"]
                })

        confidences = [
            line["confidence"]
            for line in results
        ]

        avg_conf = (
            sum(confidences) / len(confidences)
            if confidences else 0.0
        )

        return results, round(avg_conf, 3)

    def _predict_single_trocr(self, image_path):

        with Image.open(image_path) as image:
            pil_img = self._preprocess_crop(
                image.convert("RGB")
            )

        prediction = self._generate_batch(
            [pil_img]
        )[0]

        return (
            prediction["text"],
            prediction["confidence"]
        )

    def predict(
        self,
        image_path: Path,
        detected_lines: Optional[
            List[Dict[str, Any]]
        ] = None
    ) -> Dict[str, Any]:

        started = time.perf_counter()

        try:
            self._ensure_model_loaded()

            if detected_lines:
                line_results, overall_conf = (
                    self._predict_lines_trocr(
                        detected_lines
                    )
                )

            else:
                text, confidence = (
                    self._predict_single_trocr(
                        image_path
                    )
                )

                line_results = [{
                    "line_id": 1,
                    "bbox": [0, 0, 0, 0],
                    "text": text,
                    "confidence": confidence
                }]

                overall_conf = confidence

        except Exception as exc:
            self._load_error = str(exc)

            logger.exception("OCR inference failed")

            raise RuntimeError(
                "OCR prediction failed"
            ) from exc

        valid_lines = [
            line["text"]
            for line in line_results
            if line.get("text")
        ]

        full_text = "\n".join(valid_lines).strip()

        words = []

        for line in line_results:
            for word in line["text"].split():

                word = word.strip(".,;:")

                if word:
                    words.append({
                        "word": word,
                        "confidence": line["confidence"],
                        "confidence_scope": "line"
                    })

        processing_time = (
            time.perf_counter() - started
        )

        return {
            "text": full_text or "No handwriting detected",
            "full_text": full_text or "No handwriting detected",
            "num_lines": len(line_results),
            "lines": line_results,
            "confidence": round(overall_conf, 3),
            "processing_time": round(processing_time, 3),
            "model": f"OCR prediction ({self._model_name})",
            "words": words
        }


def _format_punctuation(text: str) -> str:

    text = re.sub(r'\s+([,.:;?!])', r'\1', text)
    text = re.sub(r'(["\'\(])\s+', r'\1', text)
    text = re.sub(r'\s+(["\'\)])', r'\1', text)
    text = re.sub(r'\s{2,}', ' ', text)

    return text.strip()


ocr_model = OCRModel()
