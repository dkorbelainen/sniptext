"""OCR engine: the bundled line recogniser, with Tesseract behind it."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image, ImageStat

from .analyzer import ImageAnalyzer
from .config import Config
from .pipelines import DEFAULT, LARGE_IMAGE, MAX_ROUTED_PIXELS, Pipeline, recognize
from .recognizer import CONFIDENT, LineReader
from .router import Router

MODEL = Path(__file__).parent / "data" / "recognizer.onnx"
# Tesseract codes of the languages the bundled model was trained on.
MODEL_LANGUAGES = frozenset(
    "eng rus deu fra spa ita por pol ces tur ukr bel bul srp srp_latn kaz".split()
)
# Tesseract set to another language than the text reads garbage, at a word confidence below this.
_TRUSTED = 0.7


class OCRError(RuntimeError):
    """Tesseract could not run."""


class OCREngine:
    """Reads with the bundled model and asks Tesseract where the model is not certain.

    Languages the model does not know, and `engine: tesseract`, go to Tesseract alone,
    with the pipeline the router picks for each image.
    """

    def __init__(self, config: Config):
        self.config = config
        self.router = Router(time_weight=config.router_time_weight)
        self._analyzer = ImageAnalyzer()
        self._loading: Future[LineReader] | None = None
        if config.engine == "auto" and MODEL_LANGUAGES.issuperset(config.ocr_language.split("+")):
            # Loads while the user selects the region.
            pool = ThreadPoolExecutor(1)
            self._loading = pool.submit(LineReader, MODEL)
            pool.shutdown(wait=False)
        else:
            self._check_tesseract()

    def _check_tesseract(self) -> None:
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
        except Exception as e:
            raise OCRError(
                "Tesseract is not available. Install it, for example: "
                "sudo pacman -S tesseract tesseract-data-eng"
            ) from e
        self._check_languages()
        logger.info(f"OCR language: {self.config.ocr_language}")

    def _check_languages(self) -> None:
        """Tesseract drops a language whose data is missing and reads on without it; say so."""
        import pytesseract

        try:
            installed = set(pytesseract.get_languages(config=""))
        except Exception as e:
            logger.debug(f"Could not list Tesseract languages: {e}")
            return
        missing = [code for code in self.config.ocr_language.split("+") if code not in installed]
        if missing:
            raise OCRError(
                f"Tesseract language data missing for: {', '.join(missing)}. Install it "
                f"(for example tesseract-data-{missing[0]}) or change ocr_language."
            )

    def recognize(self, image: "np.ndarray | Image.Image") -> str:
        """Recognise the text in an image. Raises OCRError when nothing can read it."""
        if isinstance(image, np.ndarray) and image.size == 0:
            return ""
        prepared = self._prepare_image(image)
        if prepared.width == 0 or prepared.height == 0:
            return ""
        reader = self._reader()
        text, pipeline = self._read(reader, prepared) if reader else self._route(prepared)
        if not text:
            logger.debug("No text recognized")
            return ""
        logger.info(f"Recognized text: {len(text)} characters (pipeline: {pipeline})")
        return text

    def _reader(self) -> LineReader | None:
        if self._loading is None:
            return None
        try:
            return self._loading.result()
        except Exception as e:
            logger.warning(f"The bundled model could not be loaded ({e}); using Tesseract")
            self._loading = None
            self._check_tesseract()
            return None

    def _read(self, reader: LineReader, image: Image.Image) -> tuple[str, str]:
        """Text and what read it: the model, or Tesseract where it does better."""
        text, certainty = reader.read(image)
        if certainty >= CONFIDENT:
            return text, "model"
        large = image.width * image.height > MAX_ROUTED_PIXELS
        try:
            self._check_tesseract()
            other, confidences = self._run_fixed(LARGE_IMAGE if large else DEFAULT, image)
        except OCRError as e:
            logger.debug(f"No second reading: {e}")
            return text, "model"
        words = [confidence for line in confidences for confidence in line]
        if words and sum(words) / len(words) >= _TRUSTED:
            return other, "tesseract"
        return text, "model"

    def _run_fixed(self, pipeline: Pipeline, image: Image.Image) -> tuple[str, list[list[float]]]:
        """A pass with nothing to fall back on: its failure is the capture's failure."""
        try:
            return recognize(pipeline, image, self.config.ocr_language)
        except Exception as e:
            raise OCRError(f"Tesseract failed: {e}") from e

    def _run_other(self, pipeline: Pipeline, image: Image.Image) -> str:
        """Text of a non-default pipeline; empty when it fails, so the default takes over."""
        try:
            return recognize(pipeline, image, self.config.ocr_language)[0]
        except Exception as e:
            logger.warning(
                f"Pipeline {pipeline.name} failed ({e}); using {self.router.default.name}"
            )
            return ""

    def _choose(self, image: Image.Image, first_conf: list[list[float]] | None = None) -> Pipeline:
        try:
            return self.router.choose(self._analyzer.extract_features(image), first_conf)
        except Exception as e:
            logger.warning(f"Routing failed ({e}); using {self.router.default.name}")
            return self.router.default

    def _route(self, image: Image.Image) -> tuple[str, str]:
        """Text and the name of the pipeline that produced it."""
        if image.width * image.height > MAX_ROUTED_PIXELS:
            return self._run_fixed(LARGE_IMAGE, image)[0], LARGE_IMAGE.name
        default = self.router.default
        if not (self.config.routing and self.router.available):
            return self._run_fixed(default, image)[0], default.name
        if self.router.policy == "cascade":
            first_text, first_conf = self._run_fixed(default, image)
            chosen = self._choose(image, first_conf)
            text = "" if chosen == default else self._run_other(chosen, image)
            return (text, chosen.name) if text else (first_text, default.name)
        chosen = self._choose(image)
        text = "" if chosen == default else self._run_other(chosen, image)
        return (text, chosen.name) if text else (self._run_fixed(default, image)[0], default.name)

    def _prepare_image(self, image: "np.ndarray | Image.Image") -> Image.Image:
        """An RGB or grayscale copy, transparency filled in, no side above max_image_size."""
        pil_image = image.copy() if isinstance(image, Image.Image) else Image.fromarray(image)
        if pil_image.mode in ("RGBA", "LA") or "transparency" in pil_image.info:
            rgba = pil_image.convert("RGBA")
            alpha = rgba.getchannel("A")
            # What is opaque is the text: put it on the backdrop it contrasts with.
            opaque = ImageStat.Stat(rgba.convert("L"), mask=alpha)
            light = bool(opaque.count[0]) and opaque.mean[0] > 127
            pil_image = Image.new("RGB", rgba.size, "black" if light else "white")
            pil_image.paste(rgba, mask=alpha)
        elif pil_image.mode not in ("RGB", "L"):
            pil_image = pil_image.convert("RGB")
        limit = self.config.max_image_size
        if max(pil_image.width, pil_image.height) > limit:
            pil_image.thumbnail((limit, limit), Image.LANCZOS)
            logger.debug(f"Image resized to {pil_image.width}x{pil_image.height}")
        return pil_image
