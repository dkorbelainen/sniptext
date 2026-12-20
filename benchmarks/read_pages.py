"""Compare readers on real pages: the share of regions read without a single error, CER, time.

    read_pages.py tesseract model.onnx            # the dev sites
    read_pages.py tesseract model.onnx --split real_web
    read_pages.py tesseract model.onnx+tesseract  # Tesseract where the model is not certain

The "pages" and "languages" splits hold the test sites. Read them once, when nothing is
left to tune.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from loguru import logger
from PIL import Image

from benchmarks.evaluate import paired
from benchmarks.metrics import cer, normalize_text

_DATA = Path(__file__).resolve().parent / "data"
SPLITS = ("pages_dev", "real_web", "languages_dev", "pages", "languages")
# The Tesseract model of each language, as its user would set it.
LANGUAGES = {
    "de": "deu", "fr": "fra", "es": "spa", "it": "ita", "pt": "por", "pl": "pol", "cs": "ces",
    "tr": "tur", "uk": "ukr+eng", "be": "bel+eng", "bg": "bul+eng", "sr": "srp_latn+srp",
    "kk": "kaz+eng",
}  # fmt: skip


def load(split: str) -> list[dict]:
    source = {"real_web": "realweb"}.get(split, split.split("_")[0])
    samples = json.loads((_DATA / source / "manifest.json").read_text(encoding="utf-8"))
    return [sample for sample in samples if sample["split"] == split]


def reader(name: str):
    """A function from an image and its language to the text."""
    from sniptext.pipelines import DEFAULT, recognize

    def tesseract(image: Image.Image, lang: str) -> str:
        return recognize(DEFAULT, image, LANGUAGES.get(lang, "eng+rus"))[0]

    if name == "tesseract":
        return tesseract
    from sniptext.recognizer import CONFIDENT, LineReader

    path, _, fallback = name.partition("+")
    model = LineReader(path)

    def read(image: Image.Image, lang: str) -> str:
        text, certainty = model.read(image)
        return tesseract(image, lang) if fallback and certainty < CONFIDENT else text

    return read


def errors(texts: list[str], samples: list[dict]) -> np.ndarray:
    """CER per region, clipped at 1."""
    pairs = zip(texts, samples)
    return np.array([min(cer(normalize_text(t), normalize_text(s["gt"])), 1.0) for t, s in pairs])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readers", nargs="+", help="tesseract or the path of an ONNX model")
    parser.add_argument("--split", default="pages_dev", choices=SPLITS)
    args = parser.parse_args()
    logger.remove()
    samples = load(args.split)
    sites = np.array([sample["text_id"] for sample in samples])
    kinds = np.array([f"{sample['lang']}/{sample['content']}" for sample in samples])
    first = None
    for name in args.readers:
        read, texts, seconds = reader(name), [], []
        for sample in samples:
            with Image.open(sample["path"]) as opened:
                image = opened.convert("RGB")
            start = time.perf_counter()
            texts.append(read(image, sample["lang"]))
            seconds.append(time.perf_counter() - start)
        error = errors(texts, samples)
        wrong = (error > 0).astype(float)
        print(
            f"{Path(name).name}: n {len(samples)}, exact {1 - wrong.mean():.3f}, "
            f"CER {error.mean():.4f}, median {np.median(seconds) * 1000:.0f} ms"
        )
        for kind in np.unique(kinds):
            mask = kinds == kind
            print(f"  {kind}: n {mask.sum()}, exact {1 - wrong[mask].mean():.3f}")
        if first is None:
            first = wrong
        else:
            mean, low, high = paired(first, wrong, sites)
            print(f"  exact against {args.readers[0]}: {mean:+.3f} [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    main()
