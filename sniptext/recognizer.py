"""Line recogniser input and output: what the training and the app must do alike."""

from __future__ import annotations

import re

import numpy as np
from PIL import Image

HEIGHT = 32
STRIDE = 4
MAX_WIDTH = 2400
_PUNCTUATION = "«»—–“”„‘’…№•·×→←↑↓°€£₽§©®±≤≥≠"
CHARS = (
    "".join(chr(c) for c in range(32, 127))
    + "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    + _PUNCTUATION
)
BLANK = 0
_RULE = 64


def normalize_line(gray: np.ndarray) -> np.ndarray:
    """A (HEIGHT, width) float32 line: background 0, ink up to 1 on either theme."""
    height, width = gray.shape
    target = int(np.clip(round(width * HEIGHT / height), STRIDE * 2, MAX_WIDTH))
    image = Image.fromarray(gray).resize((target, HEIGHT), Image.BILINEAR)
    values = np.asarray(image, dtype=np.float32)
    ink = np.abs(values - np.median(values))
    return ink / max(float(np.percentile(ink, 99.5)), 8.0)


def decode(best: np.ndarray) -> str:
    """Greedy CTC: merge repeats, drop blanks."""
    keep = np.flatnonzero((best != BLANK) & (best != np.concatenate(([BLANK], best[:-1]))))
    return "".join(CHARS[best[k] - 1] for k in keep)


_LATIN_TWINS = "ABCEHKMOPTXaceopxy"
_CYRILLIC_TWINS = "АВСЕНКМОРТХасеорху"
_TO_CYRILLIC = str.maketrans(_LATIN_TWINS, _CYRILLIC_TWINS)
_TO_LATIN = str.maketrans(_CYRILLIC_TWINS, _LATIN_TWINS)


def settle_script(word: str) -> str:
    """Letters that look alike take the alphabet of the letters that do not.

    "MБ" with a Latin M becomes Cyrillic. A word with telling letters of both
    alphabets, such as "RAMокалипсис", is left as it was read.
    """
    latin = any(c.isascii() and c.isalpha() and c not in _LATIN_TWINS for c in word)
    cyrillic = any("\u0400" <= c <= "\u04ff" and c not in _CYRILLIC_TWINS for c in word)
    if latin == cyrillic:
        return word
    return word.translate(_TO_LATIN if latin else _TO_CYRILLIC)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _ink(gray: np.ndarray) -> np.ndarray:
    """Pixels that differ from the background around them, on either theme.

    The background is the most common level of each tile, so panels and highlighted
    words inside a capture do not count as ink.
    """
    height, width = gray.shape
    tile = 48
    out = np.zeros(gray.shape, dtype=bool)
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            part = gray[top : top + tile, left : left + tile]
            around = gray[max(0, top - 16) : top + tile + 16, max(0, left - 16) : left + tile + 16]
            level = int(np.bincount(around.ravel(), minlength=256).argmax())
            out[top : top + tile, left : left + tile] = np.abs(part.astype(np.int16) - level) > 28
    return out


def _drop_rules(ink: np.ndarray) -> np.ndarray:
    """Remove table rules, frames and underlines: straight runs longer than any dash."""
    out = ink.copy()
    ends: dict[int, list[int]] = {}
    for y in range(ink.shape[0]):
        for start, end in _runs(ink[y]):
            if end - start > _RULE:
                out[y, start:end] = False
                for x in (start, end):
                    ends.setdefault(x // 8, []).append(y)
    # The sides of a frame start where its top ends; rounded corners reach a few pixels out.
    for x, rows in ends.items():
        top, bottom = min(rows), max(rows) + 1
        if bottom - top > 12:
            left = max(0, x * 8 - 8)
            side = ink[top:bottom, left : x * 8 + 16].mean(axis=0) > 0.75
            out[top:bottom, left + np.flatnonzero(side)] = False
    out[:, ink.all(axis=0)] = False
    return out


def _split_touching(ink: np.ndarray, top: int, bottom: int) -> list[tuple[int, int]]:
    """Tightly set lines share rows where a descender meets the next line: cut at the valley."""
    height = bottom - top
    if height < 18:
        return [(top, bottom)]
    profile = ink[top:bottom].sum(axis=1)
    first, last = round(0.3 * height), round(0.7 * height)
    valley = first + int(profile[first:last].argmin())
    peak = min(profile[:valley].max(), profile[valley:].max())
    if profile[valley] > 0.2 * peak or peak < 0.3 * profile.max():
        return [(top, bottom)]
    cut = top + valley
    return _split_touching(ink, top, cut) + _split_touching(ink, cut, bottom)


def cut_lines(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(left, top, right, bottom) of each text line, top to bottom."""
    ink = _drop_rules(_ink(gray))
    bands = [(a, b) for a, b in _runs(ink.any(axis=1)) if b - a >= 2]
    if not bands:
        return []
    # The height most of the ink has: specks and frame corners must not set the scale.
    heights = np.array([b - a for a, b in bands])
    order = np.argsort(heights)
    weight = np.cumsum([ink[slice(*bands[k])].sum() for k in order])
    usual = float(heights[order][np.searchsorted(weight, weight[-1] / 2)])
    # Slivers of the neighbouring lines that the capture cut through.
    if len(bands) > 1 and bands[-1][1] == gray.shape[0] and np.ptp(bands[-1]) < 0.45 * usual:
        bands.pop()
    if len(bands) > 1 and bands[0][0] == 0 and np.ptp(bands[0]) < 0.45 * usual:
        bands.pop(0)
    merged: list[list[int]] = []
    for top, bottom in bands:
        # The dot of an "i" or an accent is a band of its own: join it to its line.
        small = bottom - top < 0.45 * usual
        if merged:
            last = merged[-1]
            last_small = last[1] - last[0] < 0.45 * usual
            if top - last[1] <= 0.25 * usual and (small or last_small):
                last[1] = bottom
                continue
        merged.append([top, bottom])
    merged = [list(piece) for band in merged for piece in _split_touching(ink, *band)]
    out = []
    for top, bottom in merged:
        columns = np.flatnonzero(ink[top:bottom].any(axis=0))
        if columns.size < 2:
            continue
        if bottom - top < min(0.45 * usual, 9):
            # The corners of a frame are small too, but far apart.
            if np.diff(columns).max() > 1.5 * usual:
                continue
            # Only dots or dashes: give them the height of a line, or they fill the whole input.
            top, bottom = round(bottom - 0.8 * usual), round(bottom + 0.2 * usual)
        pad = max(1, round(0.12 * (bottom - top)))
        out.append((max(0, int(columns[0]) - pad), max(0, top - pad),
                    min(gray.shape[1], int(columns[-1]) + 1 + pad), min(gray.shape[0], bottom + pad)))  # fmt: skip
    return out


class LineReader:
    """Cuts a capture into lines and reads each with the exported network."""

    def __init__(self, model_path, threads: int = 4):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )

    def read_line(self, gray: np.ndarray) -> str:
        line = normalize_line(gray)
        width = -(-line.shape[1] // 16) * 16
        batch = np.zeros((1, 1, HEIGHT, width), dtype=np.float32)
        batch[0, 0, :, : line.shape[1]] = line
        logits = self._session.run(None, {"line": batch})[0]
        words = re.split(r"([\W\d_]+)", decode(logits[0].argmax(axis=-1)))
        return " ".join("".join(settle_script(word) for word in words).split())

    def read(self, image: Image.Image) -> str:
        gray = np.asarray(image.convert("L"))
        texts = (self.read_line(gray[t:b, left:right]) for left, t, right, b in cut_lines(gray))
        return "\n".join(text for text in texts if text)
