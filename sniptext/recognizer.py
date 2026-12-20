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
    # Other Latin and Cyrillic alphabets. New characters go to the end: a trained model
    # knows a character by its place here.
    + "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÑÒÓÔÕÖØÙÚÛÜÝßàáâãäåæçèéêëìíîïñòóôõöøùúûüýÿ"
    + "ĄąĆćČčĎďĘęĚěĞğİıŁłŃńŇňŒœŘřŚśŞşŠšŤťŮůŸŹźŻżŽž¿¡ªº"
    + "ІіЇїЄєҐґЎўЂђЈјЉљЊњЋћЏџӘәҒғҚқҢңӨөҰұҮүҺһ"
    + "™†‹›²³′₴₸−¶"
)
BLANK = 0
_RULE = 64
_TILE = 12
# Below this mean certainty of the characters a capture is better left to Tesseract.
CONFIDENT = 0.95


def normalize_line(gray: np.ndarray) -> np.ndarray:
    """A (HEIGHT, width) float32 line: background 0, ink up to 1 on either theme."""
    height, width = gray.shape
    target = int(np.clip(round(width * HEIGHT / height), STRIDE * 2, MAX_WIDTH))
    image = Image.fromarray(gray).resize((target, HEIGHT), Image.BILINEAR)
    values = np.asarray(image, dtype=np.float32)
    ink = np.abs(values - np.median(values))
    return ink / max(float(np.percentile(ink, 99.5)), 8.0)


def _written(best: np.ndarray) -> np.ndarray:
    """The steps of a greedy CTC path that write a character: no repeats, no blanks."""
    return np.flatnonzero((best != BLANK) & (best != np.concatenate(([BLANK], best[:-1]))))


def decode(best: np.ndarray) -> str:
    return "".join(CHARS[best[k] - 1] for k in _written(best))


_LATIN_TWINS = "ABCEHKMOPTXaceopxyIiJjËëÏï"
_CYRILLIC_TWINS = "АВСЕНКМОРТХасеорхуІіЈјЁёЇї"
_TO_CYRILLIC = str.maketrans(_LATIN_TWINS, _CYRILLIC_TWINS)
_TO_LATIN = str.maketrans(_CYRILLIC_TWINS, _LATIN_TWINS)


def _scripts(text: str) -> tuple[bool, bool]:
    """Whether *text* has letters that only Latin has, and letters that only Cyrillic has."""
    latin = any(c.isalpha() and c < "\u0250" and c not in _LATIN_TWINS for c in text)
    cyrillic = any("\u0400" <= c <= "\u052f" and c not in _CYRILLIC_TWINS for c in text)
    return latin, cyrillic


def settle_script(text: str) -> str:
    """Letters that look alike take the alphabet of the letters that do not.

    "MБ" with a Latin M becomes Cyrillic. A word with telling letters of both
    alphabets, such as "RAMокалипсис", is left as it was read. A word of look-alikes
    only, such as "A", follows a text that is all Latin. In a Cyrillic text it does so
    in lower case only: "IT" and "COM" are common there.
    """
    whole = _scripts(text)

    def settle(word: str) -> str:
        latin, cyrillic = _scripts(word)
        if not latin and not cyrillic:
            latin, cyrillic = whole
            if cyrillic and not word.islower():
                return word
        if latin == cyrillic:
            return word
        return word.translate(_TO_LATIN if latin else _TO_CYRILLIC)

    return "".join(settle(word) for word in re.split(r"([\W\d_]+)", text))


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


def _read_boxes(gray: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """Inside a filled box, such as inline code or a selected word, ink is what differs from
    the fill. Measured against the page the whole box is ink, letters and all."""
    boxes: list[list[int]] = []
    growing: list[list[int]] = []
    for y in range(ink.shape[0]):
        runs = [run for run in _runs(ink[y]) if run[1] - run[0] > _RULE]
        still = []
        for left, right in runs:
            # Rounded corners: the first rows of a box are a little shorter.
            same = [b for b in growing if abs(b[0] - left) <= 12 and abs(b[2] - right) <= 12]
            if same:
                box = same[0]
                box[0], box[2], box[3] = min(box[0], left), max(box[2], right), y + 1
            else:
                box = [left, y, right, y + 1]
                boxes.append(box)
            still.append(box)
        growing = still
    out = ink.copy()
    for left, top, right, bottom in boxes:
        if bottom - top < 10:
            continue
        part = gray[top:bottom, left:right].astype(np.int16)
        fill = int(np.bincount(part.ravel(), minlength=256).argmax())
        # A photograph has no fill.
        if (np.abs(part - fill) <= 4).mean() > 0.45:
            out[top:bottom, left:right] = np.abs(part - fill) > 28
    return out


def _drop_rules(ink: np.ndarray) -> np.ndarray:
    """Remove table rules, frames and underlines: straight runs longer than any dash."""
    out = ink.copy()
    ends: dict[int, list[int]] = {}
    corners = []
    for y in range(ink.shape[0]):
        for start, end in _runs(ink[y]):
            if end - start > _RULE:
                out[y, start:end] = False
                for x in (start, end):
                    ends.setdefault(x // 8, []).append(y)
                    corners.append((y, x))
    # The sides of a frame start where its top ends; rounded corners reach a few pixels out.
    for x, rows in ends.items():
        top, bottom = min(rows), max(rows) + 1
        if bottom - top > 12:
            left = max(0, x * 8 - 8)
            side = ink[top:bottom, left : x * 8 + 16].mean(axis=0) > 0.75
            out[top:bottom, left + np.flatnonzero(side)] = False
    # Rounded corners and the stubs between double rules are left; together they look like a line.
    for y, x in corners:
        out[max(0, y - 5) : y + 6, max(0, x - 5) : x + 6] = False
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


def _drop_pictures(ink: np.ndarray) -> np.ndarray:
    """Clear photos and covers that stand beside the text: they would join its lines.

    A picture is a solid block of pixels that differ from the background; even large bold
    letters have gaps between them. One that takes over half of the width may lie under the
    text, so it stays.
    """
    height, width = ink.shape
    rows, columns = height // _TILE, width // _TILE
    if min(rows, columns) < 3:
        return ink
    tiles = ink[: rows * _TILE, : columns * _TILE].reshape(rows, _TILE, columns, _TILE)
    todo = {(int(y), int(x)) for y, x in np.argwhere(tiles.mean(axis=(1, 3)) > 0.5)}
    out = ink.copy()
    while todo:
        queue = [todo.pop()]
        block = []
        while queue:
            y, x = queue.pop()
            block.append((y, x))
            near = {(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)} & todo
            todo -= near
            queue += near
        ys, xs = zip(*block)
        tall, wide = max(ys) - min(ys) + 1, max(xs) - min(xs) + 1
        if min(tall, wide) < 3 or len(block) < 0.4 * tall * wide or wide * 2 > columns:
            continue
        top, bottom = max(0, (min(ys) - 1) * _TILE), (max(ys) + 2) * _TILE
        left, right = min(xs) * _TILE, (max(xs) + 1) * _TILE
        # The edge lies inside a tile: follow the ink to the gap before the text.
        used = ink[top:bottom].any(axis=0)
        while left > 0 and used[left - 1]:
            left -= 1
        while right < width and used[right]:
            right += 1
        inside = ink[min(ys) * _TILE : (max(ys) + 1) * _TILE, left:right]
        filled = np.flatnonzero(inside.any(axis=0))
        solid = inside.mean() > 0.5 and filled.size > 0.97 * (np.ptp(filled) + 1)
        if solid and (right - left) * 2 <= width:
            out[top:bottom, left:right] = False
    return out


def _column_rules(cell: np.ndarray) -> list[tuple[int, int, int]]:
    """(left, right, level to paint with) of the thin columns of one level in a row of cells."""
    middle = cell[cell.shape[0] // 2].astype(np.int16)
    steady = (np.abs(cell - middle) <= 6).mean(axis=0) >= 0.9
    breaks = np.flatnonzero(~steady[1:] | ~steady[:-1] | (np.abs(np.diff(middle)) > 4)) + 1
    starts = [0, *breaks.tolist()]
    parts = [(a, b) for a, b in zip(starts, [*starts[1:], cell.shape[1]]) if steady[a]]
    out = []
    for k, (left, right) in enumerate(parts):
        if right - left > 6:
            continue
        # The background is the widest part on each side; text may leave one side without any.
        before = [(min(b - a, 14), a) for a, b in parts[max(0, k - 4) : k] if b > left - 14]
        after = [(min(b - a, 14), a) for a, b in parts[k + 1 : k + 5] if a < right + 14]
        levels = [
            int(middle[max(side)[1]]) for side in (before, after) if side and max(side)[0] > 1
        ]
        gaps = [int(middle[left]) - level for level in levels]
        # Between two backgrounds lies the soft edge of a panel, not a rule.
        if gaps and (min(gaps) > 6 or max(gaps) < -6):
            out.append((left, right, levels[0]))
    return out


def drop_columns(gray: np.ndarray) -> np.ndarray:
    """Paint over the vertical rules of a table: they read as "|" and join its rows.

    A column rule runs without a gap from one horizontal rule to the next or to the edge of
    the capture. A letter does so only where the capture cuts through the text.
    """
    ink = _ink(gray)
    height = gray.shape[0]
    wide = np.flatnonzero(ink.sum(axis=1) > _RULE).tolist()
    rules = [y for y in wide if max(end - start for start, end in _runs(ink[y])) > _RULE]
    rules = [-1, *rules, height]
    out = gray.copy()
    for k, (top, bottom) in enumerate(zip(rules, rules[1:])):
        if bottom - top <= 16:
            continue
        found = _column_rules(gray[top + 1 : bottom])
        if top == -1 or bottom == height:
            rest = ink[top + 1 : bottom].copy()
            for left, right, _ in found:
                rest[:, max(0, left - 1) : right + 1] = False
            if rest.any(axis=1).mean() > 0.9:
                continue
        # Between double rules the column goes on.
        first, last = k, k + 1
        while first > 0 and rules[first] - rules[first - 1] <= 16:
            first -= 1
        while last < len(rules) - 1 and rules[last + 1] - rules[last] <= 16:
            last += 1
        for left, right, level in found:
            for above, below in zip(rules[first:last], rules[first + 1 : last + 1]):
                out[above + 1 : below, left:right] = level
    return out


def cut_lines(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """(left, top, right, bottom) of each text line, top to bottom."""
    ink = _drop_rules(_drop_pictures(_read_boxes(gray, _ink(gray))))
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

    def read_line(self, gray: np.ndarray) -> tuple[str, np.ndarray]:
        """The text and how certain the network was of each character it wrote."""
        line = normalize_line(gray)
        width = -(-line.shape[1] // 16) * 16
        batch = np.zeros((1, 1, HEIGHT, width), dtype=np.float32)
        batch[0, 0, :, : line.shape[1]] = line
        logits = self._session.run(None, {"line": batch})[0][0]
        best = logits.argmax(axis=-1)
        certainty = 1 / np.exp(logits - logits.max(axis=-1, keepdims=True)).sum(axis=-1)
        return " ".join(settle_script(decode(best)).split()), certainty[_written(best)]

    def read(self, image: Image.Image) -> tuple[str, float]:
        """The text and the mean certainty of its characters, 0 when nothing was read."""
        gray = drop_columns(np.asarray(image.convert("L")))
        lines = [self.read_line(gray[t:b, left:right]) for left, t, right, b in cut_lines(gray)]
        certainty = np.concatenate([c for _, c in lines]) if lines else np.zeros(0)
        text = "\n".join(text for text, _ in lines if text)
        return text, float(certainty.mean()) if certainty.size else 0.0
