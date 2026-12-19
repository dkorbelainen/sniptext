import numpy as np
import pytest
from PIL import Image, ImageDraw

from sniptext.recognizer import (
    BLANK,
    CHARS,
    HEIGHT,
    cut_lines,
    decode,
    normalize_line,
    settle_script,
)


def bars(height, width, rows, level=0, background=255):
    """A page with solid "words" at the given (top, bottom) rows."""
    page = np.full((height, width), background, dtype=np.uint8)
    for top, bottom in rows:
        for left in range(20, width - 40, 30):
            page[top:bottom, left : left + 20] = level
    return page


@pytest.mark.parametrize("level,background", [(0, 255), (230, 20)])
def test_lines_are_found_on_either_theme(level, background):
    rows = [(10, 24), (34, 48), (58, 72)]
    cuts = cut_lines(bars(90, 300, rows, level, background))
    assert len(cuts) == 3
    for (left, top, right, bottom), (first, last) in zip(cuts, rows):
        assert top <= first and bottom >= last and left <= 20 and right >= 250


def test_blank_image_has_no_lines():
    assert cut_lines(np.full((50, 200), 128, dtype=np.uint8)) == []


def test_frame_is_not_text():
    image = Image.fromarray(bars(60, 400, [(22, 36)]))
    ImageDraw.Draw(image).rectangle((5, 5, 394, 54), outline=0)
    ((left, top, right, bottom),) = cut_lines(np.asarray(image))
    assert top > 10 and bottom < 50 and left > 10 and right < 390


def test_dot_of_a_letter_joins_its_line():
    page = bars(40, 200, [(15, 30)])
    page[10:13, 22:25] = 0
    assert len(cut_lines(page)) == 1


def test_sliver_of_the_next_line_is_dropped():
    assert len(cut_lines(bars(40, 300, [(10, 25), (37, 40)]))) == 1


def test_normalized_line_is_the_same_on_either_theme():
    light = bars(20, 200, [(4, 16)])
    a, b = normalize_line(light), normalize_line(255 - light)
    assert a.shape[0] == HEIGHT and a.dtype == np.float32
    np.testing.assert_allclose(a, b, atol=1e-5)
    assert a.min() == 0


def test_decode_merges_repeats_and_keeps_doubles_split_by_a_blank():
    a, b = CHARS.index("a") + 1, CHARS.index("b") + 1
    assert decode(np.array([BLANK, a, a, BLANK, a, b, b, BLANK])) == "aab"
    assert decode(np.array([BLANK, BLANK])) == ""


def test_alphabet_has_no_duplicates():
    assert len(set(CHARS)) == len(CHARS)


@pytest.mark.parametrize(
    "read,expected",
    [
        ("MБ", "МБ"),
        ("Cеть", "Сеть"),
        ("Рython", "Python"),
        ("RAMокалипсис", "RAMокалипсис"),
        ("COM", "COM"),
    ],
)
def test_lookalike_letters_take_the_alphabet_of_the_word(read, expected):
    assert settle_script(read) == expected
