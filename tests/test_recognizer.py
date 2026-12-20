import numpy as np
import pytest
from PIL import Image, ImageDraw

from sniptext.recognizer import (
    BLANK,
    CHARS,
    HEIGHT,
    cut_lines,
    decode,
    drop_columns,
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


def test_text_on_a_filled_box_is_kept():
    page = bars(80, 400, [(10, 24)])
    page[40:64, 20:220] = 200
    for left in range(30, 200, 30):
        page[45:59, left : left + 20] = 0
    cuts = cut_lines(page)
    assert len(cuts) == 2
    assert cuts[1][0] <= 30 and cuts[1][2] >= 200


def test_sliver_of_the_next_line_is_dropped():
    assert len(cut_lines(bars(40, 300, [(10, 25), (37, 40)]))) == 1


def photo(page, top, bottom, left, right):
    noise = np.random.default_rng(0).integers(0, 256, (bottom - top, right - left))
    page[top:bottom, left:right] = noise
    return page


def test_picture_beside_the_text_does_not_join_its_lines():
    rows = [(10, 24), (34, 48), (58, 72), (82, 96)]
    page = np.full((110, 500), 255, dtype=np.uint8)
    page[:, 130:] = bars(110, 370, rows)
    cuts = cut_lines(photo(page, 5, 100, 5, 110))
    assert len(cuts) == 4
    assert all(left > 110 for left, *_ in cuts)


def test_large_letters_are_not_a_picture():
    page = np.full((200, 600), 255, dtype=np.uint8)
    for left in range(100, 220, 40):
        page[40:100, left : left + 34] = 0
    page[130:144, 60:540:2] = 0
    assert len(cut_lines(page)) == 2


def test_picture_that_may_lie_under_the_text_is_kept():
    assert cut_lines(photo(np.full((110, 500), 255, dtype=np.uint8), 5, 100, 5, 400))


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
        ("Neil Н. Buchanan", "Neil H. Buchanan"),
        ("от A дo Я", "от A до Я"),
        ("перспектив IT-отрасли", "перспектив IT-отрасли"),
        ("файл A.txt", "файл A.txt"),
        ("Dinё", "Dinë"),
        ("сескендiрдi", "сескендірді"),
    ],
)
def test_lookalike_letters_take_the_alphabet_of_the_word(read, expected):
    assert settle_script(read) == expected


def table(level=200, right_cell=255):
    """One row of a bordered table; the second cell has its own background."""
    page = bars(60, 400, [(22, 36)])
    page[:, 200:][page[:, 200:] == 255] = right_cell
    page[8] = page[50] = level
    page[:, 198:200] = level
    return page


def test_column_rules_are_painted_over():
    for page in (table(), table(level=240), table(right_cell=235)):
        painted = drop_columns(page)
        assert set(np.unique(painted[9:50, 198:200])) <= {255, 235}
        ((_, top, _, bottom),) = cut_lines(painted)
        assert top >= 18 and bottom <= 40


def test_letters_are_not_column_rules():
    # A capture cut exactly to a line of capitals: "I" runs from edge to edge.
    page = np.full((20, 120), 255, dtype=np.uint8)
    page[:, 10:13] = page[:, 40:44] = page[:, 70:73] = 0
    for k in range(20):
        page[k, 44 + k : 47 + k] = 0
    assert (drop_columns(page) == page).all()
