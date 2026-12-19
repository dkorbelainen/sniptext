from urllib.parse import urlsplit

from PIL import Image, ImageDraw

from benchmarks.pages import DEV_PAGES, TEST_PAGES, is_clean, visual_lines, visual_text


def test_no_site_is_in_both_splits():
    def sites(pages):
        return {urlsplit(url).netloc for url, _ in pages}

    assert not sites(DEV_PAGES) & sites(TEST_PAGES)


def test_words_are_joined_into_the_lines_they_are_drawn_on():
    words = [["second", 0, 20, 40, 30], ["two", 35, 1, 60, 11], ["one", 0, 0, 30, 10]]
    assert visual_text(words) == "one two\nsecond"
    assert visual_lines(words)[0] == ["one two", 0, 0, 60, 11]


def test_touching_fragments_are_one_word():
    assert visual_text([["print", 0, 0, 30, 10], ["(x)", 30, 0, 45, 10]]) == "print(x)"


def test_a_line_that_is_not_drawn_is_rejected():
    image = Image.new("RGB", (100, 40), "white")
    lines = [["text", 5, 5, 60, 20]]
    assert not is_clean(lines, image)
    ImageDraw.Draw(image).rectangle((10, 8, 50, 16), fill="black")
    assert is_clean(lines, image)


def test_wrapped_cells_side_by_side_are_rejected():
    image = Image.new("L", (200, 60), 255)
    ImageDraw.Draw(image).rectangle((0, 0, 200, 8), fill=0)
    assert not is_clean([["a", 0, 0, 50, 20], ["b", 100, 10, 150, 30]], image)
