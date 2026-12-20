"""Screenshots of live web pages with line-exact ground truth: an evaluation-only slice.

Chrome opens each page as a visitor sees it. A sample is the region a user would
select: a paragraph, a code block, a list, a table. Ground truth is read from the
page itself, word by word with each word's position, so line breaks are the visible
ones. A region with a word that is covered, clipped or drawn in another place is
skipped. Pages change: the captured images, not the URLs, are the slice.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from benchmarks.synthetic import Sample

_DATA = Path(__file__).resolve().parent / "data"
PER_PAGE = 12
_VIEW_HEIGHT = 5000
SCALES = (1.0, 1.25, 1.5, 2.0)

# Sites, not pages, are split: recogniser decisions look at the dev sites only, the test
# sites are read once at the end. No site here may feed the training data.
DEV_PAGES = (
    ("https://docs.python.org/3/library/itertools.html", "en"),
    ("https://docs.python.org/3/tutorial/classes.html", "en"),
    ("https://docs.python.org/3/library/subprocess.html", "en"),
    ("https://github.com/tesseract-ocr/tesseract", "en"),
    ("https://github.com/numpy/numpy/issues", "en"),
    ("https://github.com/psf/requests", "en"),
    ("https://news.ycombinator.com/", "en"),
    ("https://www.postgresql.org/docs/current/sql-select.html", "en"),
    ("https://www.postgresql.org/docs/current/functions-json.html", "en"),
    ("https://www.theguardian.com/international", "en"),
    ("https://www.rfc-editor.org/rfc/rfc9110.html", "en"),
    ("https://kubernetes.io/docs/concepts/workloads/pods/", "en"),
    ("https://habr.com/ru/articles/", "ru"),
    ("https://habr.com/ru/hubs/python/articles/", "ru"),
    ("https://habr.com/ru/news/", "ru"),
    ("https://lenta.ru/", "ru"),
    ("https://metanit.com/python/tutorial/2.3.php", "ru"),
    ("https://metanit.com/sql/postgresql/2.1.php", "ru"),
    ("https://spbu.ru/", "ru"),
    ("https://www.consultant.ru/document/cons_doc_LAW_28399/", "ru"),
    ("https://tproger.ru/", "ru"),
)
TEST_PAGES = (
    ("https://en.wikipedia.org/wiki/Optical_character_recognition", "en"),
    ("https://en.wikipedia.org/wiki/Lake_Ladoga", "en"),
    ("https://en.wikipedia.org/wiki/Levenshtein_distance", "en"),
    ("https://en.wikipedia.org/wiki/Python_(programming_language)", "en"),
    (
        "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Array/reduce",
        "en",
    ),
    ("https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status", "en"),
    ("https://doc.rust-lang.org/book/ch04-01-what-is-ownership.html", "en"),
    ("https://doc.rust-lang.org/book/ch10-02-traits.html", "en"),
    ("https://git-scm.com/docs/git-rebase", "en"),
    ("https://git-scm.com/book/en/v2/Git-Basics-Undoing-Things", "en"),
    ("https://docs.djangoproject.com/en/5.2/topics/db/queries/", "en"),
    ("https://docs.djangoproject.com/en/5.2/ref/settings/", "en"),
    ("https://www.bbc.com/news", "en"),
    ("https://go.dev/doc/effective_go", "en"),
    ("https://www.sqlite.org/lang_select.html", "en"),
    ("https://ru.wikipedia.org/wiki/Оптическое_распознавание_символов", "ru"),
    ("https://ru.wikipedia.org/wiki/Ладожское_озеро", "ru"),
    ("https://ru.wikipedia.org/wiki/Расстояние_Левенштейна", "ru"),
    ("https://ru.wikipedia.org/wiki/Python", "ru"),
    ("https://www.rbc.ru/", "ru"),
    ("https://learn.javascript.ru/closure", "ru"),
    ("https://learn.javascript.ru/promise-basics", "ru"),
    ("https://learn.javascript.ru/array-methods", "ru"),
    ("https://www.opennet.ru/", "ru"),
    ("https://postgrespro.ru/docs/postgresql/16/sql-select", "ru"),
    ("https://postgrespro.ru/docs/postgresql/16/functions-json", "ru"),
    ("https://www.interfax.ru/", "ru"),
    ("https://ru.hexlet.io/blog", "ru"),
)
PAGES = tuple((url, lang, "pages_dev") for url, lang in DEV_PAGES) + tuple(
    (url, lang, "pages") for url, lang in TEST_PAGES
)
# The other languages of the recogniser: per language some sites to look at, others held out.
_LANGUAGE_DEV = (
    ("https://www.tagesschau.de/", "de"),
    ("https://www.francetvinfo.fr/", "fr"),
    ("https://elpais.com/", "es"),
    ("https://www.ansa.it/", "it"),
    ("https://g1.globo.com/", "pt"),
    ("https://www.money.pl/", "pl"),
    ("https://www.ceskenoviny.cz/", "cs"),
    ("https://www.hurriyet.com.tr/", "tr"),
    ("https://www.ukrinform.ua/", "uk"),
    ("https://nashaniva.com/", "be"),
    ("https://www.24chasa.bg/", "bg"),
    ("https://www.politika.rs/sr", "sr"),
    ("https://egemen.kz/", "kk"),
)
_LANGUAGE_TEST = (
    ("https://de.wikipedia.org/wiki/Ladogasee", "de"),
    ("https://www.heise.de/", "de"),
    ("https://fr.wikipedia.org/wiki/Lac_Ladoga", "fr"),
    ("https://www.developpez.com/", "fr"),
    ("https://es.wikipedia.org/wiki/Lago_Ladoga", "es"),
    ("https://www.xataka.com/", "es"),
    ("https://it.wikipedia.org/wiki/Lago_Ladoga", "it"),
    ("https://www.html.it/", "it"),
    ("https://pt.wikipedia.org/wiki/Lago_Ladoga", "pt"),
    ("https://www.rtp.pt/noticias/", "pt"),
    ("https://pl.wikipedia.org/wiki/Ładoga", "pl"),
    ("https://www.pap.pl/", "pl"),
    ("https://cs.wikipedia.org/wiki/Ladožské_jezero", "cs"),
    ("https://www.root.cz/", "cs"),
    ("https://tr.wikipedia.org/wiki/Ladoga_Gölü", "tr"),
    ("https://uk.wikipedia.org/wiki/Ладозьке_озеро", "uk"),
    ("https://dou.ua/", "uk"),
    ("https://be.wikipedia.org/wiki/Ладажскае_возера", "be"),
    ("https://bg.wikipedia.org/wiki/Ладожко_езеро", "bg"),
    ("https://www.mediapool.bg/", "bg"),
    ("https://www.rts.rs/", "sr"),
    ("https://kk.wikipedia.org/wiki/Ладога_көлі", "kk"),
    ("https://www.inform.kz/", "kk"),
)
LANGUAGE_PAGES = tuple((url, lang, "languages_dev") for url, lang in _LANGUAGE_DEV) + tuple(
    (url, lang, "languages") for url, lang in _LANGUAGE_TEST
)
SETS = {"pages": PAGES, "languages": LANGUAGE_PAGES}

# Regions of a page with the words drawn in them, read from the live DOM.
_REGIONS_JS = r"""
() => {
  const out = [];
  const nodes = document.querySelectorAll('p,pre,ul,ol,table,blockquote,h1,h2,h3,dl,tr,li');
  for (const el of nodes) {
    const box = el.getBoundingClientRect();
    if (box.width < 60 || box.width > 900 || box.height < 14 || box.height > 420) continue;
    const top = box.top + scrollY, left = box.left + scrollX;
    if (left < 0 || top < 0) continue;
    const style = getComputedStyle(el);
    let faded = style.visibility !== 'visible';
    for (let e = el; e && !faded; e = e.parentElement) faded = +getComputedStyle(e).opacity < 1;
    if (faded) continue;
    if (el.querySelector('img,svg,canvas,video,math,input,select,textarea,iframe')) continue;
    if (el.scrollWidth > el.clientWidth + 2 && el.clientWidth) continue;
    const words = [], walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    let ok = true;
    while (ok && walker.nextNode()) {
      const node = walker.currentNode, s = getComputedStyle(node.parentElement);
      if (s.textTransform !== 'none') { ok = false; break; }
      for (const m of node.data.matchAll(/\S+/g)) {
        const r = document.createRange();
        r.setStart(node, m.index); r.setEnd(node, m.index + m[0].length);
        const rects = [...r.getClientRects()].filter(q => q.width > 0 && q.height > 0);
        if (rects.length !== 1 || s.visibility !== 'visible') { ok = false; break; }
        const q = rects[0];
        if (q.left < box.left - 1 || q.right > box.right + 1 || q.top < box.top - 4 ||
            q.bottom > box.bottom + 4) { ok = false; break; }
        // Hidden menus and carousel slides keep their boxes: ask what is on top there.
        const hit = document.elementFromPoint((q.left + q.right) / 2, (q.top + q.bottom) / 2);
        if (!hit || !(hit.contains(node) || node.parentElement.contains(hit))) { ok = false; break; }
        words.push([m[0], q.left + scrollX, q.top + scrollY, q.right + scrollX, q.bottom + scrollY]);
      }
    }
    if (!ok || !words.length) continue;
    // A bullet or number is drawn but is not in the DOM text.
    const marks = [el, ...el.querySelectorAll('*')].some(e => {
      const s = getComputedStyle(e);
      const drawn = p => !['none', 'normal', '""', "''"].includes(getComputedStyle(e, p).content);
      return (s.display === 'list-item' && s.listStyleType !== 'none') || drawn('::before') || drawn('::after');
    });
    if (marks) continue;
    out.push({tag: el.tagName.toLowerCase(), box: [left, top, box.width, box.height], words});
  }
  return out;
}
"""


def visual_lines(words: list) -> list[list]:
    """[text, left, top, right, bottom] of each line as drawn, top to bottom.

    Two fragments that touch ("foo" + "(" in highlighted code) are one word on screen.
    """
    lines: list[list] = []
    for word in sorted(words, key=lambda w: (w[2] + w[4]) / 2):
        middle, height = (word[2] + word[4]) / 2, word[4] - word[2]
        if lines:
            last = lines[-1][-1]
            if abs(middle - (last[2] + last[4]) / 2) < 0.5 * min(height, last[4] - last[2]):
                lines[-1].append(word)
                continue
        lines.append([word])
    out = []
    for line in lines:
        # A non-breaking hyphen is drawn as a plain one: no reader could tell.
        line = [[w[0].replace("\u2011", "-"), *w[1:]] for w in line]
        line.sort(key=lambda w: w[1])
        text = line[0][0]
        for previous, word in zip(line, line[1:]):
            touching = word[1] - previous[3] < 0.12 * (word[4] - word[2])
            text += ("" if touching else " ") + word[0]
        _, lefts, tops, rights, bottoms = zip(*line)
        out.append([text, min(lefts), min(tops), max(rights), max(bottoms)])
    return out


def visual_text(words: list) -> str:
    return "\n".join(line[0] for line in visual_lines(words))


def is_clean(lines: list, image: Image.Image) -> bool:
    """False when a line is not drawn or when two lines share rows (wrapped table cells).

    Lines side by side have no single reading order, so no ground truth either.
    """
    for (_, _, top, _, bottom), (_, _, below, _, end) in zip(lines, lines[1:]):
        if (below + end - top - bottom) / 2 < 0.75 * min(bottom - top, end - below):
            return False
    gray = image.convert("L")
    for _, *box in lines:
        low, high = gray.crop(tuple(round(v) for v in box)).getextrema()
        if high - low < 30:
            return False
    return True


def content_kind(tag: str) -> str:
    return {"pre": "code", "table": "table", "tr": "table"}.get(tag, "text")


def pick(regions: list[dict], rng: random.Random, limit: int) -> list[dict]:
    """Up to *limit* regions that do not overlap, code and tables first."""
    pool = [r for r in regions if len(visual_text(r["words"])) >= 12]
    rng.shuffle(pool)
    pool.sort(key=lambda r: content_kind(r["tag"]) == "text")
    chosen: list[dict] = []
    for region in pool:
        x, y, w, h = region["box"]
        if all(x + w <= a or a + c <= x or y + h <= b or b + d <= y
               for a, b, c, d in (r["box"] for r in chosen)):  # fmt: skip
            kind = content_kind(region["tag"])
            if sum(content_kind(r["tag"]) == kind for r in chosen) < (limit + 1) // 2:
                chosen.append(region)
        if len(chosen) == limit:
            break
    return chosen


def _visible_regions(page) -> list[dict]:
    found = page.evaluate(_REGIONS_JS)
    return [r for r in found if r["box"][1] + r["box"][3] < _VIEW_HEIGHT - 10]


def capture(job: tuple) -> list[dict]:
    from playwright.sync_api import sync_playwright

    number, url, lang, split, out_dir, seed = job
    rng = random.Random(f"{seed}:{url}")
    scale, theme = rng.choice(SCALES), rng.choice(("light", "dark"))
    samples = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        try:
            page = browser.new_context(
                # Tall enough to need no scrolling: the text is measured where it is photographed.
                viewport={"width": 1366, "height": _VIEW_HEIGHT},
                device_scale_factor=scale,
                color_scheme=theme,
                locale="en-US" if lang == "en" else lang,
            ).new_page()
            response = page.goto(url, wait_until="domcontentloaded", timeout=25_000)
            if response is not None and response.status >= 400:
                raise RuntimeError(f"answered {response.status}")
            page.wait_for_timeout(3000)
            regions = _visible_regions(page)
            shot = page.screenshot(animations="disabled", timeout=25_000)
            # A region that moved or changed around the shot may not match its picture.
            after = _visible_regions(page)
            regions = [region for region in regions if region in after]
        except Exception as e:
            print(f"[skipped] {url}: {str(e).splitlines()[0]}", file=sys.stderr)
            return []
        finally:
            browser.close()
    image = Image.open(io.BytesIO(shot)).convert("RGB")
    for k, region in enumerate(pick(regions, rng, PER_PAGE)):
        x, y, w, h = region["box"]
        left, top = max(0, round((x - 6) * scale)), max(0, round((y - 5) * scale))
        box = (left, top, round((x + w + 6) * scale), round((y + h + 5) * scale))
        crop = image.crop(box)
        # Line boxes in image pixels: they let the reading be scored without the cutting.
        lines = [
            [text, *(round(v * scale - o, 1) for v, o in zip(edges, (left, top, left, top)))]
            for text, *edges in visual_lines(region["words"])
        ]
        if not is_clean(lines, crop):
            continue
        path = out_dir / f"p{number:02d}_{k}.png"
        crop.save(path)
        sample = Sample(
            path=path, gt=visual_text(region["words"]), source=url, split=split,
            text_id=urlsplit(url).netloc, lang=lang, content=content_kind(region["tag"]),
            font="na", font_size=0, theme=theme, degradation="na", scale=scale,
        )  # fmt: skip
        samples.append({**dataclasses.asdict(sample), "path": str(path), "lines": lines})
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--set", default="pages", choices=SETS)
    args = parser.parse_args()
    out = _DATA / args.set
    crops = out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    jobs = [(n, *page, crops, args.seed) for n, page in enumerate(SETS[args.set])]
    with ThreadPoolExecutor(args.workers) as pool:
        samples = [s for found in pool.map(capture, jobs) for s in found]
    (out / "manifest.json").write_text(json.dumps(samples, ensure_ascii=False, indent=1))
    pages = len({s["source"] for s in samples})
    print(f"Captured {len(samples)} regions from {pages} pages")


if __name__ == "__main__":
    main()
