"""Training lines for the recogniser, drawn by Chrome.

Screen text is drawn by a browser or a toolkit with the same font stack, so the
training lines go through Chrome too. Labels are free: the text is known before it
is drawn. Texts come from news sentences and the standard library, never from the
evaluation sites.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import pickle
import random
import re
import sys
import sysconfig
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from sniptext.recognizer import settle_script

ROOT = Path.home() / ".cache" / "sniptext-train"
ROWS = 110
SANS = ("Arial", "DejaVu Sans", "Liberation Sans", "Noto Sans", "Roboto", "Open Sans", "Ubuntu",
        "Adwaita Sans", "Google Sans", "Verdana", "Tahoma", "Trebuchet MS", "FreeSans", "Inter",
        "Cantarell", "sans-serif", "system-ui")  # fmt: skip
SERIF = ("Georgia", "Times New Roman", "Liberation Serif", "Noto Serif", "DejaVu Serif", "serif",
         "FreeSerif")  # fmt: skip
MONO = ("JetBrains Mono", "DejaVu Sans Mono", "Liberation Mono", "Noto Sans Mono", "Courier New",
        "Adwaita Mono", "FreeMono", "JetBrainsMono Nerd Font", "Andale Mono", "monospace")  # fmt: skip
_LIGHT = ("#ffffff", "#f6f8fa", "#fdf6e3", "#f4ecd8", "#eeeeee", "#fffbdd", "#e8f0fe")
_DARK = ("#0d1117", "#1e1e1e", "#000000", "#282a36", "#002b36", "#2d2d2d", "#1a1b26", "#24292e")
_ON_LIGHT = ("#1f2328", "#000000", "#333333", "#657b83", "#0550ae", "#cf222e", "#0a3069",
             "#116329", "#6e7781", "#8250df", "#953800", "#767676")  # fmt: skip
_ON_DARK = ("#e6edf3", "#ffffff", "#d4d4d4", "#839496", "#79c0ff", "#ff7b72", "#a5d6ff",
            "#7ee787", "#8b949e", "#d2a8ff", "#ffa657", "#50fa7b", "#f1fa8c")  # fmt: skip
# Families web pages commonly load, from the Fontsource CDN: first those with Cyrillic.
WEB = ("roboto", "open-sans", "inter", "montserrat", "pt-sans", "pt-serif", "fira-sans", "fira-code",
       "fira-mono", "source-sans-3", "source-serif-4", "source-code-pro", "ibm-plex-sans", "ibm-plex-mono",
       "ibm-plex-serif", "noto-sans", "noto-serif", "ubuntu", "ubuntu-mono", "rubik", "nunito", "raleway",
       "merriweather", "lora", "playfair-display", "roboto-condensed", "fira-sans-condensed", "roboto-slab",
       "roboto-mono", "jetbrains-mono", "manrope", "golos-text", "golos-ui", "exo-2", "oswald", "pt-mono",
       "cousine", "arimo", "tinos", "commissioner", "onest", "geologica", "alegreya", "vollkorn",
       "mulish", "libre-franklin", "bitter", "overpass", "eb-garamond", "nunito-sans", "jost", "spectral",
       "geist", "geist-mono", "anonymous-pro")  # fmt: skip
WEB_LATIN = ("lato", "poppins", "barlow", "work-sans", "dm-sans", "karla", "josefin-sans", "quicksand", "cabin",
             "crimson-text", "crimson-pro", "arvo", "dosis", "hind", "titillium-web", "oxygen", "asap", "archivo",
             "public-sans", "plus-jakarta-sans", "space-grotesk", "outfit", "figtree", "lexend", "urbanist", "sora",
             "red-hat-display", "space-mono", "inconsolata", "libre-baskerville", "zilla-slab", "heebo",
             "be-vietnam-pro", "albert-sans", "signika", "prompt", "kanit", "cardo", "domine",
             "frank-ruhl-libre", "instrument-sans", "hanken-grotesk", "atkinson-hyperlegible",
             "league-spartan")  # fmt: skip
# Sentence collections of the Leipzig corpora; downloads.wortschatz-leipzig.de/corpora/<name>.tar.gz
CORPORA = {
    "en": ("eng_news_2020_300K",),
    "ru": ("rus_news_2020_300K",),
    "latin": ("deu_news_2020_300K", "fra_news_2020_300K", "spa_news_2020_300K", "ita_news_2020_300K",
              "por_news_2020_300K", "pol_news_2020_300K", "ces_news_2020_300K", "tur_news_2020_300K"),
    "cyrillic": ("ukr_news_2020_300K", "bel_news_2020_100K", "bul_news_2020_300K",
                 "srp_wikipedia_2021_100K", "kaz_newscrawl_2016_100K"),
}  # fmt: skip
_RANGES = {
    "latin": "U+0000-00FF,U+0131,U+0152-0153,U+2000-22FF,U+20AC",
    "latin-ext": "U+0100-0130,U+0132-0151,U+0154-024F",
    "cyrillic": "U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116",
    "cyrillic-ext": "U+0460-048F,U+0492-04AF,U+04B2-052F",
}
_CYRILLIC = re.compile("[\u0400-\u052f]")
_TOKEN = re.compile(r"\s+|\w+|[^\w\s]+")
_CODE_CHARS = "{}[]()<>|\\/@#$%^&*_-+=~`:;\"'.,!?0123456789lI1O0oabcdefxyzABCDEFXYZ"


def load_texts(shard: int = 0) -> dict:
    def sentences(name: str) -> list[str]:
        raw = (ROOT / "text" / f"x_{name}" / name / f"{name}-sentences.txt").read_text("utf-8")
        lines = raw.strip().split("\n")
        # Every shard takes other sentences: all of them in each process would not fit in memory.
        step = max(1, len(lines) // 50_000)
        return [line.split("\t", 1)[1] for line in lines[shard % step :: step]]

    code = []
    for path in sorted(Path(sysconfig.get_path("stdlib")).glob("*.py")):
        for line in path.read_text("utf-8", errors="ignore").splitlines():
            if 3 <= len(line.strip()) <= 110:
                code.append(line.strip())
    return {
        # A list per language: each is drawn as often as the others, whatever its size.
        **{group: [sentences(name) for name in names] for group, names in CORPORA.items()},
        "code": code,
    }


def fetch_fonts() -> list[str]:
    """Download the web fonts once; returns the families that have their main alphabets."""
    folder = ROOT / "fonts"
    folder.mkdir(parents=True, exist_ok=True)

    def fetch(family: str) -> str | None:
        for subset in _RANGES:
            for weight in (400, 700):
                path = folder / f"{family}-{subset}-{weight}.woff2"
                if path.exists():
                    continue
                url = f"https://cdn.jsdelivr.net/fontsource/fonts/{family}@latest/{subset}-{weight}-normal.woff2"
                try:
                    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    path.write_bytes(urllib.request.urlopen(request, timeout=20).read())
                except OSError:
                    # Chrome takes the letters of a missing alphabet from a system font.
                    if subset == "latin" or (subset == "cyrillic" and family in WEB):
                        return None
        return family

    with ThreadPoolExecutor(16) as pool:
        return [family for family in pool.map(fetch, WEB + WEB_LATIN) if family]


def _font_faces(families: list[str]) -> str:
    out = []
    for family in families:
        for subset, codes in _RANGES.items():
            for weight in (400, 700):
                path = ROOT / "fonts" / f"{family}-{subset}-{weight}.woff2"
                if not path.exists():
                    continue
                data = base64.b64encode(path.read_bytes()).decode()
                out.append(f"@font-face{{font-family:'web {family}';font-weight:{weight};unicode-range:{codes};"
                           f"src:url(data:font/woff2;base64,{data})}}")  # fmt: skip
    return "".join(out)


def _cut(text: str, rng: random.Random) -> str:
    words = text.split()
    start = rng.randrange(len(words))
    return " ".join(words[start : start + rng.randint(1, 14)])


def _made_up(rng: random.Random) -> str:
    """Strings a language model cannot guess: versions, paths, hashes, dates, flags."""

    def word(n=8, chars="abcdefghijklmnopqrstuvwxyz"):
        return "".join(rng.choice(chars) for _ in range(rng.randint(1, n)))

    number = rng.randint(0, 10 ** rng.randint(1, 6))
    kinds = (
        lambda: f"{rng.randint(0, 30)}.{rng.randint(0, 20)}.{rng.randint(0, 99)}",
        lambda: "/" + "/".join(word() for _ in range(rng.randint(1, 5))) + rng.choice((".py", ".txt", "", "/")),
        lambda: f"https://{word()}.{rng.choice(('com', 'ru', 'org', 'io'))}/{word()}?{word(3)}={number}",
        lambda: word(40, "0123456789abcdef"),
        lambda: word(24, _CODE_CHARS),
        lambda: f"{rng.randint(1, 31):02d}.{rng.randint(1, 12):02d}.{rng.randint(1990, 2030)}",
        lambda: f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}",
        lambda: f"{number:,}" + rng.choice(("", "%", " ₽", " €", " MB", " ms", " руб.", " кг")),
        lambda: f"--{word()}-{word()}={number}",
        lambda: f"{word().upper()}_{word().upper()}",
        lambda: f"{word()}@{word()}.com",
        lambda: f"№ {number}",
        lambda: " ".join(word(1, "ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(rng.randint(2, 7))),
        lambda: f"{word()}{rng.choice(('()', '[]', ' 2', ''))} {rng.choice('→→→←×')} {rng.choice((word(), number, '{' + word() + '}'))}",
        lambda: word(6, "ABCDEFGHIJKLMNOPQRSTUVWXYZ") + str(number),
    )  # fmt: skip
    return " ".join(rng.choice(kinds)() for _ in range(rng.randint(1, 4)))


_SIGNS = (
    "→",
    "→",
    "←",
    "↑",
    "↓",
    "…",
    "…",
    "—",
    "–",
    "•",
    "·",
    "×",
    "≤",
    "≥",
    "≠",
    "±",
    "§",
    "©",
    "®",
    "°",
    "€",
    "£",
    "₽",
    "№",
)


def _typeset(text: str, rng: random.Random) -> str:
    """Signs that sentences and code rarely hold but pages do."""
    words = text.split()
    for _ in range(rng.randint(1, 3)):
        words.insert(rng.randint(0, len(words)), rng.choice(_SIGNS))
    text = " ".join(words)
    if rng.random() < 0.4:
        text = text.rstrip(".,!?") + "…"
    opening, closing = rng.choice(
        (("«", "»"), ("“", "”"), ("‘", "’"), ("„", "“"), ("(", ")"), ("[", "]"))
    )
    if rng.random() < 0.4:
        text = opening + text + closing
    return text


def sample_text(texts: dict, rng: random.Random) -> tuple[str, str]:
    """(text, kind), some of them with extra signs."""
    text, kind = _plain_text(texts, rng)
    return (_typeset(text, rng) if rng.random() < 0.12 else text), kind


def _prose(texts: dict, group: str, rng: random.Random) -> str:
    text = _cut(rng.choice(rng.choice(texts[group])), rng)
    # Some sources type a Latin "i" inside Cyrillic words: the same picture, another label.
    return settle_script(text) if group == "cyrillic" else text


def _plain_text(texts: dict, rng: random.Random) -> tuple[str, str]:
    """Mixed lines put Latin names next to Russian words."""
    roll = rng.random()
    for share, group in ((0.20, "en"), (0.42, "ru"), (0.60, "latin"), (0.73, "cyrillic")):
        if roll < share:
            return _prose(texts, group, rng), "prose"
    if roll < 0.85:
        return rng.choice(texts["code"]), "code"
    if roll < 0.92:
        return _made_up(rng), rng.choice(("prose", "code"))
    ru, en = _prose(texts, "ru", rng).split(), _prose(texts, "en", rng).split()
    extra = rng.choice((en, rng.choice(texts["code"]).split(), _made_up(rng).split()))[:4]
    at = rng.randint(0, len(ru))
    return " ".join(ru[:at] + extra + ru[at:]), rng.choice(("prose", "prose", "code"))


_ICONS = (
    "M5 0L10 10H0z",
    "M0 0H10L5 10z",
    "M5 0A5 5 0 1 0 5 10A5 5 0 1 0 5 0z",
    "M5 0L6.5 3.5 10 4 7.3 6.4 8.1 10 5 8 1.9 10 2.7 6.4 0 4 3.5 3.5z",
    "M5 9.5L0.5 4.5A2.5 2.5 0 0 1 5 1.8A2.5 2.5 0 0 1 9.5 4.5z",
    "M0 0H10V2H0zM0 4H10V6H0zM0 8H10V10H0z",
    "M0 1H4L5 2.5H10V9H0z",
    "M2 0H8V10L5 7.5 2 10z",
)


def _icon(rng: random.Random) -> str:
    """A picture in the line. The label has nothing for it: the model must not read it."""
    size = rng.uniform(0.55, 1.05)
    return (
        f'<svg viewBox="0 0 10 10" style="height:{size:.2f}em;width:{size:.2f}em;margin:0 '
        f'{rng.uniform(0.15, 0.5):.2f}em;vertical-align:{rng.uniform(-0.15, 0.1):.2f}em">'
        f'<path d="{rng.choice(_ICONS)}" fill="{rng.choice(("currentColor", "#828282", "#e36209"))}"/></svg>'
    )


def _row(text: str, kind: str, web: list[str], rng: random.Random) -> str:
    dark = rng.random() < 0.5
    background = rng.choice(_DARK if dark else _LIGHT)
    colours = _ON_DARK if dark else _ON_LIGHT
    family = rng.choice(MONO if kind == "code" else SANS if rng.random() < 0.75 else SERIF)
    if web and rng.random() < 0.5:
        fitting = [
            f for f in web if ("mono" in f or "code" in f or f in ("cousine", "inconsolata")) == (kind == "code")
            and (f in WEB or not _CYRILLIC.search(text))
        ]  # fmt: skip
        family = f"web {rng.choice(fitting or web)}"
    elif rng.random() < 0.1:
        family = rng.choice(SANS + SERIF + MONO)
    if rng.random() < (0.6 if kind == "code" else 0.08):
        body = "".join(
            html.escape(t)
            if t.isspace()
            else f'<b style="color:{rng.choice(colours)};font-weight:{rng.choice(("400", "400", "700"))}">{html.escape(t)}</b>'
            for t in _TOKEN.findall(text)
        )
    else:
        body = html.escape(text)
    if rng.random() < 0.08:
        body = _icon(rng) + body if rng.random() < 0.7 else body + _icon(rng)
    underline = "text-decoration:underline;" if rng.random() < 0.12 else ""
    style = (
        f"{underline}font:{rng.choice(('normal',) * 9 + ('italic',))} {rng.choice((400,) * 6 + (300, 500, 600, 700))} "
        f"{rng.choice((10, 11, 12, 12, 13, 13, 14, 14, 15, 16, 16, 17, 18, 20, 24, 30))}px '{family}';"
        f"color:{rng.choice(colours)};background:{background};letter-spacing:{rng.choice((0,) * 8 + (0.3, -0.2))}px;"
    )
    if family in ("sans-serif", "serif", "monospace", "system-ui"):
        style = style.replace(f"'{family}'", family)
    return f'<div style="{style}"><span class="t">{body}</span></div>'


def make_shard(job: tuple) -> int:
    from playwright.sync_api import sync_playwright

    shard, seed, deadline, families = job
    rng = random.Random(f"{seed}:{shard}")
    texts = load_texts(shard)
    count = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        out = []
        while time.time() < deadline:
            scale = rng.choice((1.0, 1.0, 1.25, 1.5, 2.0))
            rows = [sample_text(texts, rng) for _ in range(ROWS)]
            web = rng.sample(families, min(12, len(families)))
            body = "".join(_row(text, kind, web, rng) for text, kind in rows)
            context = browser.new_context(
                viewport={"width": 1500, "height": ROWS * 42}, device_scale_factor=scale
            )
            page = context.new_page()
            page.set_content(
                f'<meta charset="utf-8"><style>{_font_faces(web)}'
                "body{margin:0}div{white-space:pre;padding:5px 8px;"
                f"line-height:1.3;overflow:hidden}}</style>{body}"
            )
            page.evaluate("document.fonts.ready.then(() => 0)")
            boxes = page.evaluate(
                "[...document.querySelectorAll('.t')].map(e=>{const r=e.getBoundingClientRect();"
                "return [r.left,r.top,r.right,r.bottom]})"
            )
            image = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
            context.close()
            for (text, _), (left, top, right, bottom) in zip(rows, boxes):
                if right > 1480 or bottom * scale > image.height - 4:
                    continue
                # Keep the surroundings: the training crop is drawn at random around the ink.
                crop = image.crop((round((left - 6) * scale), round((top - 3) * scale),
                                   round((right + 6) * scale), round((bottom + 3) * scale)))  # fmt: skip
                buffer = io.BytesIO()
                crop.convert("L").save(buffer, "PNG", compress_level=1)
                out.append((buffer.getvalue(), " ".join(text.split())))
        browser.close()
    count = len(out)
    (ROOT / "lines").mkdir(exist_ok=True)
    (ROOT / "lines" / f"{seed}_{shard:03d}.pkl").write_bytes(pickle.dumps(out))
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seconds", type=int, default=45)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    families = fetch_fonts()
    print(f"{len(families)} web font families", flush=True)
    deadline = time.time() + args.seconds
    jobs = [(k, args.seed, deadline, families) for k in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        counts = list(pool.map(make_shard, jobs))
    print(f"{sum(counts)} lines in {len(counts)} shards")


if __name__ == "__main__":
    main()
