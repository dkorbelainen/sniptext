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
import sysconfig
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from PIL import Image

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
# Families web pages commonly load, all with Cyrillic, from the Fontsource CDN.
WEB = ("roboto", "open-sans", "inter", "montserrat", "pt-sans", "pt-serif", "fira-sans", "fira-code",
       "fira-mono", "source-sans-3", "source-serif-4", "source-code-pro", "ibm-plex-sans", "ibm-plex-mono",
       "ibm-plex-serif", "noto-sans", "noto-serif", "ubuntu", "ubuntu-mono", "rubik", "nunito", "raleway",
       "merriweather", "lora", "playfair-display", "roboto-condensed", "fira-sans-condensed", "roboto-slab",
       "roboto-mono", "jetbrains-mono", "manrope", "golos-text", "golos-ui", "exo-2", "oswald", "pt-mono",
       "cousine", "arimo", "tinos", "commissioner", "onest", "geologica", "alegreya", "vollkorn")  # fmt: skip
_RANGES = {
    "latin": "U+0000-00FF,U+2000-22FF,U+20AC",
    "cyrillic": "U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116",
}
_TOKEN = re.compile(r"\s+|\w+|[^\w\s]+")
_CODE_CHARS = "{}[]()<>|\\/@#$%^&*_-+=~`:;\"'.,!?0123456789lI1O0oabcdefxyzABCDEFXYZ"


def load_texts() -> dict:
    def sentences(name: str) -> list[str]:
        raw = (ROOT / "text" / f"x_{name}" / name / f"{name}-sentences.txt").read_text("utf-8")
        return [line.split("\t", 1)[1] for line in raw.splitlines()]

    code = []
    for path in sorted(Path(sysconfig.get_path("stdlib")).glob("*.py")):
        for line in path.read_text("utf-8", errors="ignore").splitlines():
            if 3 <= len(line.strip()) <= 110:
                code.append(line.strip())
    return {
        "en": sentences("eng_news_2020_300K"),
        "ru": sentences("rus_news_2020_300K"),
        "code": code,
    }


def fetch_fonts() -> list[str]:
    """Download the web fonts once; returns the families that have every file."""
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
                    return None
        return family

    with ThreadPoolExecutor(8) as pool:
        return [family for family in pool.map(fetch, WEB) if family]


def _font_faces(families: list[str]) -> str:
    out = []
    for family in families:
        for subset, codes in _RANGES.items():
            for weight in (400, 700):
                data = (ROOT / "fonts" / f"{family}-{subset}-{weight}.woff2").read_bytes()
                out.append(f"@font-face{{font-family:'web {family}';font-weight:{weight};unicode-range:{codes};"
                           f"src:url(data:font/woff2;base64,{base64.b64encode(data).decode()})}}")  # fmt: skip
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


def _plain_text(texts: dict, rng: random.Random) -> tuple[str, str]:
    """Mixed lines put Latin names next to Russian words."""
    roll = rng.random()
    if roll < 0.28:
        return _cut(rng.choice(texts["en"]), rng), "prose"
    if roll < 0.60:
        return _cut(rng.choice(texts["ru"]), rng), "prose"
    if roll < 0.78:
        return rng.choice(texts["code"]), "code"
    if roll < 0.90:
        return _made_up(rng), rng.choice(("prose", "code"))
    ru, en = _cut(rng.choice(texts["ru"]), rng).split(), _cut(rng.choice(texts["en"]), rng).split()
    extra = rng.choice((en, rng.choice(texts["code"]).split(), _made_up(rng).split()))[:4]
    at = rng.randint(0, len(ru))
    return " ".join(ru[:at] + extra + ru[at:]), rng.choice(("prose", "prose", "code"))


def _row(text: str, kind: str, web: list[str], rng: random.Random) -> str:
    dark = rng.random() < 0.5
    background = rng.choice(_DARK if dark else _LIGHT)
    colours = _ON_DARK if dark else _ON_LIGHT
    family = rng.choice(MONO if kind == "code" else SANS if rng.random() < 0.75 else SERIF)
    if web and rng.random() < 0.5:
        fitting = [
            f for f in web if ("mono" in f or "code" in f or f == "cousine") == (kind == "code")
        ]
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
    texts = load_texts()
    count = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        out = []
        while time.time() < deadline:
            scale = rng.choice((1.0, 1.0, 1.25, 1.5, 2.0))
            rows = [sample_text(texts, rng) for _ in range(ROWS)]
            web = rng.sample(families, min(8, len(families)))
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
