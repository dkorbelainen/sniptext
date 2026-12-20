"""Train the line recogniser on rendered lines; watch real dev lines, never the test sites."""

from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

from benchmarks.metrics import cer
from sniptext.recognizer import BLANK, CHARS, HEIGHT, STRIDE, decode, normalize_line
from training.model import LineRecognizer

ROOT = Path.home() / ".cache" / "sniptext-train"
DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "data"
INDEX = {c: k + 1 for k, c in enumerate(CHARS)}


def augment(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random crop around the ink, then what a capture may have been through."""
    background = np.median(gray)
    ink = np.abs(gray.astype(np.float32) - background) > 24
    rows, columns = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    if rows.size and columns.size:
        top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
        if bottom - top < 0.35 * len(gray):
            top, bottom = 0, len(gray)  # Only dots or dashes: the app keeps a line's height too.
        reach = (bottom - top) * (0.12 if rng.random() < 0.4 else 0.4)
        above, below, before, after = rng.uniform(0, reach, 4).round().astype(int)
        gray = gray[max(0, top - above) : bottom + below, max(0, left - before) : right + after]
    if rng.random() < 0.12:
        gray = _over_picture(gray, rng)
    if rng.random() < 0.55:
        return gray
    image = Image.fromarray(gray)
    if rng.random() < 0.4:
        factor = rng.uniform(0.6, 1.6)
        size = (max(8, round(image.width * factor)), max(9, round(image.height * factor)))
        image = image.resize(size, int(rng.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS])))
    if rng.random() < 0.25:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    if rng.random() < 0.4:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=int(rng.integers(20, 90)))
        image = Image.open(buffer)
    values = np.asarray(image).astype(np.float32)
    if rng.random() < 0.25:
        values = values + rng.normal(0, rng.uniform(1, 16), values.shape)
    if rng.random() < 0.3:
        values = values.mean() + (values - values.mean()) * rng.uniform(0.3, 1.0)
    return np.clip(values, 0, 255).astype(np.uint8)


def _over_picture(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The same letters on an uneven background, as on a photo or a gradient."""
    values = gray.astype(np.float32)
    level = float(np.median(values))
    darkest, lightest = float(values.min()), float(values.max())
    letters = darkest if level - darkest > lightest - level else lightest
    if abs(letters - level) < 60:
        return gray
    cover = np.clip((values - level) / (letters - level), 0, 1)
    height, width = gray.shape
    picture = np.zeros(gray.shape, dtype=np.float32)
    for cell, strength in ((4 * height, 1.0), (height, 0.6), (height / 4, 0.3)):
        grid = rng.random((int(height / cell) + 2, int(width / cell) + 2), dtype=np.float32)
        layer = Image.fromarray(grid).resize((width, height), Image.BICUBIC)
        picture += strength * np.asarray(layer)
    picture = (picture - picture.min()) / max(float(np.ptp(picture)), 1e-3)
    # The picture comes no closer to the letters than a reader could still tell apart.
    background = level + (letters - level) * picture * rng.uniform(0.15, 0.65)
    return (background * (1 - cover) + letters * cover).astype(np.uint8)


class Lines(Dataset):
    """Batches of similar width, so little of a batch is padding."""

    def __init__(self, shards: list[Path], batch: int, seed: int = 0):
        known = set(CHARS)
        self.texts, ratio, ends, buffer = [], [], [0], bytearray()
        for shard in shards:
            for png, text in pickle.loads(shard.read_bytes()):
                if text and set(text) <= known:
                    width, height = Image.open(io.BytesIO(png)).size
                    buffer += png
                    ends.append(len(buffer))
                    ratio.append(width / height)
                    self.texts.append(text)
        # One array, not a list of objects: the loader processes share it without copying.
        self.pngs, self.ends = np.frombuffer(buffer, dtype=np.uint8), np.array(ends)
        ratio = np.array(ratio)
        order = np.argsort(ratio * np.random.default_rng(seed).uniform(0.9, 1.1, len(ratio)))
        # A batch is bounded by its area, not its length: long lines would not fit in memory.
        self.area = batch * 400
        self.batches, current = [], []
        for i in order:
            if current and (len(current) + 1) * max(ratio[i] * HEIGHT * 1.3, 160) > self.area:
                self.batches.append(current)
                current = []
            current.append(i)

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, k):
        rng = np.random.default_rng()
        lines, targets = [], []
        for i in self.batches[k]:
            png, text = self.pngs[self.ends[i] : self.ends[i + 1]].tobytes(), self.texts[i]
            line = normalize_line(augment(np.asarray(Image.open(io.BytesIO(png))), rng))
            if line.shape[1] // STRIDE <= len(text) + 2:
                line = np.repeat(line, 2, axis=1)
            widest = max([line.shape[1], *(other.shape[1] for other in lines)])
            if lines and (len(lines) + 1) * widest > 1.5 * self.area:
                continue
            lines.append(line)
            targets.append([INDEX[c] for c in text])
        return (
            *pad(lines),
            torch.tensor(sum(targets, [])),
            torch.tensor([len(t) for t in targets]),
        )


def pad(lines: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    width = -(-max(line.shape[1] for line in lines) // 16) * 16
    out = np.zeros((len(lines), 1, lines[0].shape[0], width), dtype=np.float32)
    for k, line in enumerate(lines):
        out[k, 0, :, : line.shape[1]] = line
    return torch.from_numpy(out), torch.tensor([line.shape[1] // STRIDE for line in lines])


def real_lines(split: str) -> list[tuple[np.ndarray, str, dict]]:
    out = []
    for sample in json.loads((DATA / split.split("_")[0] / "manifest.json").read_text()):
        if sample["split"] == split:
            gray = np.asarray(Image.open(sample["path"]).convert("L"))
            for text, left, top, right, bottom in sample["lines"]:
                box = gray[
                    max(0, round(top)) : round(bottom), max(0, round(left) - 3) : round(right) + 3
                ]
                out.append((box, text, sample))
    return out


@torch.no_grad()
def read_lines(model, lines: list[np.ndarray], device="cuda") -> list[str]:
    model.eval()
    out = []
    for gray in lines:
        x, _ = pad([normalize_line(gray)])
        out.append(decode(model(x.to(device))[0].argmax(-1).cpu().numpy()).strip())
    return out


def score(texts: list[str], real: list) -> tuple[float, float]:
    """Share of lines read without an error, and mean CER."""
    errors = [min(cer(text, gt), 1.0) for text, (_, gt, _) in zip(texts, real)]
    return float(np.mean([e == 0 for e in errors])), float(np.mean(errors))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=8)
    parser.add_argument("--batch", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--resume")
    parser.add_argument("--name", default="first")
    args = parser.parse_args()
    torch.backends.cudnn.benchmark = False
    data = Lines(sorted((ROOT / "lines").glob("*.pkl")), args.batch)
    loader = DataLoader(data, batch_size=None, shuffle=True, num_workers=args.workers,
                        persistent_workers=True, prefetch_factor=8)  # fmt: skip
    model = LineRecognizer().cuda()
    if args.resume:
        model.load_state_dict(torch.load(ROOT / f"{args.resume}.pt"))
    print(
        f"{len(data.texts)} lines, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M weights",
        flush=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=args.steps, pct_start=0.08
    )
    loss_of = torch.nn.CTCLoss(blank=BLANK, zero_infinity=True)
    real = {split: real_lines(split) for split in ("pages_dev", "languages_dev")}
    step, start, running, best = 0, time.time(), [], 0.0
    while step < args.steps and time.time() - start < args.minutes * 60:
        for x, widths, targets, lengths in loader:
            model.train()
            with torch.autocast("cuda", torch.bfloat16):
                logits = model(x.cuda(non_blocking=True))
            logp = logits.float().log_softmax(-1).transpose(0, 1)
            loss = loss_of(logp, targets.cuda(), widths, lengths)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            schedule.step()
            running.append(loss.detach())
            step += 1
            if step % 500 == 0 or step == args.steps:
                report = (
                    f"step {step} {time.time() - start:.0f}s loss {torch.stack(running).mean():.4f}"
                )
                shares = []
                for split, lines in real.items():
                    exact, error = score(read_lines(model, [g for g, _, _ in lines]), lines)
                    shares.append(exact)
                    report += f" | {split}: exact {exact:.3f} CER {error:.4f}"
                print(report, flush=True)
                running = []
                torch.save(model.state_dict(), ROOT / f"{args.name}.pt")
                # The score jumps between reports while the learning rate is high.
                if np.mean(shares) > best:
                    best = float(np.mean(shares))
                    torch.save(model.state_dict(), ROOT / f"{args.name}_best.pt")
            if step >= args.steps or time.time() - start > args.minutes * 60:
                break


if __name__ == "__main__":
    main()
