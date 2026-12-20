# SnipText

[![CI](https://github.com/dkorbelainen/sniptext/actions/workflows/ci.yml/badge.svg)](https://github.com/dkorbelainen/sniptext/actions/workflows/ci.yml)

Select a screen region, get its text in the clipboard. Works offline on the CPU.

## Install

Arch Linux:

```bash
yay -S sniptext
```

Any other Linux, with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv tool install --python 3.13 git+https://github.com/dkorbelainen/sniptext
```

The recognition model is included. Install the capture and clipboard tools of your desktop:

| Desktop | Packages |
|---|---|
| Hyprland, Sway and other wlroots compositors | `slurp grim wl-clipboard` |
| GNOME on Wayland | `gnome-screenshot wl-clipboard` |
| KDE on Wayland | `spectacle wl-clipboard` |
| X11 | `maim xclip` |

Then bind a key to `sniptext --capture-now`: [KEYBINDINGS.md](KEYBINDINGS.md).

## Usage

```bash
sniptext                      # select a region, recognise it, copy the text
sniptext --file IMAGE         # recognise an image file instead
sniptext --output FILE        # also write the text to FILE
sniptext --history [N]        # print the last N captured texts (default 10)
sniptext --profile NAME       # apply ~/.config/sniptext/profiles/NAME.yaml
sniptext --list-profiles
sniptext --print-config
```

`-c FILE` selects another config file, `-v` enables debug logging.

Exit codes: 0 on success or when no text was found, 1 when the capture, the OCR or the clipboard failed, 2 for an unreadable image file or bad arguments.

## How it works

The capture is cut into text lines, and a small neural network (CNN, BiLSTM, CTC; 8.4 MB, ONNX) reads each of them. It knows 15 languages with Latin and Cyrillic alphabets. Where it is not certain, Tesseract reads the capture too, if it is installed.

On 160 regions of live English and Russian web pages from sites not used in development, 77.5% are read without a single error, against 61.9% for Tesseract. Details: [docs/recognizer.md](docs/recognizer.md).

## Configuration

`~/.config/sniptext/config.yaml` is created on first run.

| Key | Default | Meaning |
|---|---|---|
| `engine` | `auto` | `auto` reads with the bundled model, `tesseract` with Tesseract alone |
| `ocr_language` | `eng` | Tesseract language codes, joined with `+` |
| `routing` | `true` | With Tesseract alone: choose its preprocessing per image |
| `router_time_weight` | blank | With Tesseract alone: higher runs a second pass less often; blank uses the benchmarked value, `0` ignores time |
| `max_image_size` | `4096` | Larger images are reduced to this side before OCR |
| `notification_enabled` | `true` | Desktop notification after a capture |
| `history_enabled` | `true` | Keep captured texts for `--history` |
| `history_size` | `50` | Number of texts kept |
| `display_server` | `auto` | `auto`, `wayland` or `x11` |

Languages and Tesseract: [LANGUAGES.md](LANGUAGES.md).
