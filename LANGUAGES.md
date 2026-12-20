# Languages

The bundled model reads these without any setup: English, German, French, Spanish, Italian, Portuguese, Polish, Czech, Turkish, Russian, Ukrainian, Belarusian, Bulgarian, Serbian, Kazakh.

Any other language is read by Tesseract. Install Tesseract with the data of the language, for example Greek:

```bash
sudo pacman -S tesseract tesseract-data-ell     # Arch
sudo apt install tesseract-ocr tesseract-ocr-ell # Debian, Ubuntu
tesseract --list-langs                           # what is installed
```

and list the codes in `~/.config/sniptext/config.yaml`, joined with `+`:

```yaml
ocr_language: eng+ell
```

If every code belongs to a language of the model, the model reads first and Tesseract is asked only where the model is not certain. Set `ocr_language` to what you read most, so that this second reading is in the right language.

Language codes: https://tesseract-ocr.github.io/tessdoc/Data-Files-in-different-versions.html

A language whose data is not installed is reported as an error.
