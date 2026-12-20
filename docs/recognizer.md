# Line recogniser

## Model

A capture is cut into text lines with numpy: pictures beside the text, frames and table rules are dropped. Each line is scaled to 32 pixels in height and read by a CNN, a two-layer BiLSTM and a CTC head with 3.37M weights. The ONNX file has int8 weights in the LSTM and linear layers and takes 8.4 MB. When the mean certainty of the characters is below 0.95, Tesseract reads the capture.

## Training

711,000 lines were drawn by Chrome in 97 web font families and the system fonts, from news sentences and encyclopedia text in 15 languages, the Python standard library and generated strings. Scripts: `training/`.

The sentences come from the [Leipzig Corpora Collection](https://wortschatz.uni-leipzig.de/en/download) (CC BY).

## Results

The test images are regions of live web pages. The pages were split by site before development. The test sites were read once, after the model and the thresholds were fixed. "Exact" is the share of regions read without a single error.

| Slice | Reader | Exact | CER | Median time |
|---|---|---|---|---|
| English and Russian, 160 regions | SnipText | 0.775 | 0.025 | 16 ms |
| | Tesseract | 0.619 | 0.034 | 133 ms |
| 12 other languages, 165 regions | SnipText | 0.624 | 0.063 | 7 ms |
| | Tesseract | 0.545 | 0.077 | 81 ms |

Paired difference in exact regions, with a 95% bootstrap interval over sites: +0.156 [+0.046, +0.250] and +0.079 [+0.023, +0.138]. Kazakh is not in the test slice. Tesseract runs with its best pipeline from [benchmark.md](benchmark.md) and the language data of each page.

From the end of the selection to the clipboard, the whole program takes 26 to 129 ms on three captures of 2 to 18 lines that the model reads alone; version 0.5.0 takes 143 to 562 ms. Where Tesseract is asked too, both take about 350 ms. Measured with `eng+rus` on a Ryzen 5 7500F, without the screenshot tool.
