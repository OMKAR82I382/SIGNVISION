# SIGNVISION 3000

A desktop app that recognises hand signs for the letters A–Z from a webcam and
turns them into words and sentences. It runs offline.

- **Hand tracking:** MediaPipe
- **Recognition:** a small CNN built with TensorFlow/Keras
- **Interface:** Tkinter, with word suggestions and optional speech

## Setup (Windows, 64-bit)

You need **Python 3.10**. Newer versions don't work with the pinned TensorFlow
version. Allow about 3 GB of disk space for the packages.

```powershell
winget install --id Python.Python.3.10 --exact --source winget
```

Open a new terminal in the project folder, then run:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the app

A trained model is included, so you can start straight away:

```powershell
.\.venv\Scripts\python.exe src\predict.py
```

If the camera isn't found, close other camera apps or add `--camera 1`.

In VS Code, choose the Python 3.10 environment with **Python: Select
Interpreter**, then press **F5** and pick **1. Run the app**.

| Key | Action |
| --- | --- |
| S / X | Start / stop the camera |
| Space or Enter | Finish the word |
| Backspace | Delete a character |
| F1–F4 | Choose a suggestion |
| V | Voice on or off |
| R | Read the sentence aloud |
| C | Clear |
| Q or Esc | Quit |

Hold a sign briefly to enter it. Lower your hand before repeating a letter.

## Web version

The `web` folder is a browser version that uses the same trained model. Hand
tracking and recognition run in the visitor's browser, so the video never leaves
their device. It needs internet to load, because the TensorFlow.js and MediaPipe
libraries come from a CDN.

Try it on your computer, then open <http://localhost:8000>:

```powershell
.\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1 --directory web
```

To put it on Vercel, import this repository and set **Root Directory** to `web`.
It is a static site, so there is no build step.

After training a new model, update the web copy:

```powershell
.\.venv\Scripts\python.exe src\export_web.py
```

## Train with your own images

The training photos are not included, for privacy. To train your own model,
capture images for each letter and then train:

```powershell
.\.venv\Scripts\python.exe src\capture.py --count 100
.\.venv\Scripts\python.exe src\train.py
```

You need at least two letters with 10 images each. Training replaces the
included model, which will then only know the letters you captured.

## Results

The dataset had 1,291 images: 903 for training, 194 for validation and 194 for
testing. The included model scored **92% on the test images**. Those images are very similar to the training ones, so expect lower
accuracy on a live camera. V and K are the weakest letters, and Z had only 14
images in total.

![Confusion matrix](reports/confusion_matrix.png)

## Limitations

- It recognises single still hand signs, not movement or full sign language.
- Lighting, background and hand angle affect the results.
- It can give a confident wrong answer for a sign it wasn't trained on.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
