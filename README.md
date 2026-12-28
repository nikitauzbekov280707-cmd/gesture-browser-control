![Gesture Browser Control — nine hand gestures for your webcam and desktop](docs/banner.svg)

[![License AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-16745D)](LICENSE)

Move the pointer, click, scroll and switch browser tabs with one hand. A YOLO11n detector identifies the gesture. When you point, MediaPipe tracks your index finger inside the detected hand region. PyAutoGUI sends the resulting commands to the active desktop application.

[Quick start](#quick-start) · [Gestures](#gestures) · [Validation](#validation) · [Training](#training) · [License](#license)

## Quick start

Use **Windows, Python 3.13 and a webcam**. Run these commands in PowerShell from the project root. The training dataset is optional.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Model setup

The repository includes the nine-class detector in [models/gestures.pt](models/gestures.pt). Download the [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) once, then start in preview mode.

```powershell
curl.exe -fL "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" -o models/hand_landmarker.task
.\.venv\Scripts\python.exe app.py --preview
```

Check that the label matches your hand. Try `--camera 1` if the wrong webcam opens. Press **Esc** with the camera window focused to exit. Preview skips mouse movement, clicks, scrolling, keyboard commands and screenshots.

To enable desktop actions, start a new session and focus the target window.

```powershell
.\.venv\Scripts\python.exe app.py
```

> [!WARNING]
> Live mode starts with control enabled. Commands affect whichever application has focus. Held gestures can repeat, including the pause toggle. Release your hand after a single command. Move the mouse to a corner of the primary screen to trigger PyAutoGUI's fail-safe on the next desktop action.

## Gestures

| Gesture | Action | Input |
| --- | --- | --- |
| ✋ `palm` | Pause or resume control | Show briefly |
| 👉 `point` | Move the cursor | Move your index finger inside the guide |
| ✊ `fist` | Left-click | Close your hand briefly |
| ☝️ `one` | Scroll up | Hold to accelerate |
| 👎 `dislike` | Scroll down | Hold to accelerate |
| ✌️ `peace` | Next tab | Ctrl + Tab |
| 🤙 `call` | Previous tab | Ctrl + Shift + Tab |
| 👍 `like` | Confirm | Enter |
| 📷 `take_picture` | Save a desktop screenshot | PNG in `screenshots/` |

The app uses the highest-confidence detection in each mirrored frame. A gesture needs three consecutive frames at the default confidence threshold of 0.50. Cursor movement combines a five-sample median, a dead zone and exponential smoothing. Tune `YOLO_CONF`, `STABLE_FRAMES`, `CURSOR_DEADZONE` and `SMOOTHING` in [app.py](app.py).

Camera frames are processed locally. Screenshots capture the desktop and may contain sensitive information. The screenshot directory is excluded from Git.

## Validation

The detector was fine-tuned on a nine-class subset of [HaGRIDv2 in YOLO format](https://huggingface.co/datasets/testdummyvt/hagRIDv2_512px_10GB). These box metrics come from the [final fine-tuning log](docs/validation.csv), epoch 5, at 640 px.

| Precision | Recall | mAP@0.50 | mAP@0.50–0.95 |
| ---: | ---: | ---: | ---: |
| 99.82% | 99.54% | 99.28% | 87.13% |

These scores measure detection on filtered validation images containing a target gesture. They do not measure accidental commands, cursor accuracy or latency on a live webcam.

## Training

Install the additional dependencies and open [notebook.ipynb](notebook.ipynb).

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe -m jupyterlab notebook.ipynb
```

1. Download `yolo_format.zip` from the dataset link above into `data/`.
2. Run the preparation cells to extract the archive, filter the classes and write `data/hagrid_browser_subset/data.yaml`.
3. Run the training cell to start a fresh YOLO11n experiment. The notebook prints the best checkpoint path. To try your own model, set `GESTURE_MODEL` in `app.py` to that checkpoint.

The bundled detector went through multiple training runs. The notebook provides a starting configuration for retraining. Only load checkpoints from sources you trust.

## Tests

The command and cursor tests use the Python standard library and a simulated desktop. They run without a camera or model downloads.

```sh
python -m unittest discover -s tests -v
```

## Credits

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for gesture detection.
- [Anton Nuzhdin et al.](https://arxiv.org/abs/2412.01508) for [HaGRIDv2](https://github.com/hukenovs/hagrid), the dataset used to fine-tune the detector.
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) for hand landmarks and [PyAutoGUI](https://github.com/asweigart/pyautogui) for desktop input.

## License

Gesture Browser Control is licensed under the [GNU Affero General Public License v3.0](LICENSE) (`AGPL-3.0-only`). The bundled [YOLO11n checkpoint](models/gestures.pt) is also distributed under AGPL-3.0. See [Ultralytics licensing](https://www.ultralytics.com/license) for details.

Third-party dependencies retain their own licenses. The training dataset is available separately under the [HaGRID license](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf).
