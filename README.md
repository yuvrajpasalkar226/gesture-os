# GestureOS

A Windows webcam controller that turns hand gestures into shortcuts, media controls, a trackpad cursor, digit input, and air-written text. Built with Python, OpenCV, MediaPipe, and PyTorch.

Tested on Windows 11 with Python 3.12. It uses Windows-only libraries (`pycaw`, `uiautomation`, `screen-brightness-control`), so macOS and Linux aren't supported out of the box.

## Modes

Hold a Shaka sign (thumb and pinky out) and twist your wrist to cycle modes, or press `0` through `5`.

| Key | Mode | What it does |
| --- | --- | --- |
| `0` | IDLE | Standby, pauses gesture actions |
| `1` | NAV | Swipe left/right to switch tabs, up/down to maximize or minimize, peace for Alt+Tab, OK for a new tab, fist for desktop |
| `2` | MEDIA | Single tap an ear for play/pause, double-tap right or left ear for next/previous track, cup your hand and twist CW/CCW for a round volume slider, fist to mute |
| `3` | CURSOR | Index finger moves the cursor (Kalman-filtered), thumb taps or holds for left click and drag, peace moving vertically scrolls, middle tap or solo hold for right click and drag, rotated pinch and drag changes screen brightness |
| `4` | NUM | Hold a 0-9 hand sign for ~0.6s to type the digit into the focused window (swipe left for Backspace, swipe right for Space) |
| `5` | WRITE | Draw print or cursive with your index finger, lift your middle finger to lift the pen, drop your hand out of view (1.5s) or show thumbs up to run OCR and type |

In `CURSOR` mode, a second hand works as a click-and-hold pad (fist for left click, peace for right click), and UI Automation snaps the cursor slightly toward nearby buttons when moving slowly. In `MEDIA` mode, ear taps check apparent hand size relative to ear span and finger curl so passing a hand in front of your face doesn't pause playback.

## Setup

```powershell
git clone [https://github.com/yuvrajpasalkar226/gesture-os.git](https://github.com/yuvrajpasalkar226/gesture-os.git)
cd gesture-os
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

A few first-run details:
- MediaPipe downloads `hand_landmarker.task` (~7.5 MB) and `blaze_face_short_range.tflite` (~230 KB) into `assets/` on startup.
- Switching into `WRITE` mode (`5`) for the first time downloads `microsoft/trocr-base-handwritten` (~1.3 GB) into your Hugging Face cache.
- If a package install pulls in `opencv-python-headless` and `cv2.imshow` breaks, uninstall the headless package and reinstall `opencv-python`.

Hotkeys while running:
- `0`-`5`: switch modes directly
- `t`: toggle OS typing on/off in `NUM` and `WRITE` (handy for testing without typing into other windows)
- `c`: clear the `WRITE` canvas or `NUM` buffer
- `Space`: submit the current `WRITE` canvas immediately
- `q`: quit and release any held mouse buttons

## Number classifier (NUM mode)

`ml/number_model.py` takes MediaPipe's 21 normalized 3D hand landmarks (63 values) and appends 15 Euclidean distances (wrist-to-fingertip reach, gaps between adjacent fingertips, thumb-to-fingertip distances, and thumb-to-knuckle gaps) for a 78-feature vector. The network is a small residual MLP (~53k parameters with BatchNorm, GELU, and 0.15 dropout), trained with AdamW, cosine LR decay, and 0.05 label smoothing.

To avoid leaking nearly identical adjacent frames into validation, `train_numbers.py` holds out the last 20% of each digit's recording temporally. Both splits are mirrored along the X axis so recordings work for either hand, and training adds ±15° Z rotation, 0.92-1.08x scale jitter, and small Gaussian noise.

Results from `python ml/eval_numbers.py` on `assets/number_classifier.pt`:

```text
Overall Val Accuracy (L+R mirrored): 97.78% (397/406)
Saved checkpoint val_acc:            97.78%
Avg top-1 confidence:                92.0%
CPU inference speed:                 0.010 ms/sample

Per-digit validation accuracy:
  Digit 0: 100.0% (32 val frames)
  Digit 1:  96.9% (32 val frames)
  Digit 2: 100.0% (32 val frames)
  Digit 3: 100.0% (64 val frames)
  Digit 4: 100.0% (32 val frames)
  Digit 5: 100.0% (32 val frames)
  Digit 6: 100.0% (32 val frames)
  Digit 7: 100.0% (64 val frames)
  Digit 8: 100.0% (32 val frames)
  Digit 9:  85.2% (54 val frames)

Top confusions (true -> predicted):
  9 -> 2: 8 frames
  1 -> 7: 1 frames
```

`0.010 ms/sample` is batched CPU throughput over all 406 validation samples at once; live single-frame inference has regular Python and PyTorch dispatch overhead.

To record your own signs and retrain:

```powershell
python ml/collect_numbers.py
python ml/train_numbers.py
python ml/eval_numbers.py
```

## Air-writing (WRITE mode)

Writing uses your index finger, and lifting your middle finger raises the pen. There is an early middle-lift check plus a ~110ms stroke rollback on exit so moving into the pen-up pose doesn't leave accidental tails at the end of letters. Strokes are tail-trimmed, Chaikin-smoothed, grouped by horizontal gap into words, and rendered onto a white strip for `microsoft/trocr-base-handwritten` on a background thread (`num_beams=4`).

Dropping your hand out of frame starts a 1.5s auto-read countdown so apps like Notepad or your browser keep focus while typing. Hold a fist to undo the last stroke, or hold an open palm (or press `c`) to clear.

Live webcam air-writing accuracy isn't benchmarked in this repo yet. For reference, Microsoft's TrOCR paper reports 3.42% cased CER for `trocr-base-handwritten` (334M parameters) on scanned IAM handwriting lines, which is much cleaner than mid-air webcam strokes, so expect real-world accuracy to vary with lighting, stroke size, and steady pen lifts.

## Project layout

- `main.py`: capture loop, HUD rendering, mode switching, hotkeys
- `core/`: threaded camera, adaptive lighting (stays passive in normal room light), async MediaPipe hand and ear trackers, gesture detection, Shaka mode state machine
- `controllers/`: OS/media/cursor actions, Kalman smoothing, UI Automation button snapping, 0-9 dwell controller, TrOCR air-writing canvas
- `ml/`: digit MLP model, dataset recorder, trainer, and evaluator
- `config/bindings.json`: gesture-to-shortcut mappings for `NAV`, `MEDIA`, and `CURSOR`
- `assets/number_classifier.pt`: trained 0-9 weights (MediaPipe models stay ignored and download on first run)

## Known limitations

- Windows only right now because of the audio, brightness, and UI Automation backends.
- Digit `9` accounts for 8 of the 9 validation errors (`9 -> 2`); recording more angled bursts for `9` should cut that down.
- `WRITE` mode uses off-the-shelf TrOCR with bare-finger tracking, so shaky or tiny strokes still get misread. Tracking a colored pen tip and fine-tuning TrOCR on recorded air-writing words would be the main next upgrade.