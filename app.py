"""Control desktop applications with nine webcam gestures."""

import argparse
import math
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HAND_MODEL = ROOT / "models/hand_landmarker.task"
GESTURE_MODEL = ROOT / "models/gestures.pt"

YOLO_CONF = 0.5
STABLE_FRAMES = 3
ACTION_COOLDOWN = 1.0
CLICK_COOLDOWN = 0.8

SMOOTHING = 0.82

LANDMARK_HISTORY = 5
CURSOR_DEADZONE = 12
ROI_PADDING = 30
MAX_CURSOR_STEP = 120

SCROLL_START_FRAMES = 3
SCROLL_INTERVAL = 0.08
SCROLL_MIN_AMOUNT = 40
SCROLL_MAX_AMOUNT = 220
SCROLL_ACCEL_PER_SEC = 180

FRAME_MARGIN_X = 80
FRAME_MARGIN_Y = 60
MIRROR_CAMERA = True


def get_best_gesture(results, model_names):
    if len(results[0].boxes) == 0:
        return None, 0.0, None

    best_name = None
    best_conf = 0.0
    best_box = None

    for box in results[0].boxes:
        conf = float(box.conf[0].item())
        cls_id = int(box.cls[0].item())
        name = model_names[cls_id]

        if conf > best_conf:
            best_conf = conf
            best_name = name
            best_box = box.xyxy[0].tolist()

    return best_name, best_conf, best_box


def clamp(value, min_value, max_value):
    return max(min_value, min(max_value, value))


def median_point(points):
    xs = sorted([p[0] for p in points])
    ys = sorted([p[1] for p in points])
    mid = len(points) // 2
    return xs[mid], ys[mid]


def limit_step(new_x, new_y, old_x, old_y, max_step):
    dx = new_x - old_x
    dy = new_y - old_y
    dist = math.sqrt(dx * dx + dy * dy)

    if dist <= max_step or dist == 0:
        return new_x, new_y

    scale = max_step / dist
    limited_x = int(old_x + dx * scale)
    limited_y = int(old_y + dy * scale)
    return limited_x, limited_y


def map_camera_to_screen(x, y, frame_w, frame_h, screen_w, screen_h):
    if frame_w <= 2 * FRAME_MARGIN_X or frame_h <= 2 * FRAME_MARGIN_Y:
        raise ValueError("Camera resolution is too low for the configured margins.")
    x = max(FRAME_MARGIN_X, min(frame_w - FRAME_MARGIN_X, x))
    y = max(FRAME_MARGIN_Y, min(frame_h - FRAME_MARGIN_Y, y))

    usable_w = frame_w - 2 * FRAME_MARGIN_X
    usable_h = frame_h - 2 * FRAME_MARGIN_Y

    norm_x = (x - FRAME_MARGIN_X) / usable_w
    norm_y = (y - FRAME_MARGIN_Y) / usable_h

    screen_x = int(norm_x * (screen_w - 1))
    screen_y = int(norm_y * (screen_h - 1))
    return screen_x, screen_y


class Cursor:
    def __init__(self, hand_landmarker, screen_size):
        self.hand_landmarker = hand_landmarker
        self.screen_size = screen_size
        self.finger_history = deque(maxlen=LANDMARK_HISTORY)
        self.reset()

    def reset(self):
        self.smoothed_x = self.smoothed_y = None
        self.last_tip_x = self.last_tip_y = None
        self.finger_history.clear()

    def track(self, frame, timestamp_ms, point_box):
        import cv2
        import mediapipe as mp

        frame_h, frame_w = frame.shape[:2]

        if point_box is None:
            return None

        x1, y1, x2, y2 = point_box
        x1 = int(clamp(x1 - ROI_PADDING, 0, frame_w))
        y1 = int(clamp(y1 - ROI_PADDING, 0, frame_h))
        x2 = int(clamp(x2 + ROI_PADDING, 0, frame_w))
        y2 = int(clamp(y2 + ROI_PADDING, 0, frame_h))

        if x2 <= x1 or y2 <= y1:
            return None

        roi_bgr = frame[y1:y2, x1:x2]
        if roi_bgr.size == 0:
            return None

        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=roi_rgb)
        result = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return None

        landmarks = result.hand_landmarks[0]

        # Blend the fingertip with the adjacent joint to reduce jitter.
        tip = landmarks[8]
        dip = landmarks[7]

        roi_h, roi_w = roi_bgr.shape[:2]

        tip_x_roi = int((0.8 * tip.x + 0.2 * dip.x) * roi_w)
        tip_y_roi = int((0.8 * tip.y + 0.2 * dip.y) * roi_h)

        tip_x = x1 + tip_x_roi
        tip_y = y1 + tip_y_roi

        self.finger_history.append((tip_x, tip_y))
        stable_tip_x, stable_tip_y = median_point(self.finger_history)

        if self.last_tip_x is not None and self.last_tip_y is not None:
            dx = stable_tip_x - self.last_tip_x
            dy = stable_tip_y - self.last_tip_y
            dist = math.sqrt(dx * dx + dy * dy)

            if dist < CURSOR_DEADZONE:
                stable_tip_x = self.last_tip_x
                stable_tip_y = self.last_tip_y

        self.last_tip_x = stable_tip_x
        self.last_tip_y = stable_tip_y

        screen_x, screen_y = map_camera_to_screen(
            stable_tip_x, stable_tip_y, frame_w, frame_h, *self.screen_size
        )

        if self.smoothed_x is None or self.smoothed_y is None:
            self.smoothed_x, self.smoothed_y = screen_x, screen_y
        else:
            target_x = int(self.smoothed_x * SMOOTHING + screen_x * (1 - SMOOTHING))
            target_y = int(self.smoothed_y * SMOOTHING + screen_y * (1 - SMOOTHING))

            self.smoothed_x, self.smoothed_y = limit_step(
                target_x, target_y, self.smoothed_x, self.smoothed_y, MAX_CURSOR_STEP
            )
        return self.smoothed_x, self.smoothed_y


class Controller:
    """Debounce discrete commands and accelerate continuous scrolling."""

    def __init__(self, desktop=None):
        self.desktop = desktop
        self.enabled = True
        self.gesture = None
        self.count = 0
        self.started = 0
        self.last_scroll = self.last_click = self.last_action = -math.inf

    def update(self, gesture, now):
        if gesture != self.gesture:
            self.gesture = gesture
            self.count = 0
            self.started = now
        self.count = self.count + 1 if gesture else 0
        if not gesture or (not self.enabled and gesture != "palm"):
            return
        if gesture in ("one", "dislike"):
            if (
                self.count < SCROLL_START_FRAMES
                or now - self.last_scroll < SCROLL_INTERVAL
            ):
                return
            amount = min(
                SCROLL_MAX_AMOUNT,
                int(SCROLL_MIN_AMOUNT + (now - self.started) * SCROLL_ACCEL_PER_SEC),
            )
            self.last_scroll = now
            if self.desktop:
                self.desktop.scroll(amount if gesture == "one" else -amount)
            return
        if self.count < STABLE_FRAMES:
            return
        if gesture == "fist":
            if now - self.last_click >= CLICK_COOLDOWN:
                self.last_click = now
                self.count = 0
                if self.desktop:
                    self.desktop.click()
            return
        if gesture not in ("palm", "peace", "call", "like", "take_picture"):
            return
        if now - self.last_action < ACTION_COOLDOWN:
            return
        self.last_action = now
        self.count = 0
        if gesture == "palm":
            self.enabled = not self.enabled
        elif self.desktop:
            if gesture == "peace":
                self.desktop.hotkey("ctrl", "tab")
            elif gesture == "call":
                self.desktop.hotkey("ctrl", "shift", "tab")
            elif gesture == "like":
                self.desktop.press("enter")
            elif gesture == "take_picture":
                folder = ROOT / "screenshots"
                folder.mkdir(exist_ok=True)
                path = folder / f"screenshot_{int(time.time())}.png"
                self.desktop.screenshot(str(path))
                print(f"Saved {path}")


def run(camera, preview):
    for path in (GESTURE_MODEL, HAND_MODEL):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See model setup in README.md.")

    import cv2
    import pyautogui
    from mediapipe.tasks.python import BaseOptions, vision
    from ultralytics import YOLO

    pyautogui.FAILSAFE = True
    controller = Controller(None if preview else pyautogui)
    detector = YOLO(str(GESTURE_MODEL))
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.7,
    )
    title = "Gesture Browser Control"
    with vision.HandLandmarker.create_from_options(options) as hands:
        cursor = Cursor(hands, pyautogui.size())
        cap = cv2.VideoCapture(camera)
        try:
            if not cap.isOpened():
                raise RuntimeError(
                    f"Cannot open camera {camera}. Check permissions or try --camera 1."
                )
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Camera stopped delivering frames.")
                if MIRROR_CAMERA:
                    frame = cv2.flip(frame, 1)
                results = detector(frame, conf=YOLO_CONF, verbose=False)
                gesture, confidence, box = get_best_gesture(results, results[0].names)
                now = time.monotonic()
                controller.update(gesture, now)
                position = None
                if (
                    controller.enabled
                    and gesture == "point"
                    and controller.count >= STABLE_FRAMES
                ):
                    position = cursor.track(frame, int(now * 1000), box)
                    if position and not preview:
                        pyautogui.moveTo(*position, _pause=False)
                else:
                    cursor.reset()

                view = results[0].plot(labels=False)
                height, width = view.shape[:2]
                cv2.rectangle(
                    view,
                    (FRAME_MARGIN_X, FRAME_MARGIN_Y),
                    (width - FRAME_MARGIN_X, height - FRAME_MARGIN_Y),
                    (208, 194, 90),
                    1,
                )
                mode = "PREVIEW" if preview else "LIVE"
                state = "ON" if controller.enabled else "PAUSED"
                label = f"{gesture}  {confidence:.0%}" if gesture else "No gesture"
                cv2.rectangle(view, (0, 0), (width, 42), (32, 26, 20), -1)
                cv2.putText(
                    view,
                    f"{mode} / {state}    {label}",
                    (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (196, 244, 120),
                    2,
                    cv2.LINE_AA,
                )
                if position:
                    cv2.putText(
                        view,
                        f"Cursor {position}",
                        (14, height - 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )
                cv2.imshow(title, view)
                if (
                    cv2.waitKey(1) & 0xFF == 27
                    or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam index (default 0)"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Detect gestures without sending desktop actions",
    )
    args = parser.parse_args()
    run(args.camera, args.preview)


if __name__ == "__main__":
    main()
