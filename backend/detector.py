"""
detector.py
===========
Everything that touches the trained model lives in this file.

    1. WeaponClassifier  - loads the MobileNetV2 model from train.ipynb
                           and scores images / video frames
    2. annotate_frame    - draws the status border and label on a frame
    3. StreamMonitor     - reads a live RTSP stream (for example from a phone),
                           scores it several times per second and raises alerts
    4. analyse_video     - scores an uploaded video file at regular intervals

The model is a binary classifier (Non-Weapon = 0, Weapon = 1) with a sigmoid
output, so every score is a "weapon probability" between 0 and 1.
"""

import os

# These must be set BEFORE cv2 / tensorflow are imported.
# RTSP over TCP is far more reliable than UDP on home Wi-Fi.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Limit TensorFlow CPU usage on Render
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import base64
import math
import socket
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass


# ---------------------------------------------------------------
# 1. Settings you may want to change
# ---------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
ALERT_DIR = BASE_DIR / "alerts"

MODEL_FILE_NAME = "weapon_model.keras"   # saved by train.ipynb

# A frame counts as a "hit" when its weapon probability reaches this value.
# Higher value = fewer false alarms, but a weapon may be missed.
DEFAULT_THRESHOLD = 0.80

# An alert is raised only when at least CONFIRM_HITS of the last
# CONFIRM_WINDOW scored frames are hits. One odd frame never triggers it.
DEFAULT_CONFIRM_HITS = 3
DEFAULT_CONFIRM_WINDOW = 5

INFERENCE_FPS = 4            # how many times per second the live stream is scored
HISTORY_LENGTH = 120         # probabilities kept for the live chart (about 30 s)
ALERT_COOLDOWN_SECONDS = 10  # minimum gap between two saved alerts
MAX_ALERTS_KEPT = 30
STREAM_MAX_WIDTH = 960       # frames are shrunk to this width before streaming
RECONNECT_DELAY_SECONDS = 2
STREAM_TIMEOUT_MS = 8000

VIDEO_SAMPLES_PER_SECOND = 4
VIDEO_MAX_SAMPLES = 600
VIDEO_TOP_FRAMES = 12


# ---------------------------------------------------------------
# 2. Model loading and prediction
# ---------------------------------------------------------------

def find_model_path():
    """Return the model file to load (env variable > default name > any .keras)."""

    from_env = os.environ.get("WEAPON_MODEL_PATH")

    if from_env:
        return Path(from_env)

    preferred = MODEL_DIR / MODEL_FILE_NAME

    if preferred.exists():
        return preferred

    others = sorted(MODEL_DIR.glob("*.keras")) + sorted(MODEL_DIR.glob("*.h5"))

    return others[0] if others else preferred


class WeaponClassifier:
    """Loads the trained model once and scores BGR frames (OpenCV format)."""

    def __init__(self, path=None):

        self.path = Path(path) if path else find_model_path()
        self.model = None
        self.error = None
        self.image_size = 224

        # Only one thread may use the model at a time.
        self._lock = threading.Lock()

        self._load()

    def _load(self):

        if not self.path.exists():
            self.error = (
                f"Model file not found. Copy {MODEL_FILE_NAME} "
                f"from your Drive into the 'model' folder."
            )
            return
    
        try:
            print("MODEL: Loading model...", flush=True)
    
            self.model = tf.keras.models.load_model(
                self.path,
                compile=False
            )
    
            self.image_size = int(self.model.input_shape[1])
    
            print("MODEL: Loaded successfully.", flush=True)
            print("MODEL: Running warm-up prediction...", flush=True)
    
            dummy = np.zeros(
                (1, self.image_size, self.image_size, 3),
                dtype=np.float32
            )
    
            output = self.model(dummy, training=False)
            np.asarray(output)
    
            print("MODEL: Warm-up successful.", flush=True)
    
        except Exception as error:
            self.model = None
            self.error = f"Could not load the model: {error}"
            print(f"MODEL ERROR: {error}", flush=True)

    @property
    def ready(self):
        return self.model is not None

    def _prepare(self, frame_bgr):
        """Same steps as train.ipynb: resize to 224x224, RGB, MobileNetV2 scaling."""

        size = self.image_size

        resized = cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype("float32")

        return preprocess_input(rgb)

    def predict_batch(self, frames_bgr):
        """Return weapon probabilities for the supplied frames."""
    
        print("PREDICTION: Preparing image...", flush=True)
    
        batch = np.stack([
            self._prepare(frame) for frame in frames_bgr
        ]).astype(np.float32)
    
        print("PREDICTION: Starting model inference...", flush=True)
    
        with self._lock:
            output = self.model(batch, training=False)
    
        probabilities = np.asarray(output).reshape(-1)
    
        print("PREDICTION: Completed successfully.", flush=True)
    
        return [float(p) for p in probabilities]

    def predict(self, frame_bgr):
        return self.predict_batch([frame_bgr])[0]


# ---------------------------------------------------------------
# 3. Drawing the status on a frame
# ---------------------------------------------------------------

# Colours are BGR because OpenCV uses BGR order.
VERDICT_STYLE = {
    "idle":    ((110, 110, 110), "Starting"),
    "clear":   ((92, 127, 30),   "No weapon detected"),
    "suspect": ((31, 121, 183),  "Possible weapon"),
    "alert":   ((47, 47, 198),   "Weapon detected"),
}


def annotate_frame(frame, probability, verdict, show_label=True):
    """Draw a coloured border (when not clear) and, optionally, a label at the bottom left."""

    height, width = frame.shape[:2]

    color, text = VERDICT_STYLE.get(verdict, VERDICT_STYLE["idle"])

    if verdict in ("suspect", "alert"):
        border = max(4, width // 150)
        cv2.rectangle(frame, (0, 0), (width - 1, height - 1), color, border * 2)

    if not show_label:
        return frame

    label = text if probability is None else f"{text}  {probability * 100:.0f}%"

    scale = max(0.8, width / 1280)
    thickness = max(1, int(scale * 2))
    pad = int(12 * scale)

    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )

    x0 = pad
    y1 = height - pad
    y0 = y1 - text_h - baseline - pad

    cv2.rectangle(frame, (x0, y0), (x0 + text_w + pad * 2, y1), color, -1)

    cv2.putText(
        frame, label, (x0 + pad, y1 - baseline - pad // 2),
        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA
    )

    return frame


def shrink(frame, max_width):
    """Return a copy of the frame that is at most max_width pixels wide."""

    height, width = frame.shape[:2]

    if width <= max_width:
        return frame.copy()

    new_height = int(height * max_width / width)

    return cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------
# 4. Small helpers
# ---------------------------------------------------------------

def mask_url(source):
    """Hide the password of a stream address before showing it in the browser."""

    if isinstance(source, int):
        return f"Webcam {source}"

    parsed = urlparse(str(source))

    if parsed.password:
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        return parsed._replace(netloc=f"{parsed.username}:***@{host}{port}").geturl()

    return str(source)


def lan_ip():
    """This computer's address on the local network (used to open the page on a phone)."""

    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        probe.connect(("10.255.255.255", 1))   # no data is sent
        return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        probe.close()


def open_capture(source):
    """Open an RTSP / HTTP stream, a video file or a local webcam index."""

    if isinstance(source, int):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        capture = cv2.VideoCapture(source, backend)
    else:
        capture = cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_TIMEOUT_MS,
            ],
        )

    # Keep the buffer tiny so we always look at the newest frame.
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return capture


# ---------------------------------------------------------------
# 5. Live stream monitor
# ---------------------------------------------------------------

class _Session:
    """All the data for one run of the monitor (Start ... Stop)."""

    def __init__(self, source):

        self.source = source
        self.stop = threading.Event()
        self.lock = threading.Lock()

        self.state = "connecting"      # connecting / live / reconnecting
        self.message = ""

        self.frame = None              # newest frame from the camera
        self.frame_id = 0
        self.resolution = ""
        self.fps = 0.0

        self.probability = None        # newest score
        self.verdict = "idle"          # idle / clear / suspect / alert
        self.inference_ms = 0.0
        self.history = deque(maxlen=HISTORY_LENGTH)
        self.recent_hits = deque(maxlen=20)
        self.last_alert_time = 0.0

        self.started_at = time.time()


class StreamMonitor:
    """
    Two background threads do the work:

      reader thread     - keeps reading the stream as fast as it arrives.
                          Always keeping only the newest frame stops the
                          video from falling behind (lag) on slow computers.
      inference thread  - takes the newest frame INFERENCE_FPS times a second,
                          scores it and decides: clear / checking / alert.

    The browser gets the annotated video from frames() and the numbers
    from status().
    """

    def __init__(self, classifier):

        self.classifier = classifier
        self.session = None
        self.lock = threading.Lock()

        self.settings = {
            "threshold": DEFAULT_THRESHOLD,
            "confirm_hits": DEFAULT_CONFIRM_HITS,
            "confirm_window": DEFAULT_CONFIRM_WINDOW,
        }

        self.alerts = []          # newest first
        self.alerts_version = 0   # changes whenever the alert list changes
        self._alert_number = 0

        ALERT_DIR.mkdir(exist_ok=True)

    # ----- start / stop -----------------------------------------

    def start(self, source):
        self.stop()
    
        session = _Session(source)
    
        with self.lock:
            self.session = session
    
        threading.Thread(target=self._reader_loop, args=(session,), daemon=True).start()
        threading.Thread(target=self._inference_loop, args=(session,), daemon=True).start()


    
    def start_browser(self):
        """Start a live session whose frames arrive from the user's browser."""

        self.stop()

        session = _Session("Browser camera")

        with self.lock:
            self.session = session

        session.state = "connecting"
        session.message = "Waiting for browser camera frames."

        return self.status()

    def process_browser_frame(self, frame):
        """Score one frame captured by the user's browser."""

        with self.lock:
            session = self.session

        if session is None or session.source != "Browser camera":
            raise RuntimeError("Browser camera session is not running.")

        if frame is None or frame.size == 0:
            raise ValueError("Received an empty camera frame.")

        started = time.time()

        with session.lock:
            session.frame = frame.copy()
            session.frame_id += 1
            session.resolution = f"{frame.shape[1]}x{frame.shape[0]}"

            previous_time = getattr(session, "browser_frame_time", None)

            if previous_time is not None:
                elapsed = time.time() - previous_time
                if elapsed > 0:
                    session.fps = 1.0 / elapsed

            session.browser_frame_time = time.time()

        probability = self.classifier.predict(frame)

        session.inference_ms = (time.time() - started) * 1000
        session.state = "live"
        session.message = ""

        self._update_verdict(session, probability, frame)

        return self.status()


    def stop(self):

        with self.lock:
            session, self.session = self.session, None

        if session:
            session.stop.set()

    # ----- settings ---------------------------------------------

    def update_settings(self, threshold=None, confirm_hits=None, confirm_window=None):

        if threshold is not None:
            self.settings["threshold"] = min(0.99, max(0.05, float(threshold)))

        if confirm_window is not None:
            self.settings["confirm_window"] = min(10, max(1, int(confirm_window)))

        if confirm_hits is not None:
            self.settings["confirm_hits"] = max(1, int(confirm_hits))

        # hits can never be larger than the window
        self.settings["confirm_hits"] = min(
            self.settings["confirm_hits"], self.settings["confirm_window"]
        )

        return dict(self.settings)

    # ----- thread 1: read the camera ----------------------------

    def _reader_loop(self, session):

        capture = None
        window_start = time.time()
        window_frames = 0
        is_file = isinstance(session.source, str) and os.path.isfile(session.source)

        while not session.stop.is_set():

            if capture is None:

                capture = open_capture(session.source)

                if not capture.isOpened():
                    capture.release()
                    capture = None
                    session.state = "reconnecting" if session.frame is not None else "connecting"
                    session.message = (
                        "Cannot reach the camera. Check the address, that the phone "
                        "app is running and that both devices are on the same Wi-Fi."
                    )
                    session.stop.wait(RECONNECT_DELAY_SECONDS)
                    continue

                # start counting frames only once the camera is really open
                window_start, window_frames = time.time(), 0

            success, frame = capture.read()

            if not success or frame is None:
                capture.release()
                capture = None
                session.state = "reconnecting"
                session.message = "The stream was interrupted. Reconnecting."
                session.stop.wait(RECONNECT_DELAY_SECONDS if not is_file else 0)
                continue

            # frames per second = frames counted over the last second
            window_frames += 1
            elapsed = time.time() - window_start

            if elapsed >= 1.0:
                session.fps = window_frames / elapsed
                window_start, window_frames = time.time(), 0

            with session.lock:
                session.frame = frame
                session.frame_id += 1
                session.resolution = f"{frame.shape[1]}x{frame.shape[0]}"

            session.state = "live"
            session.message = ""

            if is_file:   # a video file would otherwise play at full speed
                session.stop.wait(0.033)

        if capture is not None:
            capture.release()

    # ----- thread 2: score the newest frame ---------------------

    def _inference_loop(self, session):

        last_frame_id = -1
        interval = 1.0 / INFERENCE_FPS

        while not session.stop.is_set():

            started = time.time()

            with session.lock:
                frame, frame_id = session.frame, session.frame_id

            if frame is None or frame_id == last_frame_id:
                session.stop.wait(0.05)
                continue

            last_frame_id = frame_id

            try:
                probability = self.classifier.predict(frame)
            except Exception as error:
                session.message = f"Prediction failed: {error}"
                session.stop.wait(1)
                continue

            session.inference_ms = (time.time() - started) * 1000
            self._update_verdict(session, probability, frame)

            session.stop.wait(max(0.0, interval - (time.time() - started)))

    def _update_verdict(self, session, probability, frame):

        threshold = self.settings["threshold"]
        needed = self.settings["confirm_hits"]
        window = self.settings["confirm_window"]

        is_hit = probability >= threshold

        session.recent_hits.append(is_hit)
        hits_in_window = sum(list(session.recent_hits)[-window:])

        if hits_in_window >= needed:
            verdict = "alert"
        elif is_hit:
            verdict = "suspect"
        else:
            verdict = "clear"

        session.probability = probability
        session.verdict = verdict
        session.history.append(round(probability, 4))

        cooled_down = time.time() - session.last_alert_time > ALERT_COOLDOWN_SECONDS

        if verdict == "alert" and cooled_down:
            session.last_alert_time = time.time()
            self._save_alert(session, probability, frame)

    def _save_alert(self, session, probability, frame):

        self._alert_number += 1

        picture = annotate_frame(shrink(frame, STREAM_MAX_WIDTH), probability, "alert")

        stamp = datetime.now()
        file_name = f"alert_{stamp:%Y%m%d_%H%M%S}_{self._alert_number}.jpg"
        cv2.imwrite(str(ALERT_DIR / file_name), picture)

        with self.lock:
            self.alerts.insert(0, {
                "id": self._alert_number,
                "time": stamp.strftime("%H:%M:%S"),
                "date": stamp.strftime("%d %b %Y"),
                "probability": round(probability, 4),
                "image": f"/alerts/{file_name}",
                "source": mask_url(session.source),
            })

            # forget the oldest alerts (and their pictures)
            while len(self.alerts) > MAX_ALERTS_KEPT:
                old = self.alerts.pop()
                (ALERT_DIR / Path(old["image"]).name).unlink(missing_ok=True)

            self.alerts_version += 1

    def clear_alerts(self):

        with self.lock:
            for alert in self.alerts:
                (ALERT_DIR / Path(alert["image"]).name).unlink(missing_ok=True)

            self.alerts = []
            self.alerts_version += 1

    # ----- what the browser asks for ----------------------------

    def status(self):

        session = self.session

        result = {
            "running": session is not None,
            "state": "stopped",
            "message": "",
            "settings": dict(self.settings),
            "alerts_version": self.alerts_version,
        }

        if session is None:
            return result

        result.update({
            "state": session.state,
            "message": session.message,
            "source": mask_url(session.source),
            "probability": session.probability,
            "verdict": session.verdict,
            "history": list(session.history),
            "fps": round(session.fps, 1),
            "inference_ms": round(session.inference_ms),
            "resolution": session.resolution,
            "uptime_seconds": int(time.time() - session.started_at),
        })

        return result

    def frames(self):
        """Generator of MJPEG parts: the live video with the status drawn on it."""

        session = self.session
        last_frame_id = -1

        while session is not None and session is self.session and not session.stop.is_set():

            with session.lock:
                frame, frame_id = session.frame, session.frame_id

            if frame is None or frame_id == last_frame_id:
                time.sleep(0.02)
                continue

            last_frame_id = frame_id

            # no label on the live video: the page shows the verdict right below it
            picture = annotate_frame(
                shrink(frame, STREAM_MAX_WIDTH),
                session.probability,
                session.verdict,
                show_label=False,
            )

            success, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 80])

            if not success:
                continue

            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                + jpeg.tobytes()
                + b"\r\n"
            )


# ---------------------------------------------------------------
# 6. Video file analysis
# ---------------------------------------------------------------

def _jpeg_data_uri(frame, width=480):

    small = shrink(frame, width)
    _, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])

    return "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode()



def analyse_video(path, classifier):
    """
    Analyse an uploaded video using a limited number of sampled frames.
    Returns probabilities and the most suspicious frames.
    """

    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        capture.release()
        raise ValueError("Could not open the video. Please upload a valid video.")

    started = time.time()

    try:
        # Read video metadata safely
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)

        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0

        if not math.isfinite(total_frames) or total_frames < 0:
            total_frames = 0

        total_frames = int(total_frames)

        # Sample at most 1 frame per second
        samples_per_second = 1
        max_samples = 60

        step = max(1, round(fps / samples_per_second))

        if total_frames > 0:
            estimated_samples = math.ceil(total_frames / step)

            if estimated_samples > max_samples:
                step = max(step, math.ceil(total_frames / max_samples))

        times = []
        probabilities = []
        best_in_bucket = {}
        batch = []

        
        def score_batch():
            if not batch:
                return
        
            # Process one frame at a time to reduce peak memory usage.
            for moment, frame in batch:
        
                score = classifier.predict(frame)
        
                times.append(round(moment, 2))
                probabilities.append(round(float(score), 4))
        
                bucket = int(moment // 2)
        
                if (
                    bucket not in best_in_bucket
                    or score > best_in_bucket[bucket][0]
                ):
                    best_in_bucket[bucket] = (
                        float(score),
                        moment,
                        frame.copy()
                    )
        
            batch.clear()


        index = 0

        while True:
            success = capture.grab()

            if not success:
                break

            if index % step == 0:
                success, frame = capture.retrieve()

                if success and frame is not None:
                    reduced_frame = shrink(frame, 640)
                    batch.append((index / fps, reduced_frame))

                    # Smaller batches reduce peak memory use
                    if len(batch) >= 4:
                        score_batch()

            index += 1

        if batch:
            score_batch()

        if not times:
            raise ValueError(
                "No frames could be read. Try another video file."
            )

        # Keep the most suspicious frames
        best = sorted(
            best_in_bucket.values(),
            key=lambda item: item[0],
            reverse=True
        )

        best = best[:VIDEO_TOP_FRAMES]
        best.sort(key=lambda item: item[1])

        duration = index / fps

        return {
            "duration": round(duration, 2),
            "fps": round(fps, 2),
            "times": times,
            "probabilities": probabilities,
            "top_frames": [
                {
                    "t": round(moment, 2),
                    "p": round(score, 4),
                    "image": _jpeg_data_uri(frame)
                }
                for score, moment, frame in best
            ],
            "analysis_seconds": round(time.time() - started, 1)
        }

    finally:
        capture.release()
