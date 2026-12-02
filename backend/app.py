
import os
import time
import uuid
from urllib.parse import urlparse

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    request,
    send_from_directory,
)
from flask_cors import CORS

from detector import (
    ALERT_DIR,
    BASE_DIR,
    DEFAULT_THRESHOLD,
    StreamMonitor,
    WeaponClassifier,
    analyse_video,
    lan_ip,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}

FRONTEND_ORIGINS = [
    "https://weapon-detector-system.vercel.app",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
]

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

# Configure CORS only once.
CORS(
    app,
    resources={
        r"/api/*": {
            "origins": FRONTEND_ORIGINS
        },
        r"/live.mjpg": {
            "origins": FRONTEND_ORIGINS
        },
        r"/alerts/*": {
            "origins": FRONTEND_ORIGINS
        },
    },
    methods=["GET", "POST", "OPTIONS"],
    allow_headers=[
        "Content-Type",
        "Authorization",
        "X-Requested-With",
    ],
    max_age=86400,
)

# Load the model once when the application starts.
classifier = WeaponClassifier()
monitor = StreamMonitor(classifier)


# --------------------------------------------------
# COMMON FUNCTIONS
# --------------------------------------------------

def allowed_file(filename, extensions):
    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower() in extensions
    )


def model_unavailable():
    return jsonify({
        "error": classifier.error or "The model is not loaded."
    }), 503


def parse_source(source_text):
    """
    Supported sources:

    0:
        Webcam attached to the computer running Flask.

    rtsp://...:
        Network camera or phone stream reachable by the server.

    http://...:
        Network video stream reachable by the server.
    """

    source_text = (source_text or "").strip()

    if source_text.isdigit():
        return int(source_text)

    parsed = urlparse(source_text)

    if (
        parsed.scheme.lower() in {
            "rtsp", "rtsps", "rtmp", "http", "https"
        }
        and parsed.netloc
    ):
        return source_text

    raise ValueError(
        "Enter a valid camera source. Use 0 for a webcam "
        "attached to the Flask computer, or provide a valid "
        "RTSP/HTTP stream URL."
    )


def remove_file(path):
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            app.logger.exception("Could not remove temporary file: %s", path)


# --------------------------------------------------
# HOME AND MODEL INFORMATION
# --------------------------------------------------

@app.route("/")
def home():
    return jsonify({
        "status": "success",
        "message": "Weapon Detector API is running",
        "frontend": "https://weapon-detector-system.vercel.app",
    })


@app.route("/api/info")
def info():
    port = os.environ.get("PORT", "5000")

    return jsonify({
        "model_ready": classifier.ready,
        "model_error": classifier.error,
        "model_file": classifier.path.name,
        "image_size": classifier.image_size,
        "default_threshold": DEFAULT_THRESHOLD,
        "network_url": f"http://{lan_ip()}:{port}",
    })


# --------------------------------------------------
# IMAGE DETECTION
# --------------------------------------------------

@app.route("/api/image", methods=["POST"])
def check_image():

    if not classifier.ready:
        return model_unavailable()

    try:
        file = request.files.get("file")

        if file is None or not file.filename:
            return jsonify({"error": "Please choose an image."}), 400

        if not allowed_file(file.filename, IMAGE_EXTENSIONS):
            return jsonify({
                "error": "Use a JPG, PNG, BMP or WebP image."
            }), 400

        data = np.frombuffer(file.read(), np.uint8)

        if data.size == 0:
            return jsonify({"error": "The uploaded image is empty."}), 400

        image = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({
                "error": "This image could not be read."
            }), 400

        height, width = image.shape[:2]

        app.logger.info("IMAGE RECEIVED: %sx%s", width, height)

        started = time.time()
        probability = classifier.predict(image)
        inference_time = round((time.time() - started) * 1000)

        app.logger.info(
            "IMAGE PREDICTION SUCCESS: %.4f",
            probability,
        )

        return jsonify({
            "probability": round(float(probability), 4),
            "width": width,
            "height": height,
            "inference_ms": inference_time,
        })

    except Exception as error:
        app.logger.exception("IMAGE PREDICTION FAILED")

        return jsonify({
            "error": "Image prediction failed. Check backend logs.",
            "details": str(error),
        }), 500


# --------------------------------------------------
# VIDEO DETECTION
# --------------------------------------------------

@app.route("/api/video", methods=["POST"])
def check_video():

    if not classifier.ready:
        return model_unavailable()

    path = None

    try:
        file = request.files.get("file")

        if file is None or not file.filename:
            return jsonify({"error": "Please choose a video."}), 400

        if not allowed_file(file.filename, VIDEO_EXTENSIONS):
            return jsonify({
                "error": "Use an MP4, AVI, MOV, MKV or WebM video."
            }), 400

        extension = os.path.splitext(file.filename)[1].lower()
        path = os.path.join(
            UPLOAD_FOLDER,
            uuid.uuid4().hex + extension,
        )

        file.save(path)

        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return jsonify({"error": "The uploaded video is empty."}), 400

        # Check whether OpenCV can open the uploaded video.
        capture = cv2.VideoCapture(path)

        if not capture.isOpened():
            capture.release()
            return jsonify({
                "error": "OpenCV could not open this video. Try an MP4 video."
            }), 400

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        capture.release()

        if frame_count <= 0 or fps <= 0:
            return jsonify({
                "error": "Could not read the video's frame information."
            }), 400

        duration = frame_count / fps

        app.logger.info(
            "VIDEO RECEIVED: %sx%s, frames=%s, fps=%.2f, duration=%.2fs",
            width,
            height,
            frame_count,
            fps,
            duration,
        )

        started = time.time()

        # Keep the existing detector function and response format.
        result = analyse_video(path, classifier)

        elapsed = round(time.time() - started, 2)

        app.logger.info(
            "VIDEO ANALYSIS COMPLETED in %s seconds",
            elapsed,
        )

        return jsonify(result)

    except ValueError as error:
        app.logger.warning("VIDEO VALIDATION FAILED: %s", error)
        return jsonify({"error": str(error)}), 400

    except Exception as error:
        app.logger.exception("VIDEO ANALYSIS FAILED")

        return jsonify({
            "error": "Video analysis failed. Check Render logs.",
            "details": str(error),
        }), 500

    finally:
        remove_file(path)


# --------------------------------------------------
# LIVE CAMERA
# --------------------------------------------------


@app.route("/api/live/browser/start", methods=["POST"])
def live_browser_start():

    if not classifier.ready:
        return model_unavailable()

    try:
        result = monitor.start_browser()
        app.logger.info("BROWSER CAMERA SESSION STARTED")
        return jsonify(result)

    except Exception as error:
        app.logger.exception("BROWSER CAMERA START FAILED")

        return jsonify({
            "error": "Could not start browser camera detection.",
            "details": str(error),
        }), 500


@app.route("/api/live/frame", methods=["POST"])
def live_browser_frame():

    if not classifier.ready:
        return model_unavailable()

    try:
        file = request.files.get("frame")

        if file is None:
            return jsonify({"error": "No camera frame received."}), 400

        image_data = np.frombuffer(file.read(), np.uint8)

        if image_data.size == 0:
            return jsonify({"error": "Received an empty camera frame."}), 400

        frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Could not decode camera frame."}), 400

        result = monitor.process_browser_frame(frame)

        return jsonify(result)

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    except RuntimeError as error:
        return jsonify({"error": str(error)}), 409

    except Exception as error:
        app.logger.exception("BROWSER CAMERA FRAME FAILED")

        return jsonify({
            "error": "Browser camera prediction failed.",
            "details": str(error),
        }), 500


@app.route("/api/live/start", methods=["POST"])
def live_start():

    if not classifier.ready:
        return model_unavailable()

    body = request.get_json(silent=True) or {}

    try:
        source = parse_source(body.get("source"))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    # A camera index such as 0 refers to the server's webcam.
    # It does NOT refer to the browser user's webcam on Render.
    if os.environ.get("RENDER") and isinstance(source, int):
        return jsonify({
            "error": (
                "The deployed Render server cannot access your "
                "computer's webcam. Browser live-camera support "
                "requires capturing webcam frames in the frontend "
                "and sending them to the backend."
            )
        }), 400

    try:
        if "threshold" in body:
            monitor.update_settings(threshold=body["threshold"])

        monitor.start(source)

        return jsonify(monitor.status())

    except Exception as error:
        app.logger.exception("LIVE CAMERA START FAILED")

        return jsonify({
            "error": "Could not start live detection.",
            "details": str(error),
        }), 500


@app.route("/api/live/stop", methods=["POST"])
def live_stop():

    try:
        monitor.stop()
        return jsonify(monitor.status())

    except Exception as error:
        app.logger.exception("LIVE CAMERA STOP FAILED")

        return jsonify({
            "error": "Could not stop live detection.",
            "details": str(error),
        }), 500


@app.route("/api/live/status")
def live_status():
    return jsonify(monitor.status())


@app.route("/api/live/settings", methods=["POST"])
def live_settings():

    body = request.get_json(silent=True) or {}

    try:
        settings = monitor.update_settings(
            threshold=body.get("threshold"),
            confirm_hits=body.get("confirm_hits"),
            confirm_window=body.get("confirm_window"),
        )

        return jsonify(settings)

    except (TypeError, ValueError):
        return jsonify({"error": "Invalid settings."}), 400

    except Exception as error:
        app.logger.exception("LIVE SETTINGS UPDATE FAILED")

        return jsonify({
            "error": "Could not update live settings.",
            "details": str(error),
        }), 500


@app.route("/live.mjpg")
def live_video():
    """Stream annotated live video to the frontend."""

    return Response(
        monitor.frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )


# --------------------------------------------------
# ALERTS
# --------------------------------------------------

@app.route("/api/alerts")
def alerts():

    return jsonify({
        "version": monitor.alerts_version,
        "alerts": monitor.alerts,
    })


@app.route("/api/alerts/clear", methods=["POST"])
def alerts_clear():

    monitor.clear_alerts()

    return jsonify({
        "version": monitor.alerts_version,
        "alerts": [],
    })


@app.route("/alerts/<path:filename>")
def alert_picture(filename):
    return send_from_directory(ALERT_DIR, filename)


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "The uploaded file is larger than 100 MB."
    }), 413


@app.errorhandler(500)
def internal_server_error(error):
    app.logger.exception("INTERNAL SERVER ERROR")

    return jsonify({
        "error": "Internal server error. Check backend logs."
    }), 500


# --------------------------------------------------
# START SERVER
# --------------------------------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    print("\nWeapon Detector is running")
    print(f"Local URL: http://127.0.0.1:{port}")
    print(f"LAN URL:   http://{lan_ip()}:{port}")

    if not classifier.ready:
        print(f"WARNING: {classifier.error}")

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
        threaded=True,
    )
