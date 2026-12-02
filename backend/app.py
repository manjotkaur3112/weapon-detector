"""
app.py
======
Flask web server for the Low-False-Positive Weapon Detector.

Run:  python app.py
Then open http://127.0.0.1:5000  (or the network address printed in the terminal
to open the same page on your phone).
"""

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



UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)

CORS(
    app,
    resources={
        r"/*": {
            "origins": [
                "https://weapon-detector-system.vercel.app"
            ]
        }
    },
    methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Requested-With"],
    max_age=86400
)

app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
# Allow the separately hosted Vercel frontend to call this API.
# Set FRONTEND_ORIGIN on Render to your exact Vercel URL for production.
FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "*")

@app.after_request
def add_cors_headers(response):
    origin = request.headers.get("Origin")

    if FRONTEND_ORIGIN == "*":
        response.headers["Access-Control-Allow-Origin"] = "*"
    elif origin == FRONTEND_ORIGIN:
        response.headers["Access-Control-Allow-Origin"] = origin

    response.headers["Access-Control-Allow-Headers"] = (
        "Content-Type, Authorization, X-Requested-With"
    )
    response.headers["Access-Control-Allow-Methods"] = (
        "GET, POST, OPTIONS"
    )
    response.headers["Vary"] = "Origin"

    return response


@app.route("/api/<path:path>", methods=["OPTIONS"])
def cors_preflight(path):
    return ("", 204)


app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024   

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}

classifier = WeaponClassifier()
monitor = StreamMonitor(classifier)



def allowed_file(filename, extensions):

    return "." in filename and filename.rsplit(".", 1)[1].lower() in extensions


def parse_source(text):
    """
    Turn what the user typed into something OpenCV can open.
        "0"                      -> webcam of the computer running this server
        "rtsp://192.168.1.5:..." -> live stream from a phone or IP camera
        "http://192.168.1.5:..." -> MJPEG stream (fallback for some phone apps)
    """

    text = (text or "").strip()

    if text.isdigit():
        return int(text)

    parsed = urlparse(text)

    if parsed.scheme.lower() in {"rtsp", "rtsps", "rtmp", "http", "https"} and parsed.netloc:
        return text

    raise ValueError(
        "Enter an address that starts with rtsp:// (or http://), "
        "for example rtsp://192.168.1.23:8080/h264_ulaw.sdp. "
        "Use 0 for this computer's webcam."
    )


def model_unavailable():

    return jsonify({"error": classifier.error or "The model is not loaded."}), 503



@app.route("/")
def home():
    return {
        "status": "success",
        "message": "Weapon Detector API is running",
        "frontend": "http://127.0.0.1:5500"
    }

@app.route("/api/info")
def info():

    port = request.host.split(":")[-1] if ":" in request.host else "5000"

    return jsonify({
        "model_ready": classifier.ready,
        "model_error": classifier.error,
        "model_file": classifier.path.name,
        "image_size": classifier.image_size,
        "default_threshold": DEFAULT_THRESHOLD,
        "network_url": f"http://{lan_ip()}:{port}",
    })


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

        print(f"IMAGE RECEIVED: {width}x{height}", flush=True)

        started = time.time()

        probability = classifier.predict(image)

        inference_time = round((time.time() - started) * 1000)

        print(
            f"IMAGE PREDICTION SUCCESS: {probability:.4f}",
            flush=True
        )

        return jsonify({
            "probability": round(probability, 4),
            "width": width,
            "height": height,
            "inference_ms": inference_time,
        })

    except Exception as error:

        app.logger.exception("IMAGE PREDICTION FAILED")

        return jsonify({
            "error": "Image prediction failed. Check backend logs.",
            "details": str(error)
        }), 500



@app.route("/api/video", methods=["POST"])
def check_video():

    if not classifier.ready:
        return model_unavailable()

    file = request.files.get("file")

    if file is None or not file.filename:
        return jsonify({"error": "Please choose a video."}), 400

    if not allowed_file(file.filename, VIDEO_EXTENSIONS):
        return jsonify({"error": "Use an MP4, AVI, MOV, MKV or WebM video."}), 400

    extension = os.path.splitext(file.filename)[1].lower()
    path = os.path.join(UPLOAD_FOLDER, uuid.uuid4().hex + extension)

    file.save(path)

    try:
        return jsonify(analyse_video(path, classifier))

    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    finally:
        os.remove(path)     


@app.route("/api/live/start", methods=["POST"])
def live_start():

    if not classifier.ready:
        return model_unavailable()

    body = request.get_json(silent=True) or {}

    try:
        source = parse_source(body.get("source"))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    if "threshold" in body:
        monitor.update_settings(threshold=body["threshold"])

    monitor.start(source)

    return jsonify(monitor.status())


@app.route("/api/live/stop", methods=["POST"])
def live_stop():

    monitor.stop()

    return jsonify(monitor.status())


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
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid settings."}), 400

    return jsonify(settings)


@app.route("/live.mjpg")
def live_video():
    """Annotated live video. The <img> tag in the page shows it directly."""

    return Response(
        monitor.frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )



@app.route("/api/alerts")
def alerts():

    return jsonify({
        "version": monitor.alerts_version,
        "alerts": monitor.alerts,
    })


@app.route("/api/alerts/clear", methods=["POST"])
def alerts_clear():

    monitor.clear_alerts()

    return jsonify({"version": monitor.alerts_version, "alerts": []})


@app.route("/alerts/<path:filename>")
def alert_picture(filename):

    return send_from_directory(ALERT_DIR, filename)


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({"error": "The file is larger than 100 MB."}), 413


if __name__ == "__main__":

    print("\n  Weapon Detector is running")
    print("  This computer : http://127.0.0.1:3000")
    print(f"  Phone / LAN   : http://{lan_ip()}:3000\n")

    if not classifier.ready:
        print(f"  WARNING: {classifier.error}\n")

    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 3000)), debug=False, threaded=True)
