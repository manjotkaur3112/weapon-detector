# Weapon Detector (low false-positive screening)

A Flask + TensorFlow web app that uses the MobileNetV2 model trained in
`train.ipynb` to screen **live RTSP streams (for example a phone camera)**,
images and videos for weapons.

The model is an image **classifier** (Weapon / Non-Weapon), so it gives one
weapon score per frame. It does not draw boxes around objects.

## What you can do

| Tab | What it does |
|---|---|
| Live stream | Connect to an RTSP / HTTP stream or a webcam, see a live verdict, a 30-second score chart and saved alert snapshots |
| Image | Score one image |
| Video | Score a video file about 4 times a second, see a timeline and the highest-scoring frames |

To keep false alarms low, two things are adjustable:

* **Alert threshold** - a frame only counts as a hit when its score reaches this value.
* **Confirm before alerting** - an alert needs several hits in the last few checks
  (default 3 of 5), so one odd frame never raises an alarm.

## Setup

1. Download `mobilenetv2_weapon_classifier.keras` from your Google Drive
   (saved by the last cells of `train.ipynb`) and put it in the **`model/`** folder.
2. Create and activate a virtual environment, then install the packages:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

3. Start the app:

```powershell
python app.py
```

4. Open http://127.0.0.1:5000

The top right of the page shows **Model ready** when the model loaded.
If it says *Model not loaded*, the banner under the header tells you why.

> Use the same TensorFlow version you trained with (the notebook used 2.21).
> A `.keras` file saved by a newer Keras may fail to load in an older one.

## Using a phone as the camera (RTSP)

1. Connect the phone and the computer to the **same Wi-Fi network**.
2. Install an IP camera app on the phone that offers an RTSP address
   (for example *IP Webcam* on Android) and start its server.
3. Copy the RTSP address the app shows, for example
   `rtsp://192.168.1.23:8080/h264_ulaw.sdp`.
4. Paste it into **Stream address** on the Live stream tab and select **Start screening**.

Tips

* The address format depends on the app - always use the one the app displays.
* If RTSP will not connect, many apps also give an `http://.../video` address. That works too.
* Enter `0` to use the webcam of the computer that runs the app.
* To **open the dashboard on the phone**, visit the "Phone / LAN" address printed in the
  terminal when the app starts (for example `http://192.168.1.10:5000`).
  Windows Firewall may ask to allow Python on private networks - allow it.
* The server listens on your local network. Do not expose port 5000 to the internet.

## Choosing a good threshold

At the default 0.5 cut-off, the notebook's test results flag about 31% of
non-weapon images (non-weapon recall 0.69). Raising the threshold trades a few
missed weapons for far fewer false alarms. To pick a value from data, add this
cell at the end of `train.ipynb` and use the printed threshold in the app:

```python
from sklearn.metrics import roc_curve

y_prob = model.predict(test_ds).ravel()          # or valid_ds
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

for target in (0.10, 0.05, 0.02):
    i = np.searchsorted(fpr, target, side="right") - 1
    print(f"False-positive rate <= {target:.0%}: threshold {thresholds[i]:.2f}, "
          f"weapon recall {tpr[i]:.0%}")
```

## Project structure

```text
weapon-detector/
├── app.py            Flask routes
├── detector.py       Model loading, live RTSP monitor, video analysis
├── requirements.txt
├── train.ipynb       Training notebook (unchanged)
├── model/            Put mobilenetv2_weapon_classifier.keras here
├── templates/        base.html, index.html
├── static/           style.css, script.js
├── alerts/           Alert snapshots (created automatically)
└── uploads/          Temporary video uploads (deleted after analysis)
```

## Settings in detector.py

| Name | Meaning | Default |
|---|---|---|
| `DEFAULT_THRESHOLD` | Starting threshold | 0.80 |
| `DEFAULT_CONFIRM_HITS` / `DEFAULT_CONFIRM_WINDOW` | Hits needed in the last N checks | 3 of 5 |
| `INFERENCE_FPS` | Live checks per second | 4 |
| `ALERT_COOLDOWN_SECONDS` | Minimum gap between saved alerts | 10 |

## Troubleshooting

| Problem | What to try |
|---|---|
| "Cannot reach the camera" | Check the phone app is running, both devices are on the same Wi-Fi, and the address is exactly as the app shows |
| Model not loaded | Confirm the `.keras` file is in `model/` and TensorFlow matches the training version |
| Live view is slow | Lower the camera resolution in the phone app (720p is plenty) |
| Video will not play in the page | The analysis is still valid; try converting to MP4 (H.264) |
