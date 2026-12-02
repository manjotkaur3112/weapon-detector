# Weapon Detector — Vercel frontend + Render backend

## New structure

```text
weapon-detector/
├── backend/                 # Deploy this folder as a Render Web Service
│   ├── app.py
│   ├── detector.py
│   ├── requirements.txt
│   ├── model/
│   │   └── weapon_model.keras
│   ├── alerts/
│   └── uploads/
└── frontend/                # Deploy this folder to Vercel
    ├── index.html
    ├── vercel.json
    └── assets/
        ├── config.js
        ├── script.js
        └── style.css
```

## Deploy backend to Render

1. Push this project to GitHub.
2. In Render, create **New → Web Service**, select the repository.
3. Set **Root Directory** to `backend`.
4. Runtime: Python.
5. Build command: `pip install -r requirements.txt`
6. Start command: `gunicorn app:app --workers 1 --threads 4 --timeout 300`
7. Add environment variable `FRONTEND_ORIGIN` with your exact Vercel URL, e.g. `https://your-project.vercel.app`.
8. Deploy and copy the Render service URL.

The included model is a TensorFlow `.keras` file. TensorFlow is large, so it belongs on Render, not in a Vercel Function. Choose a Render instance with enough RAM for TensorFlow; free instances may sleep or run out of memory.

## Deploy frontend to Vercel

1. In Vercel, import the same GitHub repository.
2. Set **Root Directory** to `frontend`.
3. Framework Preset: Other.
4. Build command: leave empty.
5. Output Directory: `.`.
6. Before deploying, edit `frontend/assets/config.js` and replace `https://YOUR-RENDER-BACKEND.onrender.com` with your real Render URL.
7. Deploy.

## Important: bounding boxes

The current `weapon_model.keras` is a **binary image classifier**, not an object-detection model. It returns one weapon probability for the whole image. It does not return object coordinates, so drawing a box around the actual weapon would be fabricated and unreliable.

To produce genuine bounding boxes, train/use an object detector (for example YOLO) with bounding-box annotations and class labels, then integrate its inference output (`x1, y1, x2, y2, confidence, class`) into `/api/image`, video frame analysis, and live-stream frames. The current classifier can remain as an image-level secondary screening score if desired.

## Current deployment limitations

- The browser camera (`0`) means the camera attached to the machine running the backend. A Render server cannot access the visitor's laptop webcam directly.
- RTSP/IP camera streams must be reachable from the Render server; private home-network RTSP addresses normally are not reachable from Render.
- The app currently stores alert images on local disk. Render ephemeral files can be lost on redeploy/restart; use persistent storage or object storage for durable alerts.
