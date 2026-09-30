import threading
import time

import cv2
import numpy as np
import onnxruntime as ort
from flask import Response
from flask import Flask
from flask import render_template_string

from preprocess import prep
from postprocess import post


# =========================================================
# CONFIG
# =========================================================

MODEL = (
    "face_detection_yunet_2026may.onnx"
)

RTSP = (
    "rtsp://admin:admin@192.168.1.240:554/ch24/0"
)

PORT = 5000

# YuNet score threshold.
#
# 0.60 is deliberately used here instead of the
# previous 0.15 / 0.30 values.
#
# The official OpenCV YuNet demo uses 0.9 by default.
# Start at 0.60 for CCTV and tune from real footage.
SCORE = 0.60

NMS = 0.30
TOP = 5000

# JPEG quality for browser stream.
JPEG = 82

# Do not allow an old frame queue to build up.
BUF = 1


# =========================================================
# APP
# =========================================================

app = Flask(
    __name__
)


# =========================================================
# SHARED STATE
# =========================================================

class State:

    def __init__(self):
        self.frame = None
        self.image = None

        self.seq = 0

        self.lock = threading.Lock()

        self.running = True

        self.faces = 0

        self.detfps = 0.0
        self.sourcefps = 0.0
        self.latency = 0.0

        self.width = 0
        self.height = 0


state = State()


# =========================================================
# ONNX RUNTIME
# =========================================================

print(
    "Loading ONNX Runtime..."
)

ort.preload_dlls(
    directory=""
)

providers = (
    ort.get_available_providers()
)

print(
    "Available providers:",
    providers,
)

if (
    "CUDAExecutionProvider"
    not in providers
):
    raise RuntimeError(
        "CUDAExecutionProvider is not available."
    )


options = (
    ort.SessionOptions()
)

options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)

options.intra_op_num_threads = 1
options.inter_op_num_threads = 1


session = ort.InferenceSession(
    MODEL,
    sess_options=options,
    providers=[
        (
            "CUDAExecutionProvider",
            {
                "cudnn_conv_algo_search":
                    "HEURISTIC",

                "do_copy_in_default_stream":
                    True,
            },
        ),

        "CPUExecutionProvider",
    ],
)


session_providers = (
    session.get_providers()
)

print(
    "Session providers:",
    session_providers,
)

if (
    not session_providers
    or session_providers[0]
    != "CUDAExecutionProvider"
):
    raise RuntimeError(
        "YuNet is not running on CUDA."
    )


input_info = (
    session
    .get_inputs()[0]
)

input_name = (
    input_info.name
)

print(
    "Input:",
    input_info.shape
)

for item in session.get_outputs():

    print(
        "Output:",
        item.name,
        item.shape
    )


# =========================================================
# RTSP READER
# =========================================================

class Reader:

    def __init__(
        self,
        url,
    ):
        self.url = url

        self.cap = None

        self.running = True

        self.thread = threading.Thread(
            target=self.run,
            daemon=True,
        )

    def start(self):

        self.thread.start()

    def open(self):

        if self.cap is not None:

            self.cap.release()

        print(
            "Opening RTSP..."
        )

        self.cap = cv2.VideoCapture(
            self.url,
            cv2.CAP_FFMPEG,
        )

        # We do not want a large stale-frame queue.
        self.cap.set(
            cv2.CAP_PROP_BUFFERSIZE,
            BUF,
        )

        if not self.cap.isOpened():

            print(
                "RTSP connection failed."
            )

            self.cap.release()

            self.cap = None

            return False

        print(
            "RTSP connected."
        )

        return True

    def run(self):

        count = 0

        start = (
            time.perf_counter()
        )

        while self.running:

            if (
                self.cap is None
                or not self.cap.isOpened()
            ):

                if not self.open():

                    time.sleep(
                        0.5
                    )

                    continue

            ok, frame = (
                self.cap.read()
            )

            if not ok:

                print(
                    "RTSP frame read failed. "
                    "Reconnecting..."
                )

                self.cap.release()

                self.cap = None

                time.sleep(
                    0.2
                )

                continue

            count += 1

            now = (
                time.perf_counter()
            )

            elapsed = (
                now - start
            )

            if elapsed >= 1.0:

                fps = (
                    count / elapsed
                )

                with state.lock:

                    state.sourcefps = fps

                count = 0

                start = now

            # Replace the old frame.
            #
            # This is deliberate. We don't want
            # old frames accumulating.
            with state.lock:

                state.frame = frame

                state.seq += 1

    def stop(self):

        self.running = False

        if self.cap is not None:

            self.cap.release()

        self.thread.join(
            timeout=2.0
        )


# =========================================================
# DETECTOR
# =========================================================

def detect():

    last_seq = -1

    while state.running:

        # -----------------------------------------------
        # Get newest frame
        # -----------------------------------------------

        with state.lock:

            if state.frame is None:

                frame = None

                seq = -1

            else:

                frame = (
                    state.frame.copy()
                )

                seq = state.seq

        if frame is None:

            time.sleep(
                0.001
            )

            continue

        # Do not process same frame twice.
        if seq == last_seq:

            time.sleep(
                0.001
            )

            continue

        last_seq = seq

        start = (
            time.perf_counter()
        )

        h, w = (
            frame.shape[:2]
        )

        # -----------------------------------------------
        # PREPROCESS
        #
        # Dynamic YuNet:
        #
        # frame
        #   ↓
        # aspect ratio preserved
        #   ↓
        # pad to multiple of 32
        #   ↓
        # NCHW float32
        # -----------------------------------------------

        blob, original, padded = (
            prep(frame)
        )

        # -----------------------------------------------
        # CUDA INFERENCE
        # -----------------------------------------------

        outputs = session.run(
            None,
            {
                input_name: blob,
            },
        )

        # -----------------------------------------------
        # POSTPROCESS
        # -----------------------------------------------

        faces = post(
            outputs,
            padded,
            original,
            score=SCORE,
            nms=NMS,
            top=TOP,
        )

        end = (
            time.perf_counter()
        )

        latency = (
            end - start
        )

        if latency > 0:

            detfps = (
                1.0 / latency
            )

        else:

            detfps = 0.0

        # -----------------------------------------------
        # DRAW DETECTIONS
        # -----------------------------------------------

        for idx, face in enumerate(
            faces,
            start=1,
        ):

            x, y, bw, bh = (
                np.rint(
                    face[:4]
                ).astype(int)
            )

            x1 = max(
                0,
                min(
                    x,
                    w - 1,
                ),
            )

            y1 = max(
                0,
                min(
                    y,
                    h - 1,
                ),
            )

            x2 = max(
                x1 + 1,
                min(
                    x + bw,
                    w - 1,
                ),
            )

            y2 = max(
                y1 + 1,
                min(
                    y + bh,
                    h - 1,
                ),
            )

            # -------------------------------------------
            # Thin bounding box
            # -------------------------------------------

            cv2.rectangle(
                frame,
                (
                    x1,
                    y1,
                ),
                (
                    x2,
                    y2,
                ),
                (
                    0,
                    255,
                    0,
                ),
                1,
                cv2.LINE_AA,
            )

            # -------------------------------------------
            # FIVE LANDMARKS
            # -------------------------------------------

            points = np.rint(
                face[
                    4:14
                ]
                .reshape(
                    5,
                    2,
                )
            ).astype(int)

            for px, py in points:

                px = max(
                    0,
                    min(
                        px,
                        w - 1,
                    ),
                )

                py = max(
                    0,
                    min(
                        py,
                        h - 1,
                    ),
                )

                cv2.circle(
                    frame,
                    (
                        px,
                        py,
                    ),
                    2,
                    (
                        0,
                        0,
                        255,
                    ),
                    -1,
                    cv2.LINE_AA,
                )

            # -------------------------------------------
            # ID + CONFIDENCE
            # -------------------------------------------

            label = (
                f"{idx} | "
                f"{face[14]:.2f}"
            )

            font = cv2.FONT_HERSHEY_SIMPLEX

            font_scale = 0.75
            thickness = 2

            (tw, th), base = cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness,
            )

            lx1 = x1

            ly2 = max(
                th + 10,
                y1,
            )

            ly1 = ly2 - th - 10

            lx2 = x1 + tw + 10

            cv2.rectangle(
                frame,
                (lx1, ly1),
                (lx2, ly2),
                (0, 0, 0),
                -1,
            )

            cv2.putText(
                frame,
                label,
                (
                    lx1 + 5,
                    ly2 - 6,
                ),
                font,
                font_scale,
                (0, 255, 0),
                thickness,
                cv2.LINE_AA,
            )

        # -----------------------------------------------
        # TOP-LEFT STATUS
        # -----------------------------------------------

        status = [
            f"Faces: {len(faces)}",
            f"Det FPS: {detfps:.1f}",
            f"Latency: {latency * 1000:.1f} ms",
        ]

        yy = 25

        for text in status:

            cv2.putText(
                frame,
                text,
                (
                    10,
                    yy,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (
                    0,
                    255,
                    0,
                ),
                2,
                cv2.LINE_AA,
            )

            yy += 25

        # -----------------------------------------------
        # JPEG
        # -----------------------------------------------

        ok, encoded = (
            cv2.imencode(
                ".jpg",
                frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    JPEG,
                ],
            )
        )

        if not ok:

            continue

        jpeg = (
            encoded.tobytes()
        )

        # -----------------------------------------------
        # Publish latest result
        # -----------------------------------------------

        with state.lock:

            state.image = jpeg

            state.faces = (
                len(faces)
            )

            state.detfps = detfps

            state.latency = (
                latency * 1000.0
            )

            state.width = w
            state.height = h


# =========================================================
# HTML
# =========================================================

HTML = """
<!doctype html>

<html>

<head>

<meta charset="utf-8">

<meta
    name="viewport"
    content="width=device-width, initial-scale=1"
>

<title>
YuNet RTSP
</title>

<style>

html,
body {

    margin: 0;

    padding: 0;

    width: 100%;

    height: 100%;

    background: #111;

    color: #fff;

    font-family: Arial, sans-serif;

}

.header {

    background: #181818;

    padding: 13px 18px;

}

.title {

    font-size: 22px;

    font-weight: 700;

    margin-bottom: 4px;

}

.subtitle {

    color: #aaa;

    font-size: 13px;

}

.video {

    width: 100%;

    height: calc(
        100vh - 72px
    );

    object-fit: contain;

    background: #000;

    display: block;

}

</style>

</head>

<body>

<div class="header">

<div class="title">
YuNet RTSP Detection
</div>

<div class="subtitle">
CUDA GPU • ID | Confidence • Dynamic-resolution YuNet
</div>

</div>

<img
    class="video"
    src="/video"
    alt="RTSP stream"
>

</body>

</html>
"""


# =========================================================
# WEB
# =========================================================

@app.get("/")
def home():

    return render_template_string(
        HTML
    )


def stream():

    last = None

    while state.running:

        with state.lock:

            image = state.image

        if image is None:

            time.sleep(
                0.002
            )

            continue

        if image is last:

            time.sleep(
                0.001
            )

            continue

        last = image

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: "
            + str(
                len(image)
            ).encode()
            + b"\r\n"
            b"\r\n"
            + image
            + b"\r\n"
        )


@app.get("/video")
def video():

    return Response(
        stream(),
        mimetype=(
            "multipart/x-mixed-replace;"
            " boundary=frame"
        ),
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print()
    print(
        "Model:",
        MODEL,
    )

    print(
        "Input:",
        input_info.shape,
    )

    print(
        "Providers:",
        session_providers,
    )

    print()
    print(
        "RTSP:",
        RTSP,
    )

    print(
        "Score:",
        SCORE,
    )

    print(
        "NMS:",
        NMS,
    )

    print()
    print(
        "Starting RTSP reader..."
    )

    reader = Reader(
        RTSP
    )

    reader.start()

    print(
        "Starting detector..."
    )

    detector = threading.Thread(
        target=detect,
        daemon=True,
    )

    detector.start()

    print()
    print(
        "Open in browser:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print()

    try:

        app.run(
            host="127.0.0.1",
            port=PORT,
            threaded=True,
            debug=False,
        )

    finally:

        state.running = False

        reader.stop()