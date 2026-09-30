import base64
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
)

from preprocess import prep
from postprocess import post


app = Flask(__name__)


model = (
    Path(__file__).parent
    / "face_detection_yunet_2023mar.onnx"
)

size = (
    640,
    640,
)

# Detection thresholds.
fullscore = 0.18
tilescore = 0.12
nms = 0.30
top = 5000

# Tile overlap.
overlap = 0.40

# Upscale factor for small-face recovery.
boost = 1.50

ort.preload_dlls(
    directory=""
)

session = ort.InferenceSession(
    str(model),
    providers=[
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ],
)

name = session.get_inputs()[0].name


def infer(
    frame,
    offx=0.0,
    offy=0.0,
    scale=1.0,
    score=0.12,
):
    h, w = frame.shape[:2]

    blob = prep(
        frame,
        size,
    )

    outs = session.run(
        None,
        {
            name: blob,
        },
    )

    faces = post(
        outs,
        (w, h),
        size=size,
        score=score,
        nms=nms,
        top=top,
    )

    if len(faces) == 0:
        return faces

    faces = faces.copy()

    # Map coordinates from the current
    # processed image back to the original.
    faces[:, 0] /= scale
    faces[:, 1] /= scale
    faces[:, 2] /= scale
    faces[:, 3] /= scale

    faces[:, 4::2] /= scale
    faces[:, 5::2] /= scale

    faces[:, 0] += offx
    faces[:, 1] += offy

    faces[:, 4::2] += offx
    faces[:, 5::2] += offy

    return faces


def spots(
    length,
    tile,
    value=0.40,
):
    if length <= tile:
        return [0]

    step = max(
        1,
        int(
            tile
            * (
                1.0 - value
            )
        ),
    )

    values = list(
        range(
            0,
            length - tile + 1,
            step,
        )
    )

    last = length - tile

    if not values:
        values = [0]

    if values[-1] != last:
        values.append(last)

    return values


def overlapbox(a, b):
    ax1 = a[0]
    ay1 = a[1]
    ax2 = a[0] + a[2]
    ay2 = a[1] + a[3]

    bx1 = b[0]
    by1 = b[1]
    bx2 = b[0] + b[2]
    by2 = b[1] + b[3]

    ix1 = max(
        ax1,
        bx1,
    )

    iy1 = max(
        ay1,
        by1,
    )

    ix2 = min(
        ax2,
        bx2,
    )

    iy2 = min(
        ay2,
        by2,
    )

    iw = max(
        0.0,
        ix2 - ix1,
    )

    ih = max(
        0.0,
        iy2 - iy1,
    )

    inter = iw * ih

    area_a = max(
        1.0,
        a[2],
    ) * max(
        1.0,
        a[3],
    )

    area_b = max(
        1.0,
        b[2],
    ) * max(
        1.0,
        b[3],
    )

    union = (
        area_a
        + area_b
        - inter
    )

    if union <= 0:
        return 0.0

    return inter / union


def contain(a, b):
    ax1 = a[0]
    ay1 = a[1]
    ax2 = a[0] + a[2]
    ay2 = a[1] + a[3]

    bx1 = b[0]
    by1 = b[1]
    bx2 = b[0] + b[2]
    by2 = b[1] + b[3]

    ix1 = max(
        ax1,
        bx1,
    )

    iy1 = max(
        ay1,
        by1,
    )

    ix2 = min(
        ax2,
        bx2,
    )

    iy2 = min(
        ay2,
        by2,
    )

    iw = max(
        0.0,
        ix2 - ix1,
    )

    ih = max(
        0.0,
        iy2 - iy1,
    )

    inter = iw * ih

    if inter <= 0:
        return 0.0

    area_a = max(
        1.0,
        a[2],
    ) * max(
        1.0,
        a[3],
    )

    area_b = max(
        1.0,
        b[2],
    ) * max(
        1.0,
        b[3],
    )

    return max(
        inter / area_a,
        inter / area_b,
    )


def center(a):
    return np.array(
        [
            a[0] + a[2] * 0.5,
            a[1] + a[3] * 0.5,
        ],
        dtype=np.float32,
    )


def inside(point, box):
    return (
        point[0] >= box[0]
        and point[0]
        <= box[0] + box[2]
        and point[1] >= box[1]
        and point[1]
        <= box[1] + box[3]
    )


def landmark(a):
    return a[
        4:14
    ].reshape(
        5,
        2,
    )


def duplicate(a, b):
    ca = center(a)
    cb = center(b)

    # ------------------------------------------------
    # 1. Same center / nested box.
    # ------------------------------------------------

    if inside(
        ca,
        b,
    ):
        dist = np.linalg.norm(
            ca - cb
        )

        scale = min(
            a[2],
            a[3],
            b[2],
            b[3],
        )

        if dist <= scale * 0.65:
            return True

    if inside(
        cb,
        a,
    ):
        dist = np.linalg.norm(
            ca - cb
        )

        scale = min(
            a[2],
            a[3],
            b[2],
            b[3],
        )

        if dist <= scale * 0.65:
            return True

    # ------------------------------------------------
    # 2. Strong containment.
    # ------------------------------------------------

    cover = contain(
        a,
        b,
    )

    if cover >= 0.55:
        return True

    # ------------------------------------------------
    # 3. Normal overlap.
    # ------------------------------------------------

    overlap = overlapbox(
        a,
        b,
    )

    if overlap >= 0.28:
        return True

    # ------------------------------------------------
    # 4. Same face center + landmarks.
    # ------------------------------------------------

    dist = float(
        np.linalg.norm(
            ca - cb
        )
    )

    scale = max(
        1.0,
        min(
            a[2],
            a[3],
            b[2],
            b[3],
        ),
    )

    if dist <= scale * 0.40:

        la = landmark(a)
        lb = landmark(b)

        ld = float(
            np.mean(
                np.linalg.norm(
                    la - lb,
                    axis=1,
                )
            )
        )

        if ld <= scale * 0.55:
            return True

    return False


def clean(faces):
    if len(faces) <= 1:
        return faces

    # Highest confidence first.
    order = np.argsort(
        -faces[:, 14]
    )

    faces = faces[
        order
    ]

    keep = []

    for face in faces:

        duplicate_face = False

        for old in keep:

            if duplicate(
                face,
                old,
            ):
                duplicate_face = True
                break

        if not duplicate_face:
            keep.append(
                face
            )

    if not keep:
        return np.empty(
            (0, 15),
            dtype=np.float32,
        )

    faces = np.asarray(
        keep,
        dtype=np.float32,
    )

    # Top-to-bottom, then left-to-right.
    order = np.lexsort(
        (
            faces[:, 0],
            faces[:, 1],
        )
    )

    return faces[
        order
    ]


def detect(frame):
    h, w = frame.shape[:2]

    found = []

    # =================================================
    # PASS 1
    # Normal full-image detection.
    # =================================================

    whole = infer(
        frame,
        0,
        0,
        1.0,
        fullscore,
    )

    if len(whole):
        found.append(
            whole
        )

    # =================================================
    # PASS 2
    # Normal-size overlapping tiles.
    # =================================================

    tile = 640

    xs = spots(
        w,
        tile,
        overlap,
    )

    ys = spots(
        h,
        tile,
        overlap,
    )

    if (
        w > tile
        or h > tile
    ):
        for y in ys:

            for x in xs:

                x2 = min(
                    x + tile,
                    w,
                )

                y2 = min(
                    y + tile,
                    h,
                )

                crop = frame[
                    y:y2,
                    x:x2,
                ]

                if crop.size == 0:
                    continue

                faces = infer(
                    crop,
                    x,
                    y,
                    1.0,
                    tilescore,
                )

                if len(faces):
                    found.append(
                        faces
                    )

    # =================================================
    # PASS 3
    # Upscaled image.
    #
    # This is the important small-face recovery pass.
    # =================================================

    big = cv2.resize(
        frame,
        (
            int(
                w * boost
            ),
            int(
                h * boost
            ),
        ),
        interpolation=cv2.INTER_CUBIC,
    )

    bh, bw = big.shape[:2]

    xs = spots(
        bw,
        tile,
        overlap,
    )

    ys = spots(
        bh,
        tile,
        overlap,
    )

    for y in ys:

        for x in xs:

            x2 = min(
                x + tile,
                bw,
            )

            y2 = min(
                y + tile,
                bh,
            )

            crop = big[
                y:y2,
                x:x2,
            ]

            if crop.size == 0:
                continue

            faces = infer(
                crop,
                x / boost,
                y / boost,
                boost,
                tilescore,
            )

            if len(faces):
                found.append(
                    faces
                )

    if not found:
        return np.empty(
            (0, 15),
            dtype=np.float32,
        )

    faces = np.concatenate(
        found,
        axis=0,
    )

    # =================================================
    # First global NMS.
    # =================================================

    boxes = faces[
        :,
        :4,
    ].tolist()

    scores = faces[
        :,
        14,
    ].tolist()

    ids = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        tilescore,
        nms,
        top_k=top,
    )

    if len(ids):

        ids = np.asarray(
            ids,
            dtype=np.int32,
        ).reshape(
            -1
        )

        faces = faces[
            ids
        ]

    # =================================================
    # Strong duplicate cleanup.
    # =================================================

    faces = clean(
        faces
    )

    return faces


@app.get("/")
def home():
    return render_template(
        "index.html"
    )


@app.post("/predict")
def run():

    try:

        item = request.files.get(
            "image"
        )

        if item is None:
            return jsonify(
                {
                    "error":
                        "No image uploaded."
                }
            ), 400

        data = item.read()

        if not data:
            return jsonify(
                {
                    "error":
                        "Uploaded image is empty."
                }
            ), 400

        array = np.frombuffer(
            data,
            dtype=np.uint8,
        )

        frame = cv2.imdecode(
            array,
            cv2.IMREAD_COLOR,
        )

        if frame is None:
            return jsonify(
                {
                    "error":
                        "Invalid image file."
                }
            ), 400

        h, w = frame.shape[:2]

        faces = detect(
            frame
        )

        # =================================================
        # Draw detections.
        # =================================================

        for idx, face in enumerate(
            faces,
            start=1,
        ):

            x, y, bw, bh = np.rint(
                face[:4]
            ).astype(
                int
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

            # Thin box.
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
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

            points = np.rint(
                face[4:14]
                .reshape(
                    5,
                    2,
                )
            ).astype(
                int
            )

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
                    (0, 0, 255),
                    -1,
                    cv2.LINE_AA,
                )

            # ID only.
            cv2.putText(
                frame,
                str(idx),
                (
                    x1,
                    max(
                        18,
                        y1 - 4,
                    ),
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        # =================================================
        # Encode.
        # =================================================

        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                94,
            ],
        )

        if not ok:
            return jsonify(
                {
                    "error":
                        "Could not encode output image."
                }
            ), 500

        image = base64.b64encode(
            encoded.tobytes()
        ).decode(
            "utf-8"
        )

        # =================================================
        # JSON.
        # =================================================

        return jsonify(
            {
                "count":
                    int(
                        len(faces)
                    ),

                "image":
                    (
                        "data:image/jpeg;base64,"
                        + image
                    ),

                "faces":
                    [
                        {
                            "id":
                                idx + 1,

                            "x":
                                float(
                                    face[0]
                                ),

                            "y":
                                float(
                                    face[1]
                                ),

                            "width":
                                float(
                                    face[2]
                                ),

                            "height":
                                float(
                                    face[3]
                                ),

                            "score":
                                float(
                                    face[14]
                                ),
                        }

                        for idx, face
                        in enumerate(
                            faces
                        )
                    ],
            }
        )

    except Exception as exc:

        print(
            "Prediction error:",
            repr(exc),
        )

        return jsonify(
            {
                "error":
                    str(exc)
            }
        ), 500


if __name__ == "__main__":

    print(
        "Model:",
        model,
    )

    print(
        "Providers:",
        session.get_providers(),
    )

    print(
        "Input:",
        session.get_inputs()[0].shape,
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )