import cv2
import numpy as np


def overlap(a, b):
    ax1 = a[0]
    ay1 = a[1]
    ax2 = a[0] + a[2]
    ay2 = a[1] + a[3]

    bx1 = b[0]
    by1 = b[1]
    bx2 = b[0] + b[2]
    by2 = b[1] + b[3]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(
        0.0,
        ix2 - ix1,
    )

    ih = max(
        0.0,
        iy2 - iy1,
    )

    inter = iw * ih

    aa = max(1.0, a[2]) * max(1.0, a[3])
    ab = max(1.0, b[2]) * max(1.0, b[3])

    union = aa + ab - inter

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

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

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

    aa = max(1.0, a[2]) * max(1.0, a[3])
    ab = max(1.0, b[2]) * max(1.0, b[3])

    return max(
        inter / aa,
        inter / ab,
    )


def center(a):
    return np.array(
        [
            a[0] + a[2] * 0.5,
            a[1] + a[3] * 0.5,
        ],
        dtype=np.float32,
    )


def dup(a, b):
    iou = overlap(a, b)
    cov = contain(a, b)

    ca = center(a)
    cb = center(b)

    dist = np.linalg.norm(
        ca - cb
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

    if iou >= 0.25:
        return True

    if cov >= 0.55:
        return True

    if (
        dist <= scale * 0.35
        and iou >= 0.05
    ):
        return True

    return False


def clean(faces):
    if len(faces) <= 1:
        return faces

    order = np.argsort(
        -faces[:, 14]
    )

    faces = faces[
        order
    ]

    keep = []

    for face in faces:
        same = False

        for old in keep:
            if dup(
                face,
                old,
            ):
                same = True
                break

        if not same:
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

    order = np.lexsort(
        (
            faces[:, 0],
            faces[:, 1],
        )
    )

    return faces[
        order
    ]


def post(
    outs,
    padded,
    original,
    score=0.60,
    nms=0.30,
    top=500,
):
    pw, ph = padded
    ow, oh = original

    strides = (
        8,
        16,
        32,
    )

    allfaces = []

    for i, stride in enumerate(
        strides
    ):
        cols = pw // stride
        rows = ph // stride

        cls = outs[i].reshape(
            -1
        )

        obj = outs[
            i + 3
        ].reshape(
            -1
        )

        bbox = outs[
            i + 6
        ].reshape(
            -1,
            4,
        )

        kps = outs[
            i + 9
        ].reshape(
            -1,
            10,
        )

        if len(cls) != rows * cols:
            raise RuntimeError(
                f"Stride {stride} output "
                f"mismatch: expected "
                f"{rows * cols}, got "
                f"{len(cls)}"
            )

        gy, gx = np.mgrid[
            0:rows,
            0:cols,
        ]

        grid = np.stack(
            (
                gx.reshape(-1),
                gy.reshape(-1),
            ),
            axis=1,
        ).astype(
            np.float32
        )

        cls = np.clip(
            cls,
            0.0,
            1.0,
        )

        obj = np.clip(
            obj,
            0.0,
            1.0,
        )

        scorev = np.sqrt(
            cls * obj
        )

        mask = (
            scorev >= score
        )

        if not np.any(mask):
            continue

        grid = grid[
            mask
        ]

        bbox = bbox[
            mask
        ]

        kps = kps[
            mask
        ]

        scorev = scorev[
            mask
        ]

        center_xy = (
            grid
            + bbox[:, :2]
        ) * stride

        wh = (
            np.exp(
                bbox[:, 2:4]
            )
            * stride
        )

        box = np.empty(
            (
                len(bbox),
                4,
            ),
            dtype=np.float32,
        )

        box[:, 0:2] = (
            center_xy
            - wh * 0.5
        )

        box[:, 2:4] = wh

        points = (
            kps.reshape(
                -1,
                5,
                2,
            )
            + grid[:, None, :]
        ) * stride

        points = points.reshape(
            -1,
            10,
        )

        data = np.concatenate(
            (
                box,
                points,
                scorev[:, None],
            ),
            axis=1,
        )

        allfaces.append(
            data
        )

    if not allfaces:
        return np.empty(
            (0, 15),
            dtype=np.float32,
        )

    faces = np.concatenate(
        allfaces,
        axis=0,
    )

    ids = cv2.dnn.NMSBoxes(
        faces[:, :4].tolist(),
        faces[:, 14].tolist(),
        score,
        nms,
        top_k=top,
    )

    if len(ids) == 0:
        return np.empty(
            (0, 15),
            dtype=np.float32,
        )

    ids = np.asarray(
        ids,
        dtype=np.int32,
    ).reshape(-1)

    faces = faces[
        ids
    ]

    faces = clean(
        faces
    )

    if len(faces) == 0:
        return np.empty(
            (0, 15),
            dtype=np.float32,
        )

    # Padded-image coordinates → original image.
    faces[:, 0] = (
        faces[:, 0]
        * ow
        / pw
    )

    faces[:, 1] = (
        faces[:, 1]
        * oh
        / ph
    )

    faces[:, 2] = (
        faces[:, 2]
        * ow
        / pw
    )

    faces[:, 3] = (
        faces[:, 3]
        * oh
        / ph
    )

    faces[:, 4::2] = (
        faces[:, 4::2]
        * ow
        / pw
    )

    faces[:, 5::2] = (
        faces[:, 5::2]
        * oh
        / ph
    )

    faces[:, 0] = np.clip(
        faces[:, 0],
        0,
        ow - 1,
    )

    faces[:, 1] = np.clip(
        faces[:, 1],
        0,
        oh - 1,
    )

    faces[:, 2] = np.clip(
        faces[:, 2],
        1,
        ow - faces[:, 0],
    )

    faces[:, 3] = np.clip(
        faces[:, 3],
        1,
        oh - faces[:, 1],
    )

    return faces