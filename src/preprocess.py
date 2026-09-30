import cv2
import numpy as np


def prep(frame):
    h, w = frame.shape[:2]

    ph = ((h + 31) // 32) * 32
    pw = ((w + 31) // 32) * 32

    if ph != h or pw != w:
        image = cv2.copyMakeBorder(
            frame,
            0,
            ph - h,
            0,
            pw - w,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
    else:
        image = frame

    blob = image.astype(
        np.float32,
        copy=False,
    )

    blob = blob.transpose(
        2,
        0,
        1,
    )

    blob = blob[None, ...]

    return (
        np.ascontiguousarray(blob),
        (w, h),
        (pw, ph),
    )