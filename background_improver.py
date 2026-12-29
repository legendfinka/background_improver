import cv2
import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}



def read_image(path):
    data = np.fromfile()
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"couldn't encode {path}")
    data.tofile(str(path))


def flatten_light(gray):
    h, w = gray.shape
    small = cv2.resize(gray, (max(w // 4, 1), max(h // 4, 1)))
    paper = cv2.medianBlur(small, 51)
    paper = cv2.resize(paper, (w, h)).astype(np.float32)
    paper = cv2.GaussianBlur(paper, (0, 0), 15)
    return gray.astype(np.float32) / np.maximum(paper, 1)