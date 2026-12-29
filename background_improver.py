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


def remove_specks(img, min_area):
    dark = (img < 0.6).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    mask = keep[labels].astype(np.uint8)
    mask =cv2.dilate(mask, np.ones((5, 5), np.uint8))
    return np.where(mask > 0, img, 1.0)


def crop_to_ratio(img, width, height, position):
    h, w = img.shape
    if w / h < width / height:
        new_h = round(w * height / width)
        top = round((h - new_h) * position / 100)
        img = img[top:top + new_h]
    else:
        new_w = round(h * width / height)
        left = (w - new_w) // 2
        img = img[:, left:left + new_w]
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def clean(photo, args):
    h, w = photo.shape[:2]
    dy, dx = int(h * args.trim / 100), int(w * args.trim / 100)
    photo = photo[dy:h - dy, dx:w - dx]

    channel = 0 if args.ink == "black" else 2
    img = flatten_light(photo[:, :, channel])

    img = np.clip((img - args.black) / (args.white - args.black), 0, 1)
    img = remove_specks(img, args.specks)
    img = (img * 255).astype(np.uint8)

    if args.size:
        img = crop_to_ratio(img, *args.size, args.crop)
    return img

