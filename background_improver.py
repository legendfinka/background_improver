import argparse
from pathlib import Path
import cv2
import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}



def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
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


def parse_size(text):
    try:
        width, height = (int(n) for n in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("use a size like 1920x1080")
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("use a size like 1920x1080")
    return width, height


def main():
    p = argparse.ArgumentParser(description="Clean up photos of pen drawings")
   
    p.add_argument("input", type=Path, help="a photo or a folder of photos")
    p.add_argument("--out", type=Path, default=Path("outputs"), help="output folder")
    p.add_argument("--ink", choices=["blue", "black"], default="blue", help="pen color")
    p.add_argument("--black", type=float, default=0.45, help="darker than this = ink")
    p.add_argument("--white", type=float, default=0.72, help="lighten than this = paper")
    p.add_argument("--specks", type=int, default=60, help="remove spots smaller than this")
    p.add_argument("--trim", type=float, default=4, help="percent to cut off each edge")
    p.add_argument("--size", type=parse_size, help="final size, for example 1920x1080")
    p.add_argument("--crop", type=float, default=50, help="for tall drawings: 0 keeps the top, 100 keeps the bottom")
    
    args = p.parse_args()

    if not args.black < args.white:
        p.error("--black must be smaller than --white")
    if not 0 <= args.trim < 50:
        p.error("--trim must be between 0 and 50")
    if not 0 <= args.crop <= 100:
        p.error("--trim must be between 0 and 100")
    if not args.input.exists():
        p.error(f"not found: {args.input}")

    
    if args.input.is_dir():
        files = sorted(f for f in args.input.iterdir() if f.suffix.lower() in EXTENSIONS)
    else:
        files = [args.input]
    if not files:
        p.error(f"no jpg, png or webp photos in {args.input}")


    args.out.mkdir(parents=True, exist_ok=True)
    for file in files:
        photo = read_image(file)
        if photo is None:
            print(f"skipped {file.name}: can't read it")
            continue
        target = args.out / f"bg {file.stem}.webp"
        write_image(target, clean(photo, args))
        print(f"{file.name} -> {target}")



if __name__ == "__main__":
    main()
