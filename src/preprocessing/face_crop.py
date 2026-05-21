from pathlib import Path

import cv2


def crop_face_from_image(
    image_path: str | Path,
    output_path: str | Path,
    image_size: int = 224,
) -> Path:
    """Crop the largest detected face; if no face is detected, center-crop the image."""
    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(str(cascade_path))
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    h, w = image.shape[:2]
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda rect: rect[2] * rect[3])
        pad = int(0.25 * max(fw, fh))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + fw + pad)
        y2 = min(h, y + fh + pad)
        crop = image[y1:y2, x1:x2]
    else:
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        crop = image[y1 : y1 + side, x1 : x1 + side]

    crop = cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(output_path), crop)
    return output_path
