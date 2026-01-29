"""Load and manage known faces and their encodings."""
import json
import os
import pickle

import face_recognition
import numpy as np
from PIL import Image

from config import (
    ENCODINGS_CACHE_PATH,
    KNOWN_FACES_IMAGES_DIR,
    PEOPLE_JSON_PATH,
)

# Max dimension for face images; larger images are resized for better detection
MAX_IMAGE_DIMENSION = 800


def _name_from_filename(filename: str) -> str:
    """Get person name from image filename (e.g. 'John Doe.jpg' -> 'John Doe')."""
    base = os.path.splitext(os.path.basename(filename))[0]
    return base.replace("_", " ").strip()


def _resize_if_needed(image: np.ndarray) -> np.ndarray:
    """Resize image if too large; helps face detection on big images."""
    h, w = image.shape[:2]
    if max(h, w) <= MAX_IMAGE_DIMENSION:
        return image
    scale = MAX_IMAGE_DIMENSION / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    pil = Image.fromarray(image)
    pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return np.array(pil)


def _cache_is_stale() -> bool:
    """True if cache should be ignored (new/more images, or cache missing)."""
    if not os.path.exists(ENCODINGS_CACHE_PATH):
        return True
    cache_mtime = os.path.getmtime(ENCODINGS_CACHE_PATH)
    image_exts = (".jpg", ".jpeg", ".png", ".bmp")
    count = 0
    for filename in os.listdir(KNOWN_FACES_IMAGES_DIR):
        if filename.startswith("."):
            continue
        if os.path.splitext(filename)[1].lower() in image_exts:
            count += 1
            path = os.path.join(KNOWN_FACES_IMAGES_DIR, filename)
            if os.path.getmtime(path) > cache_mtime:
                return True  # An image is newer than cache
    try:
        with open(ENCODINGS_CACHE_PATH, "rb") as f:
            data = pickle.load(f)
        if len(data.get("names", [])) != count:
            return True  # Different number of faces in cache
    except Exception:
        return True
    return False


def load_people_info() -> dict:
    """Load people.json: name -> { role, department, email, etc. }."""
    if not os.path.exists(PEOPLE_JSON_PATH):
        return {}
    with open(PEOPLE_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_people_info(info: dict) -> None:
    """Save people.json."""
    os.makedirs(os.path.dirname(PEOPLE_JSON_PATH), exist_ok=True)
    with open(PEOPLE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def load_known_faces(use_cache: bool = True):
    """
    Load known face encodings and names.
    Returns (list of encodings, list of names).
    Uses cache if available and use_cache=True; auto-invalidates when images change.
    """
    if use_cache and not _cache_is_stale() and os.path.exists(ENCODINGS_CACHE_PATH):
        try:
            with open(ENCODINGS_CACHE_PATH, "rb") as f:
                data = pickle.load(f)
            return data["encodings"], data["names"]
        except Exception:
            pass

    encodings = []
    names = []

    if not os.path.isdir(KNOWN_FACES_IMAGES_DIR):
        return encodings, names

    for filename in sorted(os.listdir(KNOWN_FACES_IMAGES_DIR)):
        if filename.startswith("."):
            continue
        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        path = os.path.join(KNOWN_FACES_IMAGES_DIR, filename)
        try:
            image = face_recognition.load_image_file(path)
            image = _resize_if_needed(image)
            face_encodings = face_recognition.face_encodings(image)
            if not face_encodings:
                continue
            encodings.append(face_encodings[0])
            names.append(_name_from_filename(filename))
        except Exception:
            continue

    if use_cache and encodings:
        os.makedirs(os.path.dirname(ENCODINGS_CACHE_PATH), exist_ok=True)
        with open(ENCODINGS_CACHE_PATH, "wb") as f:
            pickle.dump({"encodings": encodings, "names": names}, f)

    return encodings, names


def invalidate_cache() -> None:
    """Remove encodings cache so it will be rebuilt on next load."""
    if os.path.exists(ENCODINGS_CACHE_PATH):
        os.remove(ENCODINGS_CACHE_PATH)
