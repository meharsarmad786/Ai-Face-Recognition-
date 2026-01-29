"""Configuration for face recognition camera app."""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
KNOWN_FACES_IMAGES_DIR = os.path.join(KNOWN_FACES_DIR, "images")
PEOPLE_JSON_PATH = os.path.join(KNOWN_FACES_DIR, "people.json")
ENCODINGS_CACHE_PATH = os.path.join(KNOWN_FACES_DIR, "encodings_cache.pkl")

# Camera
CAMERA_INDEX = 0  # 0 = default webcam
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Recognition
TOLERANCE = 0.55  # Lower = stricter; 0.55 allows slight lighting/angle variation
MODEL = "hog"   # "hog" (faster) or "cnn" (more accurate, needs GPU)

# UI
INFO_PANEL_WIDTH = 320
WINDOW_NAME = "Face Recognition - Camera"
FONT_SCALE = 0.6
FONT_THICKNESS = 2
