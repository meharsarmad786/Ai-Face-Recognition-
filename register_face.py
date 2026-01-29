"""
Register a new person for face recognition.
Usage:
  python register_face.py "Full Name" path/to/photo.jpg
  python register_face.py "Full Name"   # capture from camera
"""
import json
import os
import sys

import cv2
import face_recognition

from config import KNOWN_FACES_IMAGES_DIR, PEOPLE_JSON_PATH
from face_registry import invalidate_cache, load_people_info, save_people_info


def register_from_image(name: str, image_path: str) -> bool:
    """Register a person from an image file."""
    if not os.path.exists(image_path):
        print(f"Error: File not found: {image_path}")
        return False
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if not encodings:
        print("Error: No face detected in image.")
        return False
    safe_name = name.strip().replace(" ", "_")
    out_path = os.path.join(KNOWN_FACES_IMAGES_DIR, f"{safe_name}.jpg")
    os.makedirs(KNOWN_FACES_IMAGES_DIR, exist_ok=True)
    from PIL import Image
    img = Image.open(image_path)
    img = img.convert("RGB")
    img.save(out_path)
    people = load_people_info()
    if name not in people:
        people[name] = {"role": "", "department": "", "email": "", "notes": ""}
    save_people_info(people)
    invalidate_cache()
    print(f"Registered: {name} from {image_path}")
    return True


def register_from_camera(name: str) -> bool:
    """Capture a photo from camera and register the person."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return False
    print("Look at the camera. Press SPACE to capture, 'q' to cancel.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cv2.putText(frame, "SPACE = capture, Q = quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Register Face", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            face_locations = face_recognition.face_locations(rgb)
            if not face_locations:
                print("No face detected. Try again.")
                continue
            top, right, bottom, left = face_locations[0]
            encoding = face_recognition.face_encodings(rgb, face_locations)[0]
            safe_name = name.strip().replace(" ", "_")
            out_path = os.path.join(KNOWN_FACES_IMAGES_DIR, f"{safe_name}.jpg")
            os.makedirs(KNOWN_FACES_IMAGES_DIR, exist_ok=True)
            cv2.imwrite(out_path, frame)
            people = load_people_info()
            if name not in people:
                people[name] = {"role": "", "department": "", "email": "", "notes": ""}
            save_people_info(people)
            invalidate_cache()
            cap.release()
            cv2.destroyAllWindows()
            print(f"Registered: {name} from camera.")
            return True
        if key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    return False


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    name = sys.argv[1]
    if len(sys.argv) >= 3:
        ok = register_from_image(name, sys.argv[2])
    else:
        ok = register_from_camera(name)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
