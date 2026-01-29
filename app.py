"""
Face Recognition Camera App.
Shows live camera feed; when a person is detected, their info appears on the side panel.
"""
import cv2
import face_recognition
import numpy as np

from config import (
    CAMERA_INDEX,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    INFO_PANEL_WIDTH,
    TOLERANCE,
    MODEL,
    FONT_SCALE,
    FONT_THICKNESS,
    WINDOW_NAME,
)
from face_registry import load_known_faces, load_people_info


def build_info_panel_image(current_name: str | None, people_info: dict, height: int) -> np.ndarray:
    """Create the right-side info panel as an image."""
    panel = np.ones((height, INFO_PANEL_WIDTH, 3), dtype=np.uint8)
    panel[:] = (40, 40, 40)  # Dark gray

    y = 30
    line_height = 28

    def put_text(img, text, y_pos, color=(255, 255, 255), scale=0.6):
        cv2.putText(
            img, text, (15, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA
        )

    put_text(panel, "Recognized Person", y, (200, 220, 255))
    y += line_height + 10

    if current_name:
        info = people_info.get(current_name, {})
        put_text(panel, f"Name: {current_name}", y, (100, 255, 100))
        y += line_height
        for key, value in info.items():
            if value:
                put_text(panel, f"{key}: {value}", y, (200, 200, 200), scale=0.5)
                y += line_height
    else:
        put_text(panel, "No one detected", y, (150, 150, 150))
        y += line_height
        put_text(panel, "or unknown face", y, (150, 150, 150), scale=0.5)

    y += 30
    put_text(panel, "---", y, (80, 80, 80), scale=0.4)
    y += 25
    put_text(panel, "Press 'q' to quit", y, (180, 180, 180), scale=0.45)

    return panel


def main():
    print("Loading known faces...")
    known_encodings, known_names = load_known_faces()
    people_info = load_people_info()
    print(f"Loaded {len(known_names)} known face(s): {known_names}")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    current_name = None
    last_recognized_name = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # Mirror for natural view
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb, model=MODEL)
        face_encodings = face_recognition.face_encodings(rgb, face_locations)

        current_name = None
        for (top, right, bottom, left), encoding in zip(face_locations, face_encodings):
            if known_encodings:
                matches = face_recognition.compare_faces(known_encodings, encoding, tolerance=TOLERANCE)
                distances = face_recognition.face_distance(known_encodings, encoding)
                if True in matches:
                    best = np.argmin(distances)
                    if matches[best]:
                        name = known_names[best]
                        current_name = name
                        last_recognized_name = name
                else:
                    name = "Unknown"
            else:
                name = "No DB"

            color = (0, 255, 0) if (current_name or name == "No DB") else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 22), (right, bottom), color, -1)
            cv2.putText(
                frame, name, (left + 4, bottom - 6),
                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 255), FONT_THICKNESS
            )

        if current_name is None and last_recognized_name is not None:
            current_name = last_recognized_name
        elif current_name is None:
            current_name = last_recognized_name

        panel = build_info_panel_image(current_name, people_info, frame.shape[0])
        combined = np.hstack((frame, panel))
        cv2.imshow(WINDOW_NAME, combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
