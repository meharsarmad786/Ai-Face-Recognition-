# Face Recognition Camera

Detect people on camera and show their info on a side panel using face recognition.

## Features

- **Live camera feed** with face detection
- **Face recognition** against a known database
- **Side info panel** showing the recognized person's name, role, department, email, etc.
- **Register new faces** from a photo file or by capturing from the camera

## Setup

1. **Create a virtual environment (recommended):**

   ```bash
   cd face_recognition_camera
   python3 -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   Note: `face_recognition` uses `dlib`, which may need CMake and a C++ compiler. On macOS you can use: `brew install cmake` if needed.

3. **Add known faces:**

   - Place one photo per person in `known_faces/images/`, named after the person (e.g. `John_Doe.jpg`).
   - Edit `known_faces/people.json` to add extra info (role, department, email) for each person.

   Or use the register script:

   ```bash
   # From an image file
   python register_face.py "John Doe" /path/to/photo.jpg

   # From camera (press SPACE to capture)
   python register_face.py "John Doe"
   ```

## Run

```bash
python app.py
```

- Camera feed appears on the left; when a face is recognized, that person’s info appears on the right panel.
- Press **q** to quit.

## Project structure

```
face_recognition_camera/
├── app.py              # Main app: camera + recognition + side panel
├── config.py           # Settings (camera index, paths, tolerance)
├── face_registry.py    # Load/save known faces and encodings
├── register_face.py    # Script to add new people
├── requirements.txt
├── README.md
└── known_faces/
    ├── images/         # One image per person (filename = name)
    ├── people.json     # name -> { role, department, email, notes }
    └── encodings_cache.pkl   # Cached encodings (auto-generated)
```

## Configuration

Edit `config.py` to change:

- `CAMERA_INDEX` – webcam index (0 = default)
- `TOLERANCE` – recognition strictness (lower = stricter)
- `MODEL` – `"hog"` (faster) or `"cnn"` (more accurate, needs GPU)
