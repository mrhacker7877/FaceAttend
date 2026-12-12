import os
import csv
import base64
from datetime import datetime
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
STUDENTS_CSV = os.path.join(DATA_DIR, "students.csv")
ATTENDANCE_CSV = os.path.join(DATA_DIR, "attendance.csv")
TRAINER_PATH = os.path.join(DATA_DIR, "trainer.yml")

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


def ensure_directories_and_files():
    """Create data/, known_faces/, students.csv, and attendance.csv if missing."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

    if not os.path.exists(STUDENTS_CSV):
        with open(STUDENTS_CSV, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "name", "usn", "photo"])

    if not os.path.exists(ATTENDANCE_CSV):
        with open(ATTENDANCE_CSV, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "usn", "date", "time", "status"])


def load_students():
    """Load registered students from data/students.csv."""
    ensure_directories_and_files()
    students = []
    with open(STUDENTS_CSV, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                student_id = int(row["id"])
            except (KeyError, ValueError, TypeError):
                continue
            name = (row.get("name") or "").strip()
            usn = (row.get("usn") or "").strip()
            photo = (row.get("photo") or "").strip()
            if name and usn and photo:
                students.append({
                    "id": student_id,
                    "name": name,
                    "usn": usn,
                    "photo": photo
                })
    return students


def detect_and_crop_face(image_bgr):
    """Detect the largest face in a BGR image, equalize grayscale, and resize to 200x200."""
    if image_bgr is None or image_bgr.size == 0:
        return None

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(
        gray_eq,
        scaleFactor=1.15,
        minNeighbors=5,
        minSize=(60, 60)
    )
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    face_roi = gray_eq[y:y + h, x:x + w]
    return cv2.resize(face_roi, (200, 200))


def decode_base64_image(data_url):
    """Decode a base64 data URL (from webcam capture) into an OpenCV BGR image."""
    if not data_url:
        return None
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def train_model():
    """Train or update the OpenCV LBPH face recognition model from known_faces/."""
    ensure_directories_and_files()
    students = load_students()

    faces = []
    labels = []

    for student in students:
        photo_path = os.path.join(KNOWN_FACES_DIR, student["photo"])
        if not os.path.exists(photo_path):
            continue

        img = cv2.imread(photo_path)
        if img is None:
            continue

        face_crop = detect_and_crop_face(img)
        if face_crop is None:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            face_crop = cv2.resize(cv2.equalizeHist(gray), (200, 200))

        faces.append(face_crop)
        labels.append(student["id"])

        faces.append(cv2.flip(face_crop, 1))
        labels.append(student["id"])

    if len(faces) > 0:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(faces, np.array(labels))
        recognizer.write(TRAINER_PATH)
    elif os.path.exists(TRAINER_PATH):
        os.remove(TRAINER_PATH)


def mark_attendance_in_csv(name, usn):
    """Append today's attendance once per USN; return True if newly marked."""
    ensure_directories_and_files()
    now = datetime.now()
    today_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    clean_usn = usn.strip().upper()

    with open(ATTENDANCE_CSV, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (row.get("usn") or "").strip().upper() == clean_usn and (row.get("date") or "").strip() == today_str:
                return False

    with open(ATTENDANCE_CSV, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([name.strip(), clean_usn, today_str, time_str, "Present"])
    return True


class VideoCamera:
    """Manages webcam capture, real-time multi-face recognition, and MJPEG frame generation."""

    def __init__(self):
        self.cap = None
        self.is_running = False
        self.recognizer = None
        self.student_map = {}
        self.error_message = ""

    def reload_model(self):
        """Reload student records and trained LBPH weights."""
        students = load_students()
        self.student_map = {s["id"]: s for s in students}

        if os.path.exists(TRAINER_PATH) and len(self.student_map) > 0:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(TRAINER_PATH)
        else:
            self.recognizer = None

    def start(self):
        """Start the webcam safely with Windows DirectShow fallback."""
        if self.is_running and self.cap is not None and self.cap.isOpened():
            self.reload_model()
            return True, "Webcam is already running."

        self.stop()
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.is_running = False
            self.error_message = "Webcam not detected or busy in another application."
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            return False, self.error_message

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.is_running = True
        self.error_message = ""
        self.reload_model()
        return True, "Webcam started successfully."

    def stop(self):
        """Stop webcam and release hardware resources."""
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _status_frame(self, message):
        """Create a clean placeholder JPEG frame when webcam is stopped or unavailable."""
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        canvas[:] = (30, 41, 59)
        cv2.putText(
            canvas,
            message,
            (65, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )
        _, jpeg = cv2.imencode(".jpg", canvas)
        return jpeg.tobytes()

    def get_frame(self):
        """Read current webcam frame, detect & label multiple faces, and return JPEG bytes."""
        if not self.is_running or self.cap is None or not self.cap.isOpened():
            msg = self.error_message or "Camera is stopped. Click 'Start Webcam'."
            return self._status_frame(msg)

        ok, frame = self.cap.read()
        if not ok or frame is None:
            return self._status_frame("Unable to read frame from webcam.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)

        faces = face_cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            label = "Unknown"
            color = (0, 0, 220)

            if self.recognizer is not None:
                face_roi = gray_eq[y:y + h, x:x + w]
                face_resized = cv2.resize(face_roi, (200, 200))
                pred_id, confidence = self.recognizer.predict(face_resized)

                if confidence < 78 and pred_id in self.student_map:
                    student = self.student_map[pred_id]
                    label = f"{student['name']} ({student['usn']})"
                    color = (34, 163, 74)
                    mark_attendance_in_csv(student["name"], student["usn"])

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            top_y = max(y - 28, 10)
            cv2.rectangle(frame, (x, top_y), (x + max(w, 120), top_y + 26), color, -1)
            cv2.putText(
                frame,
                label,
                (x + 6, top_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2
            )

        _, jpeg = cv2.imencode(".jpg", frame)
        return jpeg.tobytes()
