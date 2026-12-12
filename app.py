import os
import csv
import time
from datetime import datetime, timedelta
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    Response,
    jsonify,
    send_from_directory,
    send_file
)
import cv2
import numpy as np
from werkzeug.utils import secure_filename

from camera import (
    ensure_directories_and_files,
    load_students,
    detect_and_crop_face,
    decode_base64_image,
    train_model,
    VideoCamera,
    STUDENTS_CSV,
    ATTENDANCE_CSV,
    KNOWN_FACES_DIR
)

app = Flask(__name__)
app.secret_key = "faceattend_secret_key_change_for_production"

# Ensure folders and CSVs exist on startup, train initial model if photos exist
ensure_directories_and_files()
train_model()
camera = VideoCamera()


def read_attendance():
    """Read all attendance rows from data/attendance.csv."""
    ensure_directories_and_files()
    records = []
    with open(ATTENDANCE_CSV, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append({
                "name": (row.get("name") or "").strip(),
                "usn": (row.get("usn") or "").strip(),
                "date": (row.get("date") or "").strip(),
                "time": (row.get("time") or "").strip(),
                "status": (row.get("status") or "Present").strip()
            })
    return records


def save_students(students):
    """Write full student list to data/students.csv."""
    ensure_directories_and_files()
    with open(STUDENTS_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "name", "usn", "photo"])
        for s in students:
            writer.writerow([s["id"], s["name"], s["usn"], s["photo"]])


def _decode_uploaded_bytes(file_storage):
    """Convert uploaded file bytes into an OpenCV BGR image."""
    if not file_storage or not file_storage.filename:
        return None
    raw_bytes = file_storage.read()
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@app.route("/known_faces/<path:filename>")
def serve_known_face(filename):
    """Serve student profile photos from known_faces/."""
    safe_name = os.path.basename(filename)
    return send_from_directory(KNOWN_FACES_DIR, safe_name)


@app.route("/")
def dashboard():
    """Render main dashboard with real CSV statistics and 7-day attendance chart data."""
    students = load_students()
    attendance = read_attendance()
    today_str = datetime.now().strftime("%Y-%m-%d")

    total_students = len(students)
    present_usns_today = {
        row["usn"].upper()
        for row in attendance
        if row["date"] == today_str and row["status"].lower() == "present"
    }
    present_today = len(present_usns_today)
    absent_today = max(total_students - present_today, 0)
    attendance_pct = round((present_today / total_students) * 100, 1) if total_students > 0 else 0.0

    chart_labels = []
    chart_counts = []
    for days_ago in range(6, -1, -1):
        dt = datetime.now() - timedelta(days=days_ago)
        day_iso = dt.strftime("%Y-%m-%d")
        day_label = dt.strftime("%b %d")
        day_count = len({
            row["usn"].upper()
            for row in attendance
            if row["date"] == day_iso and row["status"].lower() == "present"
        })
        chart_labels.append(day_label)
        chart_counts.append(day_count)

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        total_students=total_students,
        present_today=present_today,
        absent_today=absent_today,
        attendance_pct=attendance_pct,
        chart_labels=chart_labels,
        chart_counts=chart_counts,
        today_str=today_str
    )


@app.route("/students")
def view_students():
    """Display registered students with optional search by name or USN."""
    students = load_students()
    raw_query = request.args.get("q", "").strip()
    q_lower = raw_query.lower()

    if q_lower:
        students = [
            s for s in students
            if q_lower in s["name"].lower() or q_lower in s["usn"].lower()
        ]

    return render_template(
        "students.html",
        active_page="students",
        students=students,
        search_query=raw_query
    )


@app.route("/register", methods=["GET", "POST"])
def register_student():
    """Register a student via upload or webcam capture, save to CSV, and retrain model."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        usn = request.form.get("usn", "").strip().upper()
        captured_image = request.form.get("captured_image", "").strip()
        uploaded_photo = request.files.get("photo")

        if not name or not usn:
            flash("Please enter both Student Name and USN.", "error")
            return redirect(url_for("register_student"))

        students = load_students()
        if any(s["usn"].upper() == usn for s in students):
            flash(f"USN '{usn}' is already registered.", "error")
            return redirect(url_for("register_student"))

        image_bgr = None
        if captured_image:
            try:
                image_bgr = decode_base64_image(captured_image)
            except Exception:
                image_bgr = None
        elif uploaded_photo and uploaded_photo.filename:
            image_bgr = _decode_uploaded_bytes(uploaded_photo)

        if image_bgr is None:
            flash("Please upload a photo or capture one from the webcam.", "error")
            return redirect(url_for("register_student"))

        if detect_and_crop_face(image_bgr) is None:
            flash("No clear face detected. Use a clear front-facing photo or webcam shot.", "error")
            return redirect(url_for("register_student"))

        new_id = max([s["id"] for s in students], default=0) + 1
        safe_usn = secure_filename(usn) or f"student_{new_id}"
        filename = f"{new_id}_{safe_usn}.jpg"
        save_path = os.path.join(KNOWN_FACES_DIR, filename)
        cv2.imwrite(save_path, image_bgr)

        students.append({
            "id": new_id,
            "name": name,
            "usn": usn,
            "photo": filename
        })
        save_students(students)
        train_model()
        camera.reload_model()

        flash(f"Registered {name} ({usn}) and updated recognition model.", "success")
        return redirect(url_for("view_students"))

    return render_template("register.html", active_page="register")


@app.route("/students/edit/<int:student_id>", methods=["POST"])
def edit_student(student_id):
    """Update student name, USN, and optional photo, then retrain LBPH model."""
    students = load_students()
    student = next((s for s in students if s["id"] == student_id), None)

    if not student:
        flash("Student record not found.", "error")
        return redirect(url_for("view_students"))

    new_name = request.form.get("name", "").strip()
    new_usn = request.form.get("usn", "").strip().upper()
    uploaded_photo = request.files.get("photo")

    if not new_name or not new_usn:
        flash("Student Name and USN are required.", "error")
        return redirect(url_for("view_students"))

    if any(s["usn"].upper() == new_usn and s["id"] != student_id for s in students):
        flash(f"Another student already uses USN '{new_usn}'.", "error")
        return redirect(url_for("view_students"))

    old_usn = student["usn"].upper()
    student["name"] = new_name
    student["usn"] = new_usn

    if uploaded_photo and uploaded_photo.filename:
        new_img = _decode_uploaded_bytes(uploaded_photo)
        if new_img is None or detect_and_crop_face(new_img) is None:
            flash("Replacement photo must show a clear front-facing face.", "error")
            return redirect(url_for("view_students"))

        old_photo_path = os.path.join(KNOWN_FACES_DIR, student["photo"])
        if os.path.exists(old_photo_path):
            os.remove(old_photo_path)

        new_filename = f"{student_id}_{secure_filename(new_usn) or f'student_{student_id}'}.jpg"
        cv2.imwrite(os.path.join(KNOWN_FACES_DIR, new_filename), new_img)
        student["photo"] = new_filename

    save_students(students)

    # Sync updated name/USN in attendance records
    attendance = read_attendance()
    with open(ATTENDANCE_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "usn", "date", "time", "status"])
        for row in attendance:
            if row["usn"].upper() == old_usn:
                writer.writerow([new_name, new_usn, row["date"], row["time"], row["status"]])
            else:
                writer.writerow([row["name"], row["usn"], row["date"], row["time"], row["status"]])

    train_model()
    camera.reload_model()

    flash("Student details updated and model retrained.", "success")
    return redirect(url_for("view_students"))


@app.route("/students/delete/<int:student_id>", methods=["POST"])
def delete_student(student_id):
    """Delete student from CSV and known_faces/, then retrain LBPH model."""
    students = load_students()
    student = next((s for s in students if s["id"] == student_id), None)

    if not student:
        flash("Student record not found.", "error")
        return redirect(url_for("view_students"))

    photo_path = os.path.join(KNOWN_FACES_DIR, student["photo"])
    if os.path.exists(photo_path):
        os.remove(photo_path)

    remaining = [s for s in students if s["id"] != student_id]
    save_students(remaining)
    train_model()
    camera.reload_model()

    flash(f"Deleted student '{student['name']}' and updated model.", "success")
    return redirect(url_for("view_students"))


@app.route("/live")
def live_attendance():
    """Render live webcam face recognition attendance page."""
    return render_template("live.html", active_page="live")


def mjpeg_stream():
    """Yield multipart JPEG frames for the live camera feed."""
    while True:
        frame_bytes = camera.get_frame()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )
        time.sleep(0.04)


@app.route("/video_feed")
def video_feed():
    """MJPEG stream endpoint."""
    return Response(mjpeg_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/camera/start", methods=["POST"])
def camera_start():
    """Start webcam session."""
    success, message = camera.start()
    return jsonify({"success": success, "message": message})


@app.route("/camera/stop", methods=["POST"])
def camera_stop():
    """Stop webcam session."""
    camera.stop()
    return jsonify({"success": True, "message": "Webcam stopped."})


@app.route("/api/today_attendance")
def api_today_attendance():
    """Return today's marked attendance records for live table updates."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    records = [r for r in read_attendance() if r["date"] == today_str]
    records.reverse()
    return jsonify({"records": records, "count": len(records)})


@app.route("/attendance")
def attendance_records():
    """Display attendance records with search and date filtering."""
    records = read_attendance()
    search_q = request.args.get("q", "").strip()
    date_filter = request.args.get("date", "").strip()

    if search_q:
        q_lower = search_q.lower()
        records = [
            r for r in records
            if q_lower in r["name"].lower() or q_lower in r["usn"].lower()
        ]

    if date_filter:
        records = [r for r in records if r["date"] == date_filter]

    records.reverse()

    return render_template(
        "attendance.html",
        active_page="attendance",
        records=records,
        search_query=search_q,
        date_filter=date_filter
    )


@app.route("/attendance/download")
def download_attendance():
    """Download data/attendance.csv as a CSV file."""
    ensure_directories_and_files()
    return send_file(
        ATTENDANCE_CSV,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"attendance_{datetime.now().strftime('%Y%m%d')}.csv"
    )


if __name__ == "__main__":
    try:
        app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
    finally:
        camera.stop()