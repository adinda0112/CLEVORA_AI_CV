import cv2
import mediapipe as mp
import time

# =====================
# MEDIAPIPE FACE DETECTION
# =====================

mp_face = mp.solutions.face_detection

face_detection = mp_face.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.7
)

# =====================
# VIOLATION SYSTEM
# =====================

violations = 0
max_violations = 3

face_missing_start = None
multi_face_start = None

# =====================
# WEBCAM
# =====================

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = face_detection.process(rgb)

    face_count = 0

    # =====================
    # FACE DETECTION
    # =====================

    if results.detections:

        face_count = len(results.detections)

        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            h, w, c = frame.shape

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)

            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            cv2.rectangle(
                frame,
                (x, y),
                (x + bw, y + bh),
                (0, 255, 0),
                2
            )

    # =====================
    # FACE MISSING
    # =====================

    if face_count == 0:

        if face_missing_start is None:
            face_missing_start = time.time()

        elapsed = time.time() - face_missing_start

        cv2.putText(
            frame,
            f"Face Missing: {int(elapsed)}s",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        if elapsed >= 10:

            violations += 1

            print(
                f"[PELANGGARAN] Wajah hilang >10 detik | Total: {violations}"
            )

            face_missing_start = None

    else:

        face_missing_start = None

    # =====================
    # MULTI FACE
    # =====================

    if face_count > 1:

        if multi_face_start is None:
            multi_face_start = time.time()

        elapsed = time.time() - multi_face_start

        cv2.putText(
            frame,
            f"Multiple Faces: {int(elapsed)}s",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        if elapsed >= 3:

            violations += 1

            print(
                f"[PELANGGARAN] Lebih dari 1 wajah | Total: {violations}"
            )

            multi_face_start = None

    else:

        multi_face_start = None

    # =====================
    # FACE COUNT
    # =====================

    cv2.putText(
        frame,
        f"Faces: {face_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # =====================
    # VIOLATION COUNT
    # =====================

    cv2.putText(
        frame,
        f"Violations: {violations}",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    # =====================
    # TERMINATE EXAM
    # =====================

    if violations >= max_violations:

        cv2.putText(
            frame,
            "EXAM TERMINATED",
            (50, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            3
        )

        cv2.imshow(
            "Clevora AI",
            frame
        )

        cv2.waitKey(3000)

        break

    # =====================
    # SHOW WEBCAM
    # =====================

    cv2.imshow(
        "Clevora AI",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =====================
# CLEANUP
# =====================

cap.release()
cv2.destroyAllWindows()