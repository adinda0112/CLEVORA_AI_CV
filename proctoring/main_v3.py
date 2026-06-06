import cv2
import mediapipe as mp
import time

# =====================
# MEDIAPIPE FACE MESH
# =====================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# =====================
# VIOLATION SYSTEM
# =====================

violations = 0
max_violations = 3

head_turn_start = None
head_violation_given = False

# =====================
# WEBCAM
# =====================

cap = cv2.VideoCapture(0)

head_direction = "CENTER"

while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            # =====================
            # NOSE LANDMARK
            # =====================

            nose = face_landmarks.landmark[1]

            h, w, c = frame.shape

            nose_x = int(nose.x * w)
            nose_y = int(nose.y * h)

            cv2.circle(
                frame,
                (nose_x, nose_y),
                5,
                (0, 255, 0),
                -1
            )

            # =====================
            # HEAD DIRECTION
            # =====================

            frame_center = w // 2

            if nose_x < frame_center - 80:

                head_direction = "LEFT"

            elif nose_x > frame_center + 80:

                head_direction = "RIGHT"

            else:

                head_direction = "CENTER"

            # =====================
            # HEAD TURN VIOLATION
            # =====================

            if head_direction in ["LEFT", "RIGHT"]:

                if head_turn_start is None:
                    head_turn_start = time.time()

                elapsed = time.time() - head_turn_start

                cv2.putText(
                    frame,
                    f"Head Turn: {int(elapsed)}s",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

                # hanya 1 pelanggaran
                if elapsed >= 5 and not head_violation_given:

                    violations += 1

                    print(
                        f"[PELANGGARAN] Menoleh terlalu lama | Total: {violations}"
                    )

                    head_violation_given = True

            else:

                head_turn_start = None
                head_violation_given = False

            # =====================
            # STATUS TEXT
            # =====================

            cv2.putText(
                frame,
                "FACE DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"LOOKING: {head_direction}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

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
    # EXAM TERMINATED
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
            "Clevora AI V3",
            frame
        )

        cv2.waitKey(3000)

        break

    # =====================
    # SHOW FRAME
    # =====================

    cv2.imshow(
        "Clevora AI V3",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =====================
# CLEANUP
# =====================

cap.release()
cv2.destroyAllWindows()