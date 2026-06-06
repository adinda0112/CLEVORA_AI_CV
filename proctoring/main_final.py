import cv2
import mediapipe as mp
import time

# =====================
# MEDIAPIPE
# =====================

mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

# Face Detection
face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.7
)

# Face Mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# =====================
# VIOLATION SYSTEM
# =====================

violations = 0
max_violations = 3

face_missing_start = None
multi_face_start = None
head_turn_start = None
two_hands_start = None

face_missing_violation_given = False
multi_face_violation_given = False
head_violation_given = False
hand_violation_given = False

# =====================
# CAMERA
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

    # =====================
    # FACE DETECTION
    # =====================

    detection_results = face_detection.process(rgb)

    face_count = 0

    if detection_results.detections:

        face_count = len(
            detection_results.detections
        )

        for detection in detection_results.detections:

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
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        if elapsed >= 10 and not face_missing_violation_given:

            violations += 1

            print(
                f"[PELANGGARAN] Wajah hilang >10 detik | Total: {violations}"
            )

            face_missing_violation_given = True

    else:

        face_missing_start = None
        face_missing_violation_given = False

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
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        if elapsed >= 3 and not multi_face_violation_given:

            violations += 1

            print(
                f"[PELANGGARAN] Lebih dari 1 wajah | Total: {violations}"
            )

            multi_face_violation_given = True

    else:

        multi_face_start = None
        multi_face_violation_given = False

        # =====================
    # FACE MESH
    # =====================

    mesh_results = face_mesh.process(rgb)

    if mesh_results.multi_face_landmarks:

        for face_landmarks in mesh_results.multi_face_landmarks:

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

            frame_center = w // 2

            if nose_x < frame_center - 80:

                head_direction = "LEFT"

            elif nose_x > frame_center + 80:

                head_direction = "RIGHT"

            else:

                head_direction = "CENTER"

            # =====================
            # HEAD TURN
            # =====================

            if head_direction in ["LEFT", "RIGHT"]:

                if head_turn_start is None:
                    head_turn_start = time.time()

                elapsed = time.time() - head_turn_start

                cv2.putText(
                    frame,
                    f"Head Turn: {int(elapsed)}s",
                    (20, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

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
    # HAND DETECTION
    # =====================

    hand_results = hands.process(rgb)

    hand_count = 0

    if hand_results.multi_hand_landmarks:

        hand_count = len(
            hand_results.multi_hand_landmarks
        )

        for hand_landmarks in hand_results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # =====================
    # HAND WARNING
    # =====================

    if hand_count == 1:

        cv2.putText(
            frame,
            "WARNING: HAND DETECTED",
            (20, 320),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 165, 255),
            2
        )

    # =====================
    # TWO HANDS VIOLATION
    # =====================

    if hand_count >= 2:

        if two_hands_start is None:
            two_hands_start = time.time()

        elapsed = time.time() - two_hands_start

        cv2.putText(
            frame,
            f"Two Hands: {int(elapsed)}s",
            (20, 360),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        if elapsed >= 10 and not hand_violation_given:

            violations += 1

            print(
                f"[PELANGGARAN] Dua tangan terdeteksi terlalu lama | Total: {violations}"
            )

            hand_violation_given = True

    else:

        two_hands_start = None
        hand_violation_given = False

    # =====================
    # STATUS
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

    cv2.putText(
        frame,
        f"Hands: {hand_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"LOOKING: {head_direction}",
        (20, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Violations: {violations}",
        (20, 280),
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
            (50, 420),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            3
        )

        cv2.imshow(
            "Clevora AI Final",
            frame
        )

        cv2.waitKey(3000)

        break

    # =====================
    # SHOW FRAME
    # =====================

    cv2.imshow(
        "Clevora AI Final",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =====================
# CLEANUP
# =====================

cap.release()
cv2.destroyAllWindows()