import cv2
import mediapipe as mp
import time

# =====================
# MEDIAPIPE HANDS
# =====================

mp_hands = mp.solutions.hands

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

hand_start_time = None
two_hands_start = None
hand_violation_given = False

# =====================
# CAMERA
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

    results = hands.process(rgb)

    hand_count = 0

    # =====================
    # HAND DETECTION
    # =====================

    if results.multi_hand_landmarks:

        hand_count = len(
            results.multi_hand_landmarks
        )

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # =====================
    # HAND TIMER
    # =====================

    if hand_count > 0:

        if hand_start_time is None:
            hand_start_time = time.time()

        elapsed = time.time() - hand_start_time

        cv2.putText(
            frame,
            f"Hand Visible: {int(elapsed)}s",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        # Warning 5 detik

        if elapsed >= 5:

            cv2.putText(
                frame,
                "WARNING: HAND DETECTED",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 165, 255),
                2
            )

        # Pelanggaran 10 detik

        if elapsed >= 10 and not hand_violation_given:

            violations += 1

            print(
                f"[PELANGGARAN] Tangan terlihat terlalu lama | Total: {violations}"
            )

            hand_violation_given = True

    else:

        hand_start_time = None
        hand_violation_given = False

    # =====================
    # STATUS
    # =====================

    cv2.putText(
        frame,
        f"Hands: {hand_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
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
            (40, 260),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            3
        )

        cv2.imshow(
            "Hand Detection",
            frame
        )

        cv2.waitKey(3000)

        break

    # =====================
    # SHOW FRAME
    # =====================

    cv2.imshow(
        "Hand Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =====================
# CLEANUP
# =====================

cap.release()
cv2.destroyAllWindows()