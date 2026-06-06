import cv2
import mediapipe as mp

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

            # Titik hidung
            nose = face_landmarks.landmark[1]

            h, w, c = frame.shape

            nose_x = int(nose.x * w)
            nose_y = int(nose.y * h)

            # Titik hijau di hidung
            cv2.circle(
                frame,
                (nose_x, nose_y),
                5,
                (0, 255, 0),
                -1
            )

            # Tengah layar
            frame_center = w // 2

            # Deteksi arah kepala
            if nose_x < frame_center - 80:

                head_direction = "LEFT"

            elif nose_x > frame_center + 80:

                head_direction = "RIGHT"

            else:

                head_direction = "CENTER"

            # Tampilkan arah kepala
            cv2.putText(
                frame,
                f"LOOKING: {head_direction}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            # Face detected
            cv2.putText(
                frame,
                "FACE DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

    cv2.imshow(
        "Clevora AI V2",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()