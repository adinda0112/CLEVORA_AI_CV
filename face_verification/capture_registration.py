import cv2
import os

os.makedirs("registered_faces", exist_ok=True)

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    cv2.putText(
        frame,
        "Press S to Save Face",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow(
        "Face Registration",
        frame
    )

    key = cv2.waitKey(1)

    if key == ord('s'):

        cv2.imwrite(
            "registered_faces/dinda.jpg",
            frame
        )

        print("Face saved!")

        break

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()