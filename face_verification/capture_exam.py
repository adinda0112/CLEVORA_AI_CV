import cv2

cap = cv2.VideoCapture(0)

ret, frame = cap.read()

if ret:

    cv2.imwrite(
        "exam_face.jpg",
        frame
    )

    print("Exam face captured")

cap.release()