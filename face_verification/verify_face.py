import sys
from deepface import DeepFace

registered = sys.argv[1]
exam = sys.argv[2]

result = DeepFace.verify(
    img1_path=registered,
    img2_path=exam,
    detector_backend="opencv",
    enforce_detection=False
)

print(result["verified"])