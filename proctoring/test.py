import mediapipe as mp

print("File:", mp.__file__)
print("Version:", mp.__version__)

try:
    print("Solutions ada?", hasattr(mp, "solutions"))
    print(mp.solutions)
except Exception as e:
    print("ERROR:", e)