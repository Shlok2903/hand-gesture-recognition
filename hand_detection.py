
import cv2

from src.hand_detector import HandDetector
from src.gesture_recognizer import analyze_hand
from src.dashboard import draw_hand, draw_dashboard


# =====================================
# CONFIGURATION
# =====================================

IMAGE_PATH = "hand.jpeg"
MODEL_PATH = "hand_landmarker.task"


# =====================================
# LOAD IMAGE
# =====================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    print(f"Error: Could not load image: {IMAGE_PATH}")
    raise SystemExit(1)

print("Image loaded successfully!")

# =====================================
# INITIALIZE HAND DETECTOR
# =====================================

detector = HandDetector(
    model_path=MODEL_PATH,
    num_hands=2
)

try:

    # =====================================
    # DETECT HANDS
    # =====================================

    detected_hands = detector.detect(image)

    print("Hands detected:", len(detected_hands))

    # =====================================
    # PROCESS EACH HAND
    # =====================================

    for hand_index, points in enumerate(detected_hands):

        print(f"\nProcessing Hand {hand_index + 1}")

        # Draw hand skeleton
        image = draw_hand(image, points)

        # Analyze hand and recognize gesture
        analysis = analyze_hand(points)

        # Display finger angles
        for finger_name, angle in analysis["finger_angles"].items():
            print(f"{finger_name} angle: {angle:.2f}°")

        print(f"Thumb angle: {analysis['thumb_angle']:.2f}°")
        print(f"Thumb ratio: {analysis['thumb_ratio']:.2f}")

        print("Finger status:", analysis["fingers"])
        print("Open fingers:", analysis["finger_count"])
        print("Detected gesture:", analysis["gesture"])

        # Draw visual dashboard
        image = draw_dashboard(image, analysis)

    if not detected_hands:
        print("No hands detected in the image.")

        cv2.putText(
            image,
            "NO HAND DETECTED",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # =====================================
    # DISPLAY RESULT
    # =====================================

    cv2.imshow("MediaPipe Gesture Recognition", image)

    print("\nPress any key on the image window to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

finally:
    # Release MediaPipe resources
    detector.close()
