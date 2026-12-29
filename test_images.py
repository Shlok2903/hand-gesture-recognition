
import cv2

from src.hand_detector import HandDetector
from src.gesture_recognizer import analyze_hand


# Images and their expected gestures
TEST_CASES = {
    "hand.jpeg": "OPEN PALM",
    "closed.jpg": "FIST",
    "two_fingers.jpg": "PEACE",
    "only_thumb.jpg": "THUMBS UP"
}


def run_tests():

    detector = HandDetector(
        model_path="hand_landmarker.task",
        num_hands=2
    )

    passed = 0
    failed = 0

    try:

        print("\n========== GESTURE TESTING ==========\n")

        for image_path, expected_gesture in TEST_CASES.items():

            print(f"Testing: {image_path}")

            # Load image
            image = cv2.imread(image_path)

            if image is None:
                print("ERROR: Image could not be loaded.")
                failed += 1
                print("-" * 40)
                continue

            # Detect hands
            detected_hands = detector.detect(image)

            if not detected_hands:
                print("Detected: NO HAND")
                print(f"Expected: {expected_gesture}")
                print("Result: FAIL")
                failed += 1
                print("-" * 40)
                continue

            # Analyze first detected hand
            analysis = analyze_hand(detected_hands[0])

            detected_gesture = analysis["gesture"]

            print(f"Expected: {expected_gesture}")
            print(f"Detected: {detected_gesture}")

            # Compare results
            if detected_gesture == expected_gesture:

                print("Result: PASS")
                passed += 1

            else:

                print("Result: FAIL")
                failed += 1

            print("-" * 40)

    finally:
        detector.close()

    # Final summary
    total = passed + failed

    print("\n========== TEST SUMMARY ==========")
    print(f"Total Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if failed == 0:
        print("\nALL TESTS PASSED!")
    else:
        print("\nSOME TESTS FAILED!")


if __name__ == "__main__":
    run_tests()
