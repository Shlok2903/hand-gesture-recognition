
import cv2
import os
import numpy as np

from src.hand_detector import HandDetector
from src.gesture_recognizer import analyze_hand


IMAGE_PATH = "two_fingers.jpg"
EXPECTED_GESTURE = "PEACE"

ROTATION_ANGLES = [0, 15, 30, 45, 60, 90, -15, -30, -45]


def rotate_image(image, angle):

    height, width = image.shape[:2]

    center = (width // 2, height // 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    # Calculate expanded canvas dimensions
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])

    new_width = int(height * sin + width * cos)
    new_height = int(height * cos + width * sin)

    # Adjust translation to keep the image centered
    matrix[0, 2] += new_width / 2 - center[0]
    matrix[1, 2] += new_height / 2 - center[1]

    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        borderValue=(255, 255, 255)
    )

    return rotated


def crop_and_resize(image):

    # Identify pixels that are not close to pure white
    mask = cv2.inRange(
        image,
        (0, 0, 0),
        (245, 245, 245)
    )

    # Find the bounding box of the visible hand
    points = cv2.findNonZero(mask)

    if points is None:
        return image

    x, y, w, h = cv2.boundingRect(points)

    # Add margin around the hand
    margin = int(max(w, h) * 0.08)

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(image.shape[1], x + w + margin)
    y2 = min(image.shape[0], y + h + margin)

    cropped = image[y1:y2, x1:x2]

    # Create a square white canvas
    height, width = cropped.shape[:2]
    size = max(height, width)

    square = np.ones(
        (size, size, 3),
        dtype=np.uint8
    ) * 255

    offset_x = (size - width) // 2
    offset_y = (size - height) // 2

    square[
        offset_y:offset_y + height,
        offset_x:offset_x + width
    ] = cropped

    # Resize to 640 x 640
    resized = cv2.resize(
        square,
        (640, 640)
    )

    return resized


def save_rotated_images(image):

    output_folder = "rotation_debug"

    os.makedirs(output_folder, exist_ok=True)

    for angle in ROTATION_ANGLES:

        rotated = rotate_image(image, angle)

        filename = f"rotation_{angle}.jpg"
        output_path = os.path.join(output_folder, filename)

        cv2.imwrite(output_path, rotated)

        print(f"Saved: {output_path}")


def run_rotation_tests():

    image = cv2.imread(IMAGE_PATH)

    if image is None:
        print("Could not load image:", IMAGE_PATH)
        return

    # Save original rotated images for debugging
    save_rotated_images(image)

    detector = HandDetector(
        model_path="hand_landmarker.task",
        num_hands=1
    )

    passed = 0
    failed = 0

    try:

        print("\n======= ROTATION TESTING =======\n")

        for angle in ROTATION_ANGLES:

            # Rotate original image
            rotated_image = rotate_image(image, angle)

            # Crop background and resize
            processed_image = crop_and_resize(rotated_image)

            # Detect hand
            detected_hands = detector.detect(processed_image)

            print(f"Rotation: {angle} degrees")

            if not detected_hands:

                print("Detected: NO HAND")
                print("Result: FAIL")
                failed += 1

            else:

                analysis = analyze_hand(detected_hands[0])

                detected_gesture = analysis["gesture"]

                print("Expected:", EXPECTED_GESTURE)
                print("Detected:", detected_gesture)

                if detected_gesture == EXPECTED_GESTURE:

                    print("Result: PASS")
                    passed += 1

                else:

                    print("Result: FAIL")
                    failed += 1

            print("-" * 40)

    finally:
        detector.close()

    print("\n======= ROTATION TEST SUMMARY =======")
    print("Total:", passed + failed)
    print("Passed:", passed)
    print("Failed:", failed)

    if failed == 0:
        print("ALL ROTATION TESTS PASSED!")
    else:
        print("SOME ROTATION TESTS FAILED!")


if __name__ == "__main__":
    run_rotation_tests()
