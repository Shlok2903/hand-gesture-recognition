
import cv2
import time

from src.hand_detector import HandDetector
from src.gesture_recognizer import analyze_hand
from src.dashboard import draw_hand, draw_dashboard


MODEL_PATH = "hand_landmarker.task"

# Webcam settings
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720


def main():

    # Open webcam
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Error: Could not access webcam.")
        print("Check camera connection and permissions.")
        return

    # Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # Initialize detector in VIDEO mode
    detector = HandDetector(
        model_path=MODEL_PATH,
        num_hands=2,
        running_mode="VIDEO"
    )

    frame_index = 0
    previous_time = time.time()
    previous_gestures = {}

    print("\nWebcam started successfully!")
    print("Show your hand in front of the camera.")
    print("Press Q to quit.\n")

    try:

        while True:

            # Capture webcam frame
            success, frame = cap.read()

            if not success:
                print("Error: Could not read webcam frame.")
                break

            # Mirror webcam frame
            frame = cv2.flip(frame, 1)

            # Generate timestamp in milliseconds
            timestamp_ms = int(
                frame_index * 1000 / 30
            )

            frame_index += 1

            # Detect hands
            detected_hands = detector.detect(
                frame,
                timestamp_ms=timestamp_ms
            )

            current_gestures = {}

            for hand_index, points in enumerate(detected_hands):

                # Analyze hand
                analysis = analyze_hand(points)

                gesture = analysis["gesture"]

                current_gestures[hand_index] = gesture

                # Draw hand skeleton
                frame = draw_hand(frame, points)

                # Draw dashboard
                frame = draw_dashboard(frame, analysis)

                # Print gesture only when it changes
                if previous_gestures.get(hand_index) != gesture:

                    print(
                        f"Hand {hand_index + 1}: {gesture}"
                    )

            previous_gestures = current_gestures

            # Calculate FPS
            current_time = time.time()
            elapsed_time = current_time - previous_time

            fps = (
                1 / elapsed_time
                if elapsed_time > 0
                else 0
            )

            previous_time = current_time

            # Display FPS
            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (frame.shape[1] - 150, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Display webcam output
            cv2.imshow(
                "Real-Time Hand Gesture Recognition",
                frame
            )

            # Quit when Q is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nWebcam stopped by user.")
                break

    finally:

        # Release resources
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

        print("Webcam resources released.")


if __name__ == "__main__":
    main()
