
import cv2
import time

from src.hand_detector import HandDetector
from src.gesture_recognizer import analyze_hand
from src.dashboard import draw_hand, draw_dashboard


VIDEO_PATH = "videos/sample_hand.mp4"
MODEL_PATH = "hand_landmarker.task"


def main():

    # Open video
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Could not open video:", VIDEO_PATH)
        return

    # Initialize hand detector
    detector = HandDetector(
        model_path=MODEL_PATH,
        num_hands=2
    )

    print("Video processing started!")
    print("Press Q to quit.\n")

    previous_time = 0
    previous_gestures = {}

    try:

        while True:

            # Read next frame
            success, frame = cap.read()

            if not success:
                print("\nVideo finished!")
                break

            # Detect hands
            detected_hands = detector.detect(frame)

            current_gestures = {}

            for hand_index, points in enumerate(detected_hands):

                # Analyze hand and recognize gesture
                analysis = analyze_hand(points)

                gesture = analysis["gesture"]
                current_gestures[hand_index] = gesture

                # Draw hand skeleton
                frame = draw_hand(frame, points)

                # Draw dashboard
                frame = draw_dashboard(frame, analysis)

                # Print only when gesture changes
                if previous_gestures.get(hand_index) != gesture:

                    print(
                        f"\nHand {hand_index + 1}: {gesture}"
                    )

                    # Extra information for debugging
                    if gesture == "UNKNOWN":

                        print(
                            "Finger status:",
                            analysis["fingers"]
                        )

                        print(
                            "Individual finger status:",
                            analysis["finger_status"]
                        )

                        print(
                            "Finger angles:",
                            analysis["finger_angles"]
                        )

                        print(
                            "Thumb angle:",
                            round(analysis["thumb_angle"], 2)
                        )

                        print(
                            "Thumb ratio:",
                            round(analysis["thumb_ratio"], 2)
                        )

            previous_gestures = current_gestures

            # Calculate FPS
            current_time = time.time()

            if previous_time != 0:
                fps = 1 / (current_time - previous_time)
            else:
                fps = 0

            previous_time = current_time

            # Display FPS on screen
            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (frame.shape[1] - 150, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Display processed frame
            cv2.imshow(
                "Hand Gesture Recognition - Video",
                frame
            )

            # Control playback speed
            if cv2.waitKey(33) & 0xFF == ord("q"):
                print("\nStopped by user.")
                break

    finally:

        # Release resources
        cap.release()
        detector.close()
        cv2.destroyAllWindows()

        print("Video processing stopped.")


if __name__ == "__main__":
    main()
