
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

    # Get video properties
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    if video_fps <= 0:
        video_fps = 30

    print(f"Video FPS: {video_fps:.2f}")

    # Initialize detector in VIDEO mode
    detector = HandDetector(
        model_path=MODEL_PATH,
        num_hands=2,
        running_mode="VIDEO"
    )

    frame_index = 0
    previous_time = time.time()
    previous_gestures = {}

    print("\nVideo processing started!")
    print("Press Q to quit.\n")

    try:

        while True:

            # Read next frame
            success, frame = cap.read()

            if not success:
                print("\nVideo finished!")
                break

            # Generate timestamp in milliseconds
            timestamp_ms = int(
                frame_index * 1000 / video_fps
            )

            frame_index += 1

            # Detect hands using VIDEO mode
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

                # Print only when gesture changes
                if previous_gestures.get(hand_index) != gesture:

                    print(
                        f"Hand {hand_index + 1}: {gesture}"
                    )

                    if gesture == "UNKNOWN":

                        print(
                            "Finger status:",
                            analysis["fingers"]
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

            # Calculate processing FPS
            current_time = time.time()
            elapsed_time = current_time - previous_time

            fps = 1 / elapsed_time if elapsed_time > 0 else 0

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

            # Display processed frame
            cv2.imshow(
                "Hand Gesture Recognition - VIDEO Mode",
                frame
            )

            # Quit when Q is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nStopped by user.")
                break

    finally:

        cap.release()
        detector.close()
        cv2.destroyAllWindows()

        print("Video processing stopped.")


if __name__ == "__main__":
    main()
