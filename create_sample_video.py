
import cv2
import os


GESTURES = [
    ("hand.jpeg", "OPEN PALM"),
    ("closed.jpg", "FIST"),
    ("two_fingers.jpg", "PEACE"),
    ("only_thumb.jpg", "THUMBS UP")
]

OUTPUT_PATH = "videos/sample_hand.mp4"

VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480
FPS = 30
DURATION = 3


def create_video():

    os.makedirs("videos", exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    video = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        FPS,
        (VIDEO_WIDTH, VIDEO_HEIGHT)
    )

    if not video.isOpened():
        print("Could not create video!")
        return

    for image_path, gesture_name in GESTURES:

        image = cv2.imread(image_path)

        if image is None:
            print(f"Image not found: {image_path}")
            continue

        # Resize image while preserving aspect ratio
        height, width = image.shape[:2]

        scale = min(
            VIDEO_WIDTH / width,
            VIDEO_HEIGHT / height
        )

        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = cv2.resize(
            image,
            (new_width, new_height)
        )

        # Create white video frame
        frame = 255 * __import__("numpy").ones(
            (VIDEO_HEIGHT, VIDEO_WIDTH, 3),
            dtype="uint8"
        )

        x = (VIDEO_WIDTH - new_width) // 2
        y = (VIDEO_HEIGHT - new_height) // 2

        frame[y:y + new_height, x:x + new_width] = resized

        # Add gesture label
        cv2.rectangle(
            frame,
            (0, 0),
            (VIDEO_WIDTH, 65),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            frame,
            gesture_name,
            (20, 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Hold each gesture for 3 seconds
        for _ in range(FPS * DURATION):
            video.write(frame)

        print(f"Added gesture: {gesture_name}")

    video.release()

    print("\nVideo created successfully!")
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    create_video()
