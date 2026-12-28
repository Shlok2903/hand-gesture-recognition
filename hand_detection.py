
import cv2
import mediapipe as mp

# Load hand image
image = cv2.imread("two_fingers.jpg")

if image is None:
    print("Hand image not found!")
    exit()

# Get image dimensions
height, width, _ = image.shape

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2
)

# Define hand landmark connections
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Finger landmark IDs
finger_tips = [8, 12, 16, 20]
finger_joints = [6, 10, 14, 18]

finger_names = ["Index", "Middle", "Ring", "Pinky"]

# Create hand detector
with HandLandmarker.create_from_options(options) as detector:

    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    # Detect hands
    result = detector.detect(mp_image)

    print("Hands detected:", len(result.hand_landmarks))

    # Process each detected hand
    for hand_landmarks in result.hand_landmarks:

        points = []

        # Convert normalized coordinates to pixels
        for landmark in hand_landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            points.append((x, y))

        # Draw hand connections
        for start, end in connections:
            cv2.line(
                image,
                points[start],
                points[end],
                (0, 255, 0),
                2
            )

        # Draw landmark points
        for point in points:
            cv2.circle(
                image,
                point,
                5,
                (0, 0, 255),
                -1
            )

        # Detect fingers
        finger_count = 0

        for i in range(4):
            tip_y = points[finger_tips[i]][1]
            joint_y = points[finger_joints[i]][1]

            if tip_y < joint_y:
                status = "OPEN"
                finger_count += 1
            else:
                status = "CLOSED"

            print(f"{finger_names[i]}: {status}")

        # Detect thumb
        thumb_tip_x = points[4][0]
        thumb_joint_x = points[3][0]

        if thumb_tip_x < thumb_joint_x:
            thumb_status = "OPEN"
            finger_count += 1
        else:
            thumb_status = "CLOSED"

        print("Thumb:", thumb_status)
        print("Total open fingers:", finger_count)

        # Display finger count
        cv2.putText(
            image,
            f"Open Fingers: {finger_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

    # Display final image
    cv2.imshow("MediaPipe Finger Detection", image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
