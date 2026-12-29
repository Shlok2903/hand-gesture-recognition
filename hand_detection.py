
import cv2
import mediapipe as mp
import math

# Load hand image
image = cv2.imread("only_thumb.jpg")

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

# Finger names
finger_names = ["Index", "Middle", "Ring", "Pinky"]


# Calculate angle between three points
def calculate_angle(a, b, c):

    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])

    dot_product = ba[0] * bc[0] + ba[1] * bc[1]

    magnitude_ba = math.sqrt(
        ba[0] ** 2 + ba[1] ** 2
    )

    magnitude_bc = math.sqrt(
        bc[0] ** 2 + bc[1] ** 2
    )

    if magnitude_ba == 0 or magnitude_bc == 0:
        return 0

    cosine_angle = dot_product / (magnitude_ba * magnitude_bc)
    cosine_angle = max(-1, min(1, cosine_angle))

    angle = math.degrees(math.acos(cosine_angle))

    return angle


# Calculate distance between two points
def calculate_distance(a, b):

    distance = math.sqrt(
        (a[0] - b[0]) ** 2 +
        (a[1] - b[1]) ** 2
    )

    return distance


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

        # Convert normalized coordinates to pixel coordinates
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

        # Detect four fingers using angles
        finger_status = []

        finger_angles = [
            (5, 6, 8),       # Index
            (9, 10, 12),     # Middle
            (13, 14, 16),    # Ring
            (17, 18, 20)     # Pinky
        ]

        for i, (a, b, c) in enumerate(finger_angles):

            angle = calculate_angle(
                points[a],
                points[b],
                points[c]
            )

            if angle > 150:
                status = 1
            else:
                status = 0

            finger_status.append(status)

            print(f"{finger_names[i]} angle: {angle:.2f}°")

        # Thumb detection
        thumb_angle = calculate_angle(
            points[2],
            points[3],
            points[4]
        )

        thumb_tip_distance = calculate_distance(
            points[4],
            points[5]
        )

        thumb_base_distance = calculate_distance(
            points[2],
            points[5]
        )

        # Calculate thumb distance ratio
        thumb_ratio = (
            thumb_tip_distance / thumb_base_distance
            if thumb_base_distance > 0 else 0
        )

        # Determine whether thumb is extended
        if thumb_angle > 140 and thumb_ratio > 1.5:
            thumb_status = 1
        else:
            thumb_status = 0

        print(f"Thumb angle: {thumb_angle:.2f}°")
        print(f"Thumb ratio: {thumb_ratio:.2f}")
        print(f"Thumb status: {thumb_status}")

        # Combine all finger statuses
        fingers = [thumb_status] + finger_status

        # Count open fingers
        finger_count = sum(fingers)

        # Recognize gestures
        if fingers == [1, 1, 1, 1, 1]:
            gesture = "OPEN PALM"

        elif fingers == [0, 0, 0, 0, 0]:
            gesture = "FIST"

        elif finger_status == [1, 1, 0, 0]:
            gesture = "PEACE"

        elif fingers == [1, 0, 0, 0, 0]:
            gesture = "THUMBS UP"

        elif finger_status == [1, 0, 0, 0]:
            gesture = "POINTING"

        else:
            gesture = "UNKNOWN"

        print("Finger status:", fingers)
        print("Open fingers:", finger_count)
        print("Detected gesture:", gesture)

        

# =====================================
# RESPONSIVE VISUAL GESTURE DASHBOARD
# =====================================

# Calculate dashboard scale based on image width
scale = width / 900

# Dashboard dimensions
panel_x = int(20 * scale)
panel_y = int(20 * scale)
panel_width = int(width * 0.55)
panel_height = int(420 * scale)

# Create dark dashboard background
overlay = image.copy()

cv2.rectangle(
    overlay,
    (panel_x, panel_y),
    (panel_x + panel_width, panel_y + panel_height),
    (25, 25, 25),
    -1
)

# Blend overlay with original image
image = cv2.addWeighted(
    overlay,
    0.90,
    image,
    0.10,
    0
)

# Dashboard title
cv2.putText(
    image,
    "GESTURE RECOGNITION DASHBOARD",
    (panel_x + int(20 * scale), panel_y + int(45 * scale)),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.85 * scale,
    (255, 255, 255),
    max(1, int(2 * scale))
)

# Separator
cv2.line(
    image,
    (panel_x + int(20 * scale), panel_y + int(65 * scale)),
    (panel_x + panel_width - int(20 * scale), panel_y + int(65 * scale)),
    (150, 150, 150),
    max(1, int(scale))
)

# Display detected gesture
cv2.putText(
    image,
    f"GESTURE: {gesture}",
    (panel_x + int(20 * scale), panel_y + int(115 * scale)),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.0 * scale,
    (0, 255, 255),
    max(2, int(3 * scale))
)

# Display finger count
cv2.putText(
    image,
    f"OPEN FINGERS: {finger_count}/5",
    (panel_x + int(20 * scale), panel_y + int(165 * scale)),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8 * scale,
    (255, 255, 255),
    max(1, int(2 * scale))
)

# Separator
cv2.line(
    image,
    (panel_x + int(20 * scale), panel_y + int(190 * scale)),
    (panel_x + panel_width - int(20 * scale), panel_y + int(190 * scale)),
    (150, 150, 150),
    max(1, int(scale))
)

# Finger names
display_names = [
    "Thumb",
    "Index",
    "Middle",
    "Ring",
    "Pinky"
]

# Display finger statuses
for i, status in enumerate(fingers):

    y_position = panel_y + int((235 + i * 35) * scale)

    if status == 1:
        status_text = "OPEN"
        status_color = (0, 255, 0)
    else:
        status_text = "CLOSED"
        status_color = (0, 0, 255)

    # Draw finger name
    cv2.putText(
        image,
        display_names[i],
        (panel_x + int(20 * scale), y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75 * scale,
        (255, 255, 255),
        max(1, int(2 * scale))
    )

    # Draw finger status
    cv2.putText(
        image,
        status_text,
        (panel_x + int(220 * scale), y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75 * scale,
        status_color,
        max(1, int(2 * scale))
    )



    # Display final image
    cv2.imshow("MediaPipe Gesture Recognition", image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
