
import math


# Finger configuration
FINGER_NAMES = ["Index", "Middle", "Ring", "Pinky"]

FINGER_ANGLES = [
    (5, 6, 8),       # Index
    (9, 10, 12),     # Middle
    (13, 14, 16),    # Ring
    (17, 18, 20)     # Pinky
]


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

    cosine_angle = dot_product / (
        magnitude_ba * magnitude_bc
    )

    cosine_angle = max(-1, min(1, cosine_angle))

    return math.degrees(math.acos(cosine_angle))


# Calculate distance between two points
def calculate_distance(a, b):

    return math.sqrt(
        (a[0] - b[0]) ** 2 +
        (a[1] - b[1]) ** 2
    )


# Detect whether individual fingers are open or closed
def detect_fingers(points):

    finger_status = []
    finger_angle_values = {}

    for i, (a, b, c) in enumerate(FINGER_ANGLES):

        angle = calculate_angle(
            points[a],
            points[b],
            points[c]
        )

        status = 1 if angle > 150 else 0

        finger_status.append(status)

        finger_angle_values[FINGER_NAMES[i]] = angle

    return finger_status, finger_angle_values


# Detect whether thumb is open or closed
def detect_thumb(points):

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

    thumb_ratio = (
        thumb_tip_distance / thumb_base_distance
        if thumb_base_distance > 0 else 0
    )

    if thumb_angle > 140 and thumb_ratio > 1.3:
        thumb_status = 1
    else:
        thumb_status = 0

    return thumb_status, thumb_angle, thumb_ratio


# Recognize hand gesture
def recognize_gesture(fingers, finger_status):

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

    return gesture


# Complete gesture analysis
def analyze_hand(points):

    # Detect four fingers
    finger_status, finger_angles = detect_fingers(points)

    # Detect thumb
    thumb_status, thumb_angle, thumb_ratio = detect_thumb(points)

    # Combine all finger statuses
    fingers = [thumb_status] + finger_status

    # Count open fingers
    finger_count = sum(fingers)

    # Recognize gesture
    gesture = recognize_gesture(
        fingers,
        finger_status
    )

    return {
        "fingers": fingers,
        "finger_status": finger_status,
        "finger_count": finger_count,
        "finger_angles": finger_angles,
        "thumb_angle": thumb_angle,
        "thumb_ratio": thumb_ratio,
        "gesture": gesture
    }
