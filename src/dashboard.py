
import cv2


# Hand landmark connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


FINGER_NAMES = [
    "Thumb",
    "Index",
    "Middle",
    "Ring",
    "Pinky"
]


def draw_hand(image, points):

    # Draw connections between landmarks
    for start, end in HAND_CONNECTIONS:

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

    return image


def draw_dashboard(image, analysis):

    height, width = image.shape[:2]

    # Calculate dashboard scale
    scale = width / 900

    # Dashboard dimensions
    panel_x = int(20 * scale)
    panel_y = int(20 * scale)
    panel_width = int(width * 0.55)
    panel_height = int(420 * scale)

    # Create dashboard background
    overlay = image.copy()

    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (25, 25, 25),
        -1
    )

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

    # Detected gesture
    gesture = analysis["gesture"]

    cv2.putText(
        image,
        f"GESTURE: {gesture}",
        (panel_x + int(20 * scale), panel_y + int(115 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0 * scale,
        (0, 255, 255),
        max(2, int(3 * scale))
    )

    # Open finger count
    finger_count = analysis["finger_count"]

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

    # Individual finger statuses
    fingers = analysis["fingers"]

    for i, status in enumerate(fingers):

        y_position = panel_y + int((235 + i * 35) * scale)

        if status == 1:
            status_text = "OPEN"
            status_color = (0, 255, 0)
        else:
            status_text = "CLOSED"
            status_color = (0, 0, 255)

        # Finger name
        cv2.putText(
            image,
            FINGER_NAMES[i],
            (panel_x + int(20 * scale), y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75 * scale,
            (255, 255, 255),
            max(1, int(2 * scale))
        )

        # Finger status
        cv2.putText(
            image,
            status_text,
            (panel_x + int(220 * scale), y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75 * scale,
            status_color,
            max(1, int(2 * scale))
        )

    return image
