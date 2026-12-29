
import cv2
from test_rotations import rotate_image, IMAGE_PATH, ROTATION_ANGLES

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise SystemExit("Image not found!")

for angle in ROTATION_ANGLES:

    rotated = rotate_image(image, angle)

    # Resize for easier viewing
    height, width = rotated.shape[:2]
    scale = min(800 / width, 600 / height, 1)

    preview = cv2.resize(
        rotated,
        (int(width * scale), int(height * scale))
    )

    cv2.imshow(f"Rotation: {angle} degrees", preview)

    print(f"Showing rotation: {angle} degrees")
    print("Press any key to view the next image.")

    cv2.waitKey(0)

cv2.destroyAllWindows()
