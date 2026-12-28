import cv2

image = cv2.imread("sample.jpeg")

if image is None:
    print("Image not found!")
    exit()

# Create a black canvas
canvas = image.copy()
canvas[:] = (0, 0, 0)

# Draw white rectangle and circle
cv2.rectangle(
    canvas, (100, 50), (300, 250),
    (255, 255, 255), -1
)

cv2.circle(
    canvas, (400, 200), 75,
    (255, 255, 255), -1
)

# Convert to grayscale
gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

# Find contours
contours, hierarchy = cv2.findContours(
    gray,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

for contour in contours:

    # Calculate moments
    moments = cv2.moments(contour)

    # Calculate centroid
    if moments["m00"] != 0:

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        # Draw centroid
        cv2.circle(
            canvas,
            (cx, cy),
            5,
            (0, 0, 255),
            -1
        )

        print("Centroid:", cx, cy)

cv2.imshow("Centroid Detection", canvas)

cv2.waitKey(0)
cv2.destroyAllWindows()