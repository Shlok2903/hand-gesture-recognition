import cv2

# Create a black image
image = cv2.imread("sample.jpeg")

# Create a blank black canvas
canvas = image.copy()
canvas[:] = (0, 0, 0)

# Draw white shapes
cv2.rectangle(canvas, (50, 50), (200, 200), (255, 255, 255), -1)
cv2.circle(canvas, (350, 125), 75, (255, 255, 255), -1)

# Convert to grayscale
gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

# Find contours
contours, hierarchy = cv2.findContours(
    gray,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

print("Total contours:", len(contours))

# Draw bounding boxes
for contour in contours:

    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    x, y, w, h = cv2.boundingRect(contour)

    cv2.rectangle(
        canvas,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    print("Area:", area)
    print("Perimeter:", perimeter)
    print("Bounding box:", x, y, w, h)

cv2.imshow("Contour Shapes", canvas)

cv2.waitKey(0)
cv2.destroyAllWindows()