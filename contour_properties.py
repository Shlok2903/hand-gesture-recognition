import cv2

image = cv2.imread("sample.jpeg")

if image is None:
    print("Image not found!")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

_, threshold = cv2.threshold(
    gray, 80, 255, cv2.THRESH_BINARY
)

contours, hierarchy = cv2.findContours(
    threshold,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result = image.copy()

for contour in contours:

    # Calculate area
    area = cv2.contourArea(contour)

    # Ignore very small contours
    if area < 1000:
        continue

    # Calculate perimeter
    perimeter = cv2.arcLength(contour, True)

    # Calculate bounding rectangle
    x, y, w, h = cv2.boundingRect(contour)

    # Draw rectangle
    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    # Display area
    cv2.putText(
        result,
        f"Area: {int(area)}",
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        2
    )

    print("Area:", area)
    print("Perimeter:", perimeter)
    print("Bounding Box:", x, y, w, h)
    print("-------------------")

cv2.imshow("Contour Properties", result)

cv2.waitKey(0)
cv2.destroyAllWindows()