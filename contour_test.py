import cv2

image = cv2.imread("sample.jpeg")

if image is None:
    print("Image not found!")
    exit()

# Convert to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply binary thresholding
_, threshold_image = cv2.threshold(
    gray_image, 80, 255, cv2.THRESH_BINARY
)

# Find contours
contours, hierarchy = cv2.findContours(
    threshold_image,
    cv2.RETR_TREE,
    cv2.CHAIN_APPROX_SIMPLE
)

print("Total contours detected:", len(contours))

# Draw contours on original image
contour_image = image.copy()

cv2.drawContours(
    contour_image,
    contours,
    -1,
    (0, 255, 0),
    2
)

cv2.imshow("Original Image", image)
cv2.imshow("Threshold Image", threshold_image)
cv2.imshow("Detected Contours", contour_image)

cv2.waitKey(0)
cv2.destroyAllWindows()