import cv2

# Load image
image = cv2.imread("sample.jpeg")

if image is None:
    print("Image not found!")
    exit()

# Apply Gaussian Blur
blurred = cv2.GaussianBlur(image, (15, 15), 0)
# blurred = cv2.GaussianBlur(image, (5, 5), 0)
# blurred = cv2.GaussianBlur(image, (35, 35), 0)

# Display original image
cv2.imshow("Original Image", image)

# Display blurred image
cv2.imshow("Blurred Image", blurred)

cv2.waitKey(0)
cv2.destroyAllWindows()