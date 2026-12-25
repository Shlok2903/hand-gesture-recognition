import cv2

# Load an image
image = cv2.imread("sample.jpeg")

# Check whether image loaded
if image is None:
    print("Image not found!")
    exit()

# Display image
cv2.imshow("My First Image", image)

# Print image dimensions
print("Image dimensions:", image.shape)

# Get pixel value at a particular location
pixel = image[100, 100]

print("Pixel value:", pixel)

# Get individual color values
blue = pixel[0]
green = pixel[1]
red = pixel[2]

print("Blue:", blue)
print("Green:", green)
print("Red:", red)

# Convert original image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply binary thresholding
_, threshold_image = cv2.threshold(
    gray_image,
    127,
    255,
    cv2.THRESH_BINARY
)

# Display threshold image
cv2.imshow("Threshold Image", threshold_image)

# Print dimensions
print("Threshold dimensions:", threshold_image.shape)

# Display grayscale image
cv2.imshow("Grayscale Image", gray_image)

blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)

edges = cv2.Canny(blurred, 100, 200)

cv2.imshow("Blurred Image", blurred)
cv2.imshow("Edge Detection", edges)

# Detect edges
edges = cv2.Canny(gray_image, 100, 200)

# Display edges
cv2.imshow("Edge Detection", edges)

# Print grayscale dimensions
# print("Grayscale dimensions:", gray_image.shape)

# Resize image to 300 x 200
# resized_image = cv2.resize(image, (300, 200))

# cv2.imshow("Resized Image", resized_image)

# print("Resized dimensions:", resized_image.shape)

# Crop image
# cropped_image = image[50:250, 100:400]

# cv2.imshow("Cropped Image", cropped_image)

# print("Cropped dimensions:", cropped_image.shape)

cv2.waitKey(0)
cv2.destroyAllWindows()