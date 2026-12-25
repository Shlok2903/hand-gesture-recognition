import cv2

# Load image
image = cv2.imread("sample.jpeg")

if image is None:
    print("Image not found!")
    exit()

# 1. Draw a rectangle
cv2.rectangle(
    image,
    (50, 50),
    (300, 250),
    (0, 0, 255),
    3
)

# 2. Draw a circle
cv2.circle(
    image,
    (180, 150),
    80,
    (255, 0, 0),
    -1
)

# 3. Draw a line
cv2.line(
    image,
    (0, 300),
    (500, 300),
    (0, 0, 255),
    3
)

# 4. Add text
cv2.putText(
    image,
    "My First AI Project",
    (50, 340),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 255, 255),
    2
)

# Display image
cv2.imshow("OpenCV Drawing", image)

cv2.waitKey(0)
cv2.destroyAllWindows()