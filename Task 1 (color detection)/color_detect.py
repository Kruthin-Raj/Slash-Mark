import cv2
import numpy as np
import argparse

# -----------------------------
# Argument Parser
# -----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True, help="Path to image")
args = parser.parse_args()

# -----------------------------
# Load Image
# -----------------------------
image = cv2.imread(args.image)

if image is None:
    print("Error: Image not found!")
    exit()

# Resize image for better viewing
image = cv2.resize(image, (700, 500))

# Convert to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# -----------------------------
# Empty callback function
# -----------------------------
def nothing(x):
    pass

# -----------------------------
# Create Window
# -----------------------------
cv2.namedWindow("Trackbars")

# -----------------------------
# Create Trackbars
# -----------------------------
cv2.createTrackbar("LH", "Trackbars", 0, 179, nothing)
cv2.createTrackbar("LS", "Trackbars", 0, 255, nothing)
cv2.createTrackbar("LV", "Trackbars", 0, 255, nothing)

cv2.createTrackbar("UH", "Trackbars", 179, 179, nothing)
cv2.createTrackbar("US", "Trackbars", 255, 255, nothing)
cv2.createTrackbar("UV", "Trackbars", 255, 255, nothing)

# -----------------------------
# Main Loop
# -----------------------------
while True:

    # Get trackbar positions
    lh = cv2.getTrackbarPos("LH", "Trackbars")
    ls = cv2.getTrackbarPos("LS", "Trackbars")
    lv = cv2.getTrackbarPos("LV", "Trackbars")

    uh = cv2.getTrackbarPos("UH", "Trackbars")
    us = cv2.getTrackbarPos("US", "Trackbars")
    uv = cv2.getTrackbarPos("UV", "Trackbars")

    # Lower and Upper HSV bounds
    lower = np.array([lh, ls, lv])
    upper = np.array([uh, us, uv])

    # Create Mask
    mask = cv2.inRange(hsv, lower, upper)

    # Bitwise AND operation
    result = cv2.bitwise_and(image, image, mask=mask)

    # Display
    cv2.imshow("Original", image)
    cv2.imshow("Mask", mask)
    cv2.imshow("Detected Color", result)

    # Exit on ESC
    key = cv2.waitKey(1)

    if key == 27:
        break

cv2.destroyAllWindows()