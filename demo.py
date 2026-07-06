import cv2
import numpy as np

# Open the default camera
cap = cv2.VideoCapture(0)

while True:
    # Read a frame from the camera
    ret, frame = cap.read()

    if not ret:
        break

    # Convert the frame to BGR if needed
    # For example, if the frame was in RGB format (unusual for OpenCV capture), you would do:
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # To demonstrate, let's assume you have a grayscale image and you want to convert it to BGR:
    if len(frame.shape) == 2 or frame.shape[2] == 1:  # Check if it's a grayscale image
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    # Display the frame (optional)
    cv2.imshow('Frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the capture and close any OpenCV windows
cap.release()
cv2.destroyAllWindows()
