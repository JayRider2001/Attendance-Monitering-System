import cv2
import face_recognition
import numpy as np
import pandas as pd

# Load the visitors database
visitors_db = pd.read_csv('visitors_db.csv')

def convert_to_float(x):
    try:
        return float(x)
    except ValueError:
        return 0.0

known_face_encodings = []
known_face_names = []

for _, row in visitors_db.iterrows():
    name = row['Name']
    encoding = row[1:].apply(convert_to_float).values.tobytes()
    if np.frombuffer(encoding, dtype=np.float64).any():
        known_face_encodings.append(np.frombuffer(encoding, dtype=np.float64))
        known_face_names.append(name)

# Initialize the video capture
video_capture = cv2.VideoCapture(0)  # Use 0 for the default webcam

while True:
    # Capture frame-by-frame
    ret, frame = video_capture.read()

    # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
    rgb_frame = frame[:, :, ::-1]

    face_locations = face_recognition.face_locations(rgb_frame)

    # Detect facial landmarks for each face
    face_landmarks = [face_recognition.face_landmarks(rgb_frame, face_location) for face_location in face_locations]

    # Compute face encodings using the facial landmarks
    face_encodings = [face_recognition.compute_face_descriptor(rgb_frame, face_landmarks[i]) for i in range(len(face_landmarks))]

    # Loop through each face in this frame
    for face_encoding, face_location in zip(face_encodings, face_locations):
        # Compare the face encoding with the known face encodings
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        # If a match was found, use the known face name
        if True in matches:
            matched_idxs = [i for (i, b) in enumerate(matches) if b]
            counts = {}

            for i in matched_idxs:
                name = known_face_names[i]
                counts[name] = counts.get(name, 0) + 1

            name = max(counts, key=counts.get)

        # Draw a rectangle around the face and display the name
        top, right, bottom, left = face_location
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)

    # Display the resulting image
    cv2.imshow('Video', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the capture
video_capture.release()
cv2.destroyAllWindows()