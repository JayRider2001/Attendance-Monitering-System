import uuid ## random id generator
from settings import *
visitor_id = uuid.uuid1()

# Open the default camera
cap = cv2.VideoCapture(0)

while True:
    # Read a frame from the camera
    ret, frame = cap.read()

    if not ret:
        break

    # Convert the frame to BGR for face recognition
    image_array = frame.copy()
    image_array_copy = image_array

    # Validating Image
    # Detect faces in the loaded image
    max_faces = 0
    rois = []  # region of interests (arrays of face areas)

    # To get location of Face from Image
    face_locations = face_recognition.face_locations(image_array)
    # To encode Image to numeric format
    encodesCurFrame = face_recognition.face_encodings(image_array, face_locations)

    # Generating Rectangle Red box over the Image
    for idx, (top, right, bottom, left) in enumerate(face_locations):
        # Save face's Region of Interest
        rois.append(image_array[top:bottom, left:right].copy())

        # Draw a box around the face and label it
        cv2.rectangle(image_array, (left, top), (right, bottom), COLOR_DARK, 2)
        cv2.rectangle(image_array, (left, bottom + 35), (right, bottom), COLOR_DARK, cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(image_array, f"#{idx}", (left + 5, bottom + 25), font, .55, COLOR_WHITE, 1)

    # Number of Faces identified
    max_faces = len(face_locations)

    if max_faces > 0:
        # select selected faces in the picture
        face_idxs = range(max_faces)

        # Filtering for similarity beyond threshold
        similarity_threshold = 0.5  # check for similarity confidence greater than this threshold

        dataframe_new = pd.DataFrame()

        # Iterating faces one by one
        for face_idx in face_idxs:
            # Getting Region of Interest for that Face
            roi = rois[face_idx]

            # initial database for known faces
            database_data = initialize_data()

            # Getting Available information from Database
            face_encodings = list(database_data[COLS_ENCODE])
            dataframe = database_data[[COLS_INFO]]

            # Comparing ROI to the faces available in database and finding distances and similarities
            faces = face_recognition.face_encodings(roi)

            if len(faces) < 1:
                print(f'Please Try Again for face#{face_idx}!')
            else:
                face_to_compare = faces[0]
                # Comparing Face with available information from database
                dataframe['distance'] = face_recognition.face_distance(face_encodings, face_to_compare)
                dataframe['distance'] = dataframe['distance'].astype(float)

                dataframe['similarity'] = dataframe.distance.apply(
                    lambda distance: f"{face_distance_to_conf(distance):0.2f}")
                dataframe['similarity'] = dataframe['similarity'].astype(float)

                dataframe_new = dataframe.drop_duplicates(keep='first')
                dataframe_new.reset_index(drop=True, inplace=True)
                dataframe_new.sort_values(by="similarity", ascending=True)

                dataframe_new = dataframe_new[dataframe_new['similarity'] > similarity_threshold].head(1)
                dataframe_new.reset_index(drop=True, inplace=True)

                if dataframe_new.shape[0] > 0:
                    (top, right, bottom, left) = (face_locations[face_idx])

                    # Save Face Region of Interest information to the list
                    rois.append(image_array_copy[top:bottom, left:right].copy())

                    # Draw a Rectangle Red box around the face and label it
                    cv2.rectangle(image_array_copy, (left, top), (right, bottom), (0, 0, 255), 2)
                    cv2.rectangle(image_array_copy, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)

                    # Getting Name of Visitor
                    name_visitor = dataframe_new.loc[0, 'Name']
                    attendance(visitor_id, name_visitor)
                    cv2.putText(image_array_copy, name_visitor, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)
                else:
                    print(f'No Match Found for the given Similarity Threshold! for face#{face_idx}')
                    print('Please Update the database for a new person or click again!')
                    attendance(visitor_id, 'Unknown')

        cv2.imshow('Video', image_array_copy)
    else:
        print('No human face detected.')

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera
cap.release()
cv2.destroyAllWindows()