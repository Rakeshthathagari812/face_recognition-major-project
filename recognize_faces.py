import face_recognition
import cv2
import pickle
import csv
import os

# Load face encodings
with open("face_encodings.pkl", "rb") as f:
    data = pickle.load(f)

# Load people info from CSV
people_info = {}
with open("people_info.csv", "r", newline='') as csvfile:
    reader = csv.DictReader(csvfile)
    for row in reader:
        name = row["Name"]
        people_info[name] = row  # Store entire row by name

# Start webcam
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces and encodings
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(data["encodings"], face_encoding)
        name = "Unknown"
        person_info = None

        if True in matches:
            match_index = matches.index(True)
            name = data["names"][match_index]
            person_info = people_info.get(name)

        # Scale face location back to original frame size
        top, right, bottom, left = [v * 4 for v in face_location]

        # Draw a box and label
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        info_text = name if not person_info else f"{person_info['Name']} | {person_info['Role']} | {person_info['Department']}"


        cv2.putText(frame, info_text, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow('Face Info System', frame)

    # Break on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
