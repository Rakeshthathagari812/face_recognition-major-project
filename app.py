from flask import Flask, render_template, Response, jsonify
import cv2
import face_recognition
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)

# Load people info from CSV
people_df = pd.read_csv("people_info.csv")

# Load face encodings
with open("face_encodings.pkl", "rb") as f:
    data = pickle.load(f)

known_face_encodings = data["encodings"]
known_face_names = data["names"]

# Global variable for latest recognized person
current_name = "Unknown"


def get_person_info(name):
    """Return person info from CSV"""
    person = people_df[people_df['Name'].str.lower() == name.lower()]
    if not person.empty:
        return {
            "Name": person.iloc[0]['Name'],
            "Role": person.iloc[0]['Role'],
            "Age": int(person.iloc[0]['Age']),
            "Gender": person.iloc[0]['Gender'],
            "Department": person.iloc[0]['Department'],
            "Qualification": person.iloc[0]['Qualification'],
            "Experience": str(person.iloc[0]['Experience']),
            "Email": person.iloc[0]['Email']
        }
    else:
        return {"Name": name, "Details": "N/A"}


def gen_frames():
    """Generate frames continuously for video stream"""
    global current_name
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # DSHOW avoids MSMF stuttering

    frame_count = 0

    while True:
        success, frame = camera.read()
        if not success:
            continue   # skip failed frame, don’t break loop

        # Resize for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        frame_count += 1
        # Run face recognition only every 5th frame
        if frame_count % 5 == 0:
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            current_name = "Unknown"

            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

                name = "Unknown"
                if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = known_face_names[best_match_index]

                current_name = name

                # Scale back up face locations since we resized frame
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4

                # Draw bounding box + name
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, name, (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Encode as JPEG with reduced quality (lighter streaming)
        ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    camera.release()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/get_info')
def get_info():
    """Return info of latest recognized person"""
    return jsonify(get_person_info(current_name))


if __name__ == '__main__':
    # threaded=True helps multiple requests (video + info API) run in parallel
    app.run(debug=True, threaded=True)
