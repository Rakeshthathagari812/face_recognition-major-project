import face_recognition
import os
import pickle

DATASET_DIR = "dataset"

known_encodings = []
known_names = []

for role_folder in os.listdir(DATASET_DIR):
    role_path = os.path.join(DATASET_DIR, role_folder)
    if not os.path.isdir(role_path):
        continue

    for person_name in os.listdir(role_path):
        person_folder = os.path.join(role_path, person_name)
        
        for image_name in os.listdir(person_folder):
            image_path = os.path.join(person_folder, image_name)
            print(f"[INFO] Processing {image_path}")

            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)

            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(person_name)
            else:
                print(f"[WARNING] No face found in {image_path}")

# Save encodings
# Save encodings
data = {"encodings": known_encodings, "names": known_names}

with open("face_encodings.pkl", "wb") as f:
    pickle.dump(data, f)
    
print("[INFO] Face encodings saved to face_encodings.pkl")
