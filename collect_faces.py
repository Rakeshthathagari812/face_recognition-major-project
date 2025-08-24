import cv2
import os

def collect_images(name, role):
    save_path = f"dataset/{role}/{name}"
    os.makedirs(save_path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0

    print("[INFO] Press 's' to save image | Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Face Capture", frame)

        key = cv2.waitKey(1)

        if key == ord('s'):
            img_name = f"{count+1}.jpg"
            cv2.imwrite(os.path.join(save_path, img_name), frame)
            print(f"[INFO] Saved {img_name}")
            count += 1

        elif key == ord('q') or count >= 5:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Collection complete.")

# Example usage
name = input("Enter person's name (e.g., Dr_Sharma): ")
role = input("Enter role (faculty/students/staff): ")
collect_images(name, role)
