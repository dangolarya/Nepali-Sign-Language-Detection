
import cv2
import os
import time

# ---------------- CONFIGURATION ----------------

DATASET_PATH = "dataset"
IMG_SIZE = 128
NUM_CLASSES = 36

CAPTURE_INTERVAL = 0.5
MAX_IMAGES_PER_CLASS = 500

BOX_SIZE = 300

# ------------------------------------------------

# Create dataset folders
os.makedirs(DATASET_PATH, exist_ok=True)

for class_id in range(NUM_CLASSES):
    os.makedirs(
        os.path.join(DATASET_PATH, str(class_id)),
        exist_ok=True
    )

# Initialize image counters
image_counts = {}

for class_id in range(NUM_CLASSES):
    folder = os.path.join(DATASET_PATH, str(class_id))

    image_counts[class_id] = len([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

print("Dataset folders created successfully!")

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Cannot access webcam.")
    exit()

current_class = None
collecting = False
last_capture_time = 0

print("""
Controls:
0-9       : Select classes 0-9
A-Z       : Select classes 10-35
SPACE     : Start / Pause collection
ESC       : Quit
""")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    height, width = frame.shape[:2]

    # Calculate fixed centered square box
    x1 = (width - BOX_SIZE) // 2
    y1 = (height - BOX_SIZE) // 2

    x2 = x1 + BOX_SIZE
    y2 = y1 + BOX_SIZE

    # Crop only the region inside the box
    roi = frame[y1:y2, x1:x2]

    # Display rectangle on webcam
    color = (0, 255, 0) if collecting else (255, 255, 0)

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    # Display instructions
    cv2.putText(
        frame,
        "Place your hand inside the box",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    if current_class is not None:

        cv2.putText(
            frame,
            f"Class: {current_class}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Images: {image_counts[current_class]}/{MAX_IMAGES_PER_CLASS}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

    status = "COLLECTING" if collecting else "PAUSED"

    cv2.putText(
        frame,
        status,
        (20, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    # Capture images
    if collecting and current_class is not None:

        if image_counts[current_class] >= MAX_IMAGES_PER_CLASS:
            collecting = False
            print(f"Class {current_class} completed!")
        else:

            current_time = time.time()

            if current_time - last_capture_time >= CAPTURE_INTERVAL:

                # Resize cropped hand region
                resized = cv2.resize(
                    roi,
                    (IMG_SIZE, IMG_SIZE)
                )

                # Save image
                filename = os.path.join(
                    DATASET_PATH,
                    str(current_class),
                    f"{image_counts[current_class]}.jpg"
                )

                cv2.imwrite(filename, resized)

                image_counts[current_class] += 1
                last_capture_time = current_time

                if image_counts[current_class] >= MAX_IMAGES_PER_CLASS:
                    collecting = False
                    print(f"Class {current_class} completed!")

    # Display webcam
    cv2.imshow("Nepali Sign Language Dataset Collection", frame)

    # Display cropped region preview
    preview = cv2.resize(roi, (256, 256))
    cv2.imshow("ROI Preview", preview)

    key = cv2.waitKey(1) & 0xFF

    # Select classes 0-9
    if ord('0') <= key <= ord('9'):
        current_class = key - ord('0')
        collecting = False

    # Select classes A-Z (10-35)
    elif ord('a') <= key <= ord('z'):
        current_class = key - ord('a') + 10
        collecting = False

    elif ord('A') <= key <= ord('Z'):
        current_class = key - ord('A') + 10
        collecting = False

    # Start / Pause collection
    elif key == ord(' '):

        if current_class is None:
            print("Please select a class first.")

        elif image_counts[current_class] >= MAX_IMAGES_PER_CLASS:
            print("This class already has 500 images.")

        else:
            collecting = not collecting
            last_capture_time = time.time()

    # Quit
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()

print("\nDataset collection stopped.")
