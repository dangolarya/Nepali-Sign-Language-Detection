
import cv2
import numpy as np
import tensorflow as tf
from collections import deque
from PIL import Image, ImageDraw, ImageFont

# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

MODEL_PATH = r"C:\nsl\final_nsl_cnn.keras"

model = tf.keras.models.load_model(MODEL_PATH)

print("NSL model loaded successfully!")

# ==========================================
# 2. NEPALI CHARACTER MAPPING
# ==========================================

nepali_map = {
    0: 'क', 1: 'ख', 2: 'ग', 3: 'घ', 4: 'ङ',
    5: 'च', 6: 'छ', 7: 'ज', 8: 'झ', 9: 'ञ',
    10: 'ट', 11: 'ठ', 12: 'ड', 13: 'ढ', 14: 'ण',
    15: 'त', 16: 'थ', 17: 'द', 18: 'ध', 19: 'न',
    20: 'प', 21: 'फ', 22: 'ब', 23: 'भ', 24: 'म',
    25: 'य', 26: 'र', 27: 'ल', 28: 'व', 29: 'श',
    30: 'ष', 31: 'स', 32: 'ह', 33: 'क्ष', 34: 'त्र',
    35: 'ज्ञ'
}

# ==========================================
# 3. CAMERA SETTINGS
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check your camera.")

# ==========================================
# 4. DETECTION SETTINGS
# ==========================================

IMG_SIZE = 128

# Small square hand-positioning box
BOX_SIZE = 300

# Minimum confidence required
CONFIDENCE_THRESHOLD = 0.70

# Smooth predictions over multiple frames
prediction_history = deque(maxlen=7)

# Recognized text
recognized_text = ""

# ==========================================
# 5. LOAD DEVANAGARI FONT
# ==========================================

FONT_PATH = r"C:\Windows\Fonts\Nirmala.ttc"

try:
    nepali_font = ImageFont.truetype(FONT_PATH, 35)
    text_font = ImageFont.truetype(FONT_PATH, 28)
except OSError:
    nepali_font = ImageFont.load_default()
    text_font = ImageFont.load_default()
    print("Warning: Nirmala font not found.")

# ==========================================
# 6. FUNCTION TO DISPLAY NEPALI TEXT
# ==========================================

def draw_nepali_text(frame, text, position, font, color=(255, 255, 255)):

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    pil_image = Image.fromarray(rgb_frame)

    draw = ImageDraw.Draw(pil_image)

    draw.text(position, text, font=font, fill=color)

    frame = cv2.cvtColor(
        np.array(pil_image),
        cv2.COLOR_RGB2BGR
    )

    return frame


# ==========================================
# 7. REAL-TIME DETECTION LOOP
# ==========================================

print("\nReal-time NSL detection started!")
print("SPACE = Add predicted character to text")
print("BACKSPACE = Delete last character")
print("C = Clear text")
print("Q = Quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Unable to read webcam frame.")
        break

    # Mirror webcam like a selfie camera
    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # ======================================
    # 8. CREATE CENTERED DETECTION BOX
    # ======================================

    x1 = (width - BOX_SIZE) // 2
    y1 = (height - BOX_SIZE) // 2

    x2 = x1 + BOX_SIZE
    y2 = y1 + BOX_SIZE

    # Draw detection rectangle
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # Extract hand region
    roi = frame[y1:y2, x1:x2]

    # ======================================
    # 9. PREPROCESS IMAGE
    # ======================================

    # Convert BGR to RGB
    roi_rgb = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2RGB
    )

    # Resize to model input dimensions
    resized = cv2.resize(
        roi_rgb,
        (IMG_SIZE, IMG_SIZE)
    )

    # Normalize pixel values
    normalized = resized.astype("float32") / 255.0

    # Add batch dimension
    input_image = np.expand_dims(
        normalized,
        axis=0
    )

    # ======================================
    # 10. PREDICT CHARACTER
    # ======================================

    probabilities = model.predict(
        input_image,
        verbose=0
    )[0]

    # Smooth predictions across recent frames
    prediction_history.append(probabilities)

    average_probabilities = np.mean(
        prediction_history,
        axis=0
    )

    predicted_index = np.argmax(
        average_probabilities
    )

    confidence = average_probabilities[predicted_index]

    # ======================================
    # 11. DISPLAY PREDICTION
    # ======================================

    if confidence >= CONFIDENCE_THRESHOLD:

        predicted_character = nepali_map[predicted_index]

        frame = draw_nepali_text(
            frame,
            f"Predicted: {predicted_character}",
            (20, 30),
            nepali_font
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence * 100:.2f}%",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        predicted_character = None

        cv2.putText(
            frame,
            "Show a hand sign inside the box",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    # ======================================
    # 12. DISPLAY RECOGNIZED TEXT
    # ======================================

    cv2.putText(
        frame,
        "Recognized Text:",
        (20, height - 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    frame = draw_nepali_text(
        frame,
        recognized_text,
        (20, height - 65),
        text_font
    )

    # ======================================
    # 13. SHOW WEBCAM WINDOW
    # ======================================

    cv2.imshow(
        "Nepali Sign Language Detection",
        frame
    )

    # ======================================
    # 14. KEYBOARD CONTROLS
    # ======================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):

        break

    elif key == ord('c'):

        recognized_text = ""

    elif key == 8:  # Backspace

        recognized_text = recognized_text[:-1]

    elif key == 32:  # Space

        if predicted_character is not None:

            recognized_text += predicted_character

            print(
                "Recognized:",
                predicted_character
            )


# ==========================================
# 15. RELEASE CAMERA
# ==========================================

cap.release()

cv2.destroyAllWindows()

print("\nDetection stopped.")
print("Final recognized text:", recognized_text)
