"""
CSCI218 — Real-Time Facial Expression Recognition Demo
=======================================================
Uses the trained ResNet-18 model with a webcam feed.

Requirements:
    pip install torch torchvision opencv-python

Usage:
    python webcam_demo.py

Controls:
    Q / ESC  — Quit
    M        — Cycle model (ResNet-18 → CNN → MLP)
    S        — Screenshot (saves to current directory)
"""

import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
import numpy as np
import time
import os
import sys

# ─── Configuration ───────────────────────────────────────────
MODEL_DIR   = "models"          # folder containing the .pth files
IMAGE_SIZE  = 128
NUM_CLASSES = 8
CLASS_NAMES = ['Anger', 'Contempt', 'Disgust', 'Fear',
               'Happy', 'Neutral', 'Sad', 'Surprise']

# Emotion → colour (BGR for OpenCV)
EMOTION_COLORS = {
    'Anger':    (0, 0, 220),
    'Contempt': (180, 105, 50),
    'Disgust':  (0, 140, 0),
    'Fear':     (200, 0, 200),
    'Happy':    (0, 200, 255),
    'Neutral':  (200, 200, 200),
    'Sad':      (220, 150, 0),
    'Surprise': (0, 220, 220),
}

# Confidence colour thresholds
HIGH_CONF   = 0.60
MEDIUM_CONF = 0.35


# ─── Model Definitions (must match training code) ───────────
class MLP(nn.Module):
    def __init__(self, input_size=128, num_classes=8):
        super().__init__()
        self.input_dim = input_size * input_size * 3
        self.flatten = nn.Flatten()
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.net(self.flatten(x))


class CNN(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.conv1 = self._block(3, 32)
        self.conv2 = self._block(32, 64)
        self.conv3 = self._block(64, 128)
        self.conv4 = self._block(128, 256)
        self.pool  = nn.AdaptiveAvgPool2d(1)
        self.fc    = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def _block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

    def forward(self, x):
        x = self.conv1(x); x = self.conv2(x)
        x = self.conv3(x); x = self.conv4(x)
        return self.fc(self.pool(x))


class ResNet18FER(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


# ─── Helpers ─────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Haar cascade for face detection (ships with OpenCV)
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


def load_model(name):
    """Load a trained model from disk."""
    if name == 'ResNet-18':
        model = ResNet18FER(NUM_CLASSES)
        path  = os.path.join(MODEL_DIR, 'ResNet18_best.pth')
    elif name == 'CNN':
        model = CNN(NUM_CLASSES)
        path  = os.path.join(MODEL_DIR, 'CNN_best.pth')
    elif name == 'MLP':
        model = MLP(IMAGE_SIZE, NUM_CLASSES)
        path  = os.path.join(MODEL_DIR, 'MLP_best.pth')
    else:
        raise ValueError(f"Unknown model: {name}")

    if not os.path.exists(path):
        print(f"[!] Model file not found: {path}")
        return None

    state_dict = torch.load(path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE).eval()
    print(f"[✓] Loaded {name} from {path}")
    return model


def predict_emotion(model, face_bgr):
    """Run inference on a single BGR face crop. Returns (class_name, confidence, all_probs)."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    tensor   = TRANSFORM(face_rgb).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    idx  = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx]), probs


def draw_bar_chart(frame, probs, x, y, w):
    """Draw a small horizontal bar chart of class probabilities."""
    bar_h     = 14
    chart_h   = bar_h * NUM_CLASSES + 4
    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + chart_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    for i, (cls, prob) in enumerate(zip(CLASS_NAMES, probs)):
        py     = y + 2 + i * bar_h
        bar_w  = int(prob * (w - 70))
        colour = EMOTION_COLORS.get(cls, (200, 200, 200))
        # Label
        cv2.putText(frame, f"{cls[:3]}", (x + 2, py + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        # Bar
        cv2.rectangle(frame, (x + 35, py + 2), (x + 35 + bar_w, py + bar_h - 2),
                      colour, -1)
        # Percentage
        cv2.putText(frame, f"{prob*100:.0f}%", (x + 38 + bar_w, py + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)


def draw_confidence_indicator(frame, conf):
    """Draw a small coloured dot indicating confidence level."""
    if conf >= HIGH_CONF:
        colour, label = (0, 200, 0), "HIGH"
    elif conf >= MEDIUM_CONF:
        colour, label = (0, 200, 255), "MED"
    else:
        colour, label = (0, 0, 200), "LOW"
    return colour, label


# ─── Main Loop ───────────────────────────────────────────────
def main():
    model_names  = ['ResNet-18', 'CNN', 'MLP']
    model_idx    = 0
    models_cache = {}

    # Pre-load first model
    print(f"\nLoading {model_names[model_idx]}...")
    models_cache[model_names[0]] = load_model(model_names[0])

    if models_cache[model_names[0]] is None:
        print("Cannot load model. Exiting.")
        sys.exit(1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Cannot open webcam. Exiting.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\n╔══════════════════════════════════════════╗")
    print("║   CSCI218 — Real-Time FER Demo           ║")
    print("║   Q/ESC = Quit  |  M = Switch Model      ║")
    print("║   S = Screenshot                          ║")
    print("╚══════════════════════════════════════════╝\n")

    fps_smoothed = 0.0
    screenshot_count = 0

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        current_model_name = model_names[model_idx]
        current_model      = models_cache.get(current_model_name)

        # Detect faces
        faces = FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )

        for (fx, fy, fw, fh) in faces:
            # Add some padding around the face
            pad = int(0.15 * fw)
            x1  = max(0, fx - pad)
            y1  = max(0, fy - pad)
            x2  = min(frame.shape[1], fx + fw + pad)
            y2  = min(frame.shape[0], fy + fh + pad)

            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            # Predict
            emotion, confidence, probs = predict_emotion(current_model, face_crop)
            colour = EMOTION_COLORS.get(emotion, (200, 200, 200))
            conf_colour, conf_label = draw_confidence_indicator(display, confidence)

            # Draw bounding box
            cv2.rectangle(display, (fx, fy), (fx + fw, fy + fh), colour, 2)

            # Label background
            label_text = f"{emotion} ({confidence*100:.1f}%)"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(display, (fx, fy - th - 12), (fx + tw + 8, fy), colour, -1)
            cv2.putText(display, label_text, (fx + 4, fy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Confidence dot
            cv2.circle(display, (fx + tw + 16, fy - th // 2 - 4), 6, conf_colour, -1)

            # Probability bar chart below face
            chart_y = fy + fh + 8
            if chart_y + 120 < display.shape[0]:
                draw_bar_chart(display, probs, fx, chart_y, max(fw, 180))

        # HUD — top-left info panel
        overlay = display.copy()
        cv2.rectangle(overlay, (8, 8), (320, 80), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)

        cv2.putText(display, f"Model: {current_model_name}", (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
        cv2.putText(display, f"FPS: {fps_smoothed:.1f}  |  Faces: {len(faces)}", (16, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(display, "Q=Quit  M=Model  S=Screenshot", (16, 74),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

        cv2.imshow("CSCI218 - Facial Expression Recognition", display)

        # FPS
        dt = time.time() - t0
        fps_smoothed = 0.9 * fps_smoothed + 0.1 * (1.0 / max(dt, 1e-6))

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):         # Q or ESC
            break
        elif key == ord('m'):              # Cycle model
            model_idx = (model_idx + 1) % len(model_names)
            next_name = model_names[model_idx]
            if next_name not in models_cache:
                print(f"\nLoading {next_name}...")
                models_cache[next_name] = load_model(next_name)
            print(f"→ Switched to {next_name}")
        elif key == ord('s'):              # Screenshot
            fname = f"fer_screenshot_{screenshot_count:03d}.png"
            cv2.imwrite(fname, display)
            screenshot_count += 1
            print(f"[📸] Saved {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print("\nDemo ended.")


if __name__ == '__main__':
    main()
