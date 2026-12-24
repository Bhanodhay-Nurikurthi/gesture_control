# gesture_control
A Python-based hands-free presentation controller that uses your webcam and MediaPipe hand tracking to navigate slides with real-time hand gestures.
# 🖐️ Gesture Control — Hands-Free Presentation Controller

A Python-based hands-free presentation controller that uses your webcam and **MediaPipe** hand tracking to navigate slides with real-time hand gestures.

---

## ✨ Features

* **Real-Time Hand Tracking:** Uses your laptop webcam and MediaPipe for fast, low-latency gesture detection.
* **Hands-Free Slide Navigation:** Control presentations (PowerPoint, Google Slides, PDFs) without touching your keyboard or mouse.
* **One-Click Launch:** Includes a Windows batch launcher (`Start_GestureControl.bat`) for quick startup.
* **Customizable Settings:** Easily adjust sensitivity, cooldowns, or gesture mappings via `config.json`.

---

## 📂 Project Structure

```text
gesture_control/
├── gesture_control.py        # Main Python script for webcam & gesture tracking
├── config.json               # Configuration file for settings & gesture options
├── Start_GestureControl.bat  # Windows one-click launcher
├── requirements.txt          # Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack

* **Language:** Python
* **Computer Vision / Tracking:** MediaPipe, OpenCV
* **Configuration:** JSON
* **Platform:** Windows

---

## 🚀 Getting Started

### Prerequisites
* Python 3.8 or higher
* A working webcam

### Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Bhanodhay-Nurikurthi/gesture_control.git](https://github.com/Bhanodhay-Nurikurthi/gesture_control.git)
   cd gesture_control
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

* **Option 1 (Windows Quick Start):** Double-click `Start_GestureControl.bat`.
* **Option 2 (Terminal):**
  ```bash
  python gesture_control.py
  ```

---

## ⚙️ Configuration

Open `config.json` to customize detection parameters or gesture behavior to match your setup.

---

## 👤 Author

**Nurikurthi Bhanodhay**  
* GitHub: [@Bhanodhay-Nurikurthi](https://github.com/Bhanodhay-Nurikurthi)
* LinkedIn: [Nurikurthi Bhanodhay](https://www.linkedin.com/in/bhanodhay-nurikurthi-8abb5b435)
