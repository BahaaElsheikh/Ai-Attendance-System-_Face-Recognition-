 # 🎯 Smart Attendance System

Professional AI-powered desktop attendance system using Face Recognition.

---

# 📌 Overview

This project is a real-time desktop attendance management system built with:

- Tkinter GUI
- OpenCV
- DeepFace
- SQLite
- Multithreading

The system detects and recognizes faces from a live camera feed, then automatically logs attendance records into a local database.

---

# ✨ Features

## ✅ Real-Time Face Recognition
Uses DeepFace with the VGG-Face model for high-quality facial embeddings and recognition.

## ✅ Professional Desktop Interface
Modern dark-themed Tkinter interface with:
- Live camera feed
- FPS monitor
- Accuracy metrics
- Attendance logs
- Detection dashboard

## ✅ Multi-Threaded Architecture
Smooth UI performance using:
- Main thread for GUI rendering
- Background worker thread for DeepFace processing

## ✅ Attendance Database
SQLite database stores:
- Name
- Date
- Time
- Recognition accuracy

## ✅ Duplicate Protection
Cooldown system prevents duplicate attendance entries within 60 seconds.

## ✅ Fast Recognition Pipeline
Optimized using:
- Frame downscaling
- Non-blocking queues
- Background processing

---

# 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core language |
| Tkinter | Desktop GUI |
| OpenCV | Camera handling |
| DeepFace | Face recognition |
| SQLite | Database |
| NumPy | Numerical operations |
| Scikit-learn | Face classifier |
| Pillow | Fast image rendering |
| Threading | Background processing |

---

# 🏗️ System Architecture

```text
Main Thread
 ├── Tkinter GUI
 ├── Camera Feed Rendering
 └── Result Display

Worker Thread
 └── DeepFace Recognition Engine

SQLite Database
 └── Attendance Logging
```

---

# 📂 Project Structure

```text
project/
│
├── main.py
├── attendance_desktop.db
├── best_face_clf.pkl
├── label_encoder.pkl
│
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/yourusername/smart-attendance-system.git
cd smart-attendance-system
```

---

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install opencv-python deepface pillow scikit-learn numpy
```

---

# ▶️ Run Application

```bash
python main.py
```

---

# 📸 How It Works

1. Start camera
2. System captures live frames
3. DeepFace extracts facial embeddings
4. Classifier predicts identity
5. Attendance gets logged automatically
6. Results appear instantly in GUI

---

# 🧪 Recognition Logic

- Accuracy ≥ 40% → Recognized Person
- Accuracy ≥ 30% → Unknown Face
- Accuracy < 30% → Ignored

---

# 🗄️ Database Schema

```sql
CREATE TABLE attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    accuracy REAL DEFAULT 0.0
);
```

---

# 🚀 Future Improvements

- Export attendance to Excel
- Cloud database integration
- Admin login system
- Face registration GUI
- Email notifications
- Real-time analytics dashboard

---

# 👨‍💻 Author

Developed with Python & AI technologies for smart attendance automation.

---

# 📜 License

This project is open-source and available for educational and personal use.
