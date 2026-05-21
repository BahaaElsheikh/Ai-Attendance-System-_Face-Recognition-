"""
==============================================================================
  PROFESSIONAL DESKTOP ATTENDANCE SYSTEM
  Built with: Tkinter | OpenCV | DeepFace | SQLite | Threading
==============================================================================
  Architecture:
    - Main Thread   → Tkinter GUI + Camera Feed Display
    - Worker Thread → DeepFace Recognition (non-blocking)
    - SQLite DB     → Attendance logging with 60s cooldown
==============================================================================
"""

import cv2
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import queue
import sqlite3
import os
import time
import pickle
import numpy as np
from datetime import datetime
from collections import defaultdict
from sklearn.preprocessing import normalize

# ── DeepFace (graceful degradation for dev/testing) ──────────────────────────
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("[WARN] DeepFace not found. Running in DEMO mode.")

# ── Load pre-trained classifier & label encoder ───────────────────────────────
try:
    with open("best_face_clf.pkl", "rb") as f:
        CLASSIFIER = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        LABEL_ENCODER = pickle.load(f)
    print("[INFO] Classifier and label encoder loaded successfully.")
except FileNotFoundError as e:
    raise SystemExit(
        f"[ERROR] Model file not found: {e}\n"
        "Make sure 'best_face_clf.pkl' and 'label_encoder.pkl' are in the same folder as this script."
    )


# ══════════════════════════════════════════════════════════════════════════════
#  CONSTANTS & CONFIG
# ══════════════════════════════════════════════════════════════════════════════

SQLITE_DB        = "attendance_desktop.db"
MODEL_NAME       = "VGG-Face"
DETECTOR_BACKEND = "opencv"

ACCURACY_GREEN   = 40    # % above → show green + name
ACCURACY_RED     = 30    # % above → show orange + "Unknown"

COOLDOWN_SECONDS = 60    # Minimum gap before re-logging same person
MAX_RECORDS      = 20    # Records shown in the table

ANALYSIS_SCALE   = 0.5   # Downscale factor sent to DeepFace (for speed)
POLL_INTERVAL_MS = 80    # How often (ms) GUI polls for new recognition results

# UI color palette — dark professional theme
CLR_BG           = "#0D1117"
CLR_PANEL        = "#161B22"
CLR_BORDER       = "#21262D"
CLR_ACCENT       = "#00D4FF"
CLR_ACCENT2      = "#7EE787"
CLR_WARNING      = "#F85149"
CLR_TEXT         = "#E6EDF3"
CLR_TEXT_MUTED   = "#8B949E"
CLR_TABLE_ODD    = "#161B22"
CLR_TABLE_EVEN   = "#1C2128"
CLR_TABLE_SEL    = "#1F6FEB"


# ══════════════════════════════════════════════════════════════════════════════
#  DATABASE LAYER
# ══════════════════════════════════════════════════════════════════════════════

class AttendanceDB:
    """Handles all SQLite operations for attendance logging."""

    def __init__(self, db_file: str):
        self.db_file = db_file
        self._init_db()

    def _init_db(self):
        with self._conn() as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS attendance (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    name      TEXT    NOT NULL,
                    date      TEXT    NOT NULL,
                    time      TEXT    NOT NULL,
                    accuracy  REAL    DEFAULT 0.0
                )
            """)

    def _conn(self):
        return sqlite3.connect(self.db_file)

    def log(self, name: str, accuracy: float) -> bool:
        """
        Insert a record. Returns True if inserted, False if within cooldown.
        Cooldown check: no duplicate name within COOLDOWN_SECONDS.
        """
        now      = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")

        with self._conn() as con:
            row = con.execute(
                "SELECT time FROM attendance WHERE name=? AND date=? ORDER BY id DESC LIMIT 1",
                (name, date_str)
            ).fetchone()

            if row:
                last_time = datetime.strptime(f"{date_str} {row[0]}", "%Y-%m-%d %H:%M:%S")
                elapsed   = (now - last_time).total_seconds()
                if elapsed < COOLDOWN_SECONDS:
                    return False

            con.execute(
                "INSERT INTO attendance (name, date, time, accuracy) VALUES (?, ?, ?, ?)",
                (name, date_str, time_str, round(accuracy, 2))
            )
        return True

    def get_recent(self, limit: int = MAX_RECORDS) -> list:
        """Return the most recent attendance records."""
        with self._conn() as con:
            rows = con.execute(
                "SELECT name, date, time, accuracy FROM attendance ORDER BY id DESC LIMIT ?",
                (limit,)
            ).fetchall()
        return rows


# ══════════════════════════════════════════════════════════════════════════════
#  FACE RECOGNITION WORKER  (runs in background thread)
# ══════════════════════════════════════════════════════════════════════════════

class RecognitionWorker(threading.Thread):
    """
    Dedicated thread for DeepFace analysis.
    Reads frames from `in_queue`, posts results to `out_queue`.
    """

    def __init__(self, in_queue: queue.Queue, out_queue: queue.Queue):
        super().__init__(daemon=True)
        self.in_queue  = in_queue
        self.out_queue = out_queue
        self._stop_evt = threading.Event()

    def stop(self):
        self._stop_evt.set()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                frame = self.in_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            result = self._analyze(frame)

            # Replace stale result (non-blocking)
            try:
                self.out_queue.get_nowait()
            except queue.Empty:
                pass
            self.out_queue.put(result)

    def _analyze(self, frame) -> list:
        """
        Extract VGG-Face embeddings with DeepFace.represent(), then classify
        with the pre-trained LinearSVC. Returns list of detection dicts.
        """
        detections = []

        if not DEEPFACE_AVAILABLE:
            return detections

        small     = cv2.resize(frame, (0, 0), fx=ANALYSIS_SCALE, fy=ANALYSIS_SCALE)
        scale_inv = 1.0 / ANALYSIS_SCALE

        try:
            results = DeepFace.represent(
                img_path          = small,
                model_name        = MODEL_NAME,
                detector_backend  = DETECTOR_BACKEND,
                enforce_detection = False,
                align             = True
            )
        except Exception as e:
            print(f"[DeepFace Error] {e}")
            return detections

        for face in results:
            try:
                # ── Embedding → normalize → classify ─────────────────────
                embedding    = np.array(face["embedding"], dtype=np.float32).reshape(1, -1)
                embedding    = normalize(embedding, norm="l2")

                pred_encoded = CLASSIFIER.predict(embedding)[0]
                name         = LABEL_ENCODER.inverse_transform([pred_encoded])[0]

                # ── Confidence → 0-100 accuracy scale ────────────────────
                # decision_function returns an unbounded margin score.
                # Bounds [-1.5, +1.5] map to [0%, 100%] — tune if needed.
                decision  = CLASSIFIER.decision_function(embedding)
                confidence = float(np.max(decision))
                accuracy   = min(100.0, max(0.0, (confidence + 1.5) / 3.0 * 100.0))

                # ── Bounding box (scale back to original resolution) ──────
                region = face.get("facial_area", {})
                x = int(region.get("x", 0)  * scale_inv)
                y = int(region.get("y", 0)  * scale_inv)
                w = int(region.get("w", 80) * scale_inv)
                h = int(region.get("h", 80) * scale_inv)

                detections.append({
                    "name"    : name,
                    "accuracy": accuracy,
                    "x": x, "y": y, "w": w, "h": h
                })

            except Exception as e:
                print(f"[Parse Error] {e}")

        return detections


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION  (Tkinter GUI)
# ══════════════════════════════════════════════════════════════════════════════

class AttendanceApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Smart Attendance System")
        self.configure(bg=CLR_BG)
        self.resizable(True, True)
        self.minsize(1100, 680)

        # ── Internal state ────────────────────────────────────────────────
        self.cap                = None
        self.running            = False
        self.current_detections = []
        self.frame_count        = 0
        self.fps_start          = time.time()
        self.fps_display        = 0.0
        self.total_logged       = 0
        self.session_stats      = defaultdict(int)

        # ── Threading queues ──────────────────────────────────────────────
        self.frame_queue  = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue(maxsize=1)

        # ── Database & worker ─────────────────────────────────────────────
        self.db     = AttendanceDB(SQLITE_DB)
        self.worker = RecognitionWorker(self.frame_queue, self.result_queue)

        # ── Build UI ──────────────────────────────────────────────────────
        self._build_ui()
        self._apply_treeview_style()
        self._refresh_table()

        # ── Start worker thread ───────────────────────────────────────────
        self.worker.start()

        # ── Bind close event ──────────────────────────────────────────────
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # ── Start polling loop ────────────────────────────────────────────
        self._poll_results()

    # ──────────────────────────────────────────────────────────────────────────
    #  UI CONSTRUCTION
    # ──────────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Top Header Bar ────────────────────────────────────────────────
        header = tk.Frame(self, bg=CLR_PANEL, height=56)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        tk.Label(
            header, text="◈  SMART ATTENDANCE SYSTEM",
            font=("Consolas", 16, "bold"),
            fg=CLR_ACCENT, bg=CLR_PANEL
        ).pack(side="left", padx=20, pady=10)

        self.lbl_clock = tk.Label(
            header, text="", font=("Consolas", 12),
            fg=CLR_TEXT_MUTED, bg=CLR_PANEL
        )
        self.lbl_clock.pack(side="right", padx=20)
        self._tick_clock()

        # ── Separator ─────────────────────────────────────────────────────
        tk.Frame(self, bg=CLR_BORDER, height=1).pack(fill="x")

        # ── Main Content Row ──────────────────────────────────────────────
        main_row = tk.Frame(self, bg=CLR_BG)
        main_row.pack(fill="both", expand=True, padx=12, pady=10)

        # LEFT PANEL — Camera + controls
        left = tk.Frame(main_row, bg=CLR_BG)
        left.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(
            left, bg="#000000", width=640, height=480,
            highlightthickness=1, highlightbackground=CLR_BORDER
        )
        self.canvas.pack(padx=(0, 8), pady=(0, 8))
        self._draw_no_camera()

        ctrl_row = tk.Frame(left, bg=CLR_BG)
        ctrl_row.pack(fill="x", padx=(0, 8))

        self.btn_start = self._make_button(
            ctrl_row, "▶  Start Camera", CLR_ACCENT2, self._start_camera
        )
        self.btn_start.pack(side="left", padx=(0, 8))

        self.btn_stop = self._make_button(
            ctrl_row, "■  Stop Camera", CLR_WARNING, self._stop_camera, state="disabled"
        )
        self.btn_stop.pack(side="left", padx=(0, 8))

        self._make_button(
            ctrl_row, "⟳  Refresh Table", CLR_ACCENT, self._refresh_table
        ).pack(side="left")

        self.lbl_status = tk.Label(
            left, text="● Camera offline",
            font=("Consolas", 10), fg=CLR_TEXT_MUTED, bg=CLR_BG, anchor="w"
        )
        self.lbl_status.pack(fill="x", pady=(6, 0), padx=(0, 8))

        # RIGHT PANEL — Metrics + Table
        right = tk.Frame(main_row, bg=CLR_BG, width=420)
        right.pack(side="right", fill="both")
        right.pack_propagate(False)

        # ── Metrics Cards ─────────────────────────────────────────────────
        metrics_row = tk.Frame(right, bg=CLR_BG)
        metrics_row.pack(fill="x", pady=(0, 10))

        self.card_fps      = self._make_card(metrics_row, "FPS",      "0.0", CLR_ACCENT)
        self.card_fps.pack(side="left", fill="both", expand=True, padx=(0, 6))

        self.card_accuracy = self._make_card(metrics_row, "ACCURACY", "—",   CLR_ACCENT2)
        self.card_accuracy.pack(side="left", fill="both", expand=True, padx=(0, 6))

        self.card_logged   = self._make_card(metrics_row, "LOGGED",   "0",   "#E3B341")
        self.card_logged.pack(side="left", fill="both", expand=True)

        # ── Detection Info Box ────────────────────────────────────────────
        det_frame = tk.Frame(right, bg=CLR_PANEL, padx=12, pady=10)
        det_frame.pack(fill="x", pady=(0, 10))

        tk.Label(
            det_frame, text="LAST DETECTION",
            font=("Consolas", 9, "bold"), fg=CLR_TEXT_MUTED, bg=CLR_PANEL
        ).pack(anchor="w")

        self.lbl_det_name = tk.Label(
            det_frame, text="Waiting for face...",
            font=("Consolas", 14, "bold"), fg=CLR_TEXT, bg=CLR_PANEL
        )
        self.lbl_det_name.pack(anchor="w", pady=(4, 0))

        self.lbl_det_meta = tk.Label(
            det_frame, text="",
            font=("Consolas", 10), fg=CLR_TEXT_MUTED, bg=CLR_PANEL
        )
        self.lbl_det_meta.pack(anchor="w")

        prog_bg = tk.Frame(det_frame, bg=CLR_BORDER, height=6)
        prog_bg.pack(fill="x", pady=(8, 0))
        self.prog_bar = tk.Frame(prog_bg, bg=CLR_ACCENT2, height=6, width=0)
        self.prog_bar.place(x=0, y=0, relheight=1.0)
        self._prog_bg = prog_bg

        # ── Attendance Table ──────────────────────────────────────────────
        tk.Label(
            right, text="ATTENDANCE LOG",
            font=("Consolas", 9, "bold"), fg=CLR_TEXT_MUTED, bg=CLR_BG
        ).pack(anchor="w", pady=(0, 4))

        table_frame = tk.Frame(right, bg=CLR_BORDER, padx=1, pady=1)
        table_frame.pack(fill="both", expand=True)

        cols = ("Name", "Date", "Time", "Accuracy")
        self.tree = ttk.Treeview(
            table_frame, columns=cols, show="headings", selectmode="browse"
        )
        for col in cols:
            self.tree.heading(col, text=col)
        self.tree.column("Name",     width=110, anchor="w")
        self.tree.column("Date",     width=90,  anchor="center")
        self.tree.column("Time",     width=80,  anchor="center")
        self.tree.column("Accuracy", width=80,  anchor="center")

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)

    # ──────────────────────────────────────────────────────────────────────────
    #  HELPER WIDGETS
    # ──────────────────────────────────────────────────────────────────────────

    def _make_button(self, parent, text, color, command, state="normal"):
        return tk.Button(
            parent, text=text, command=command, state=state,
            font=("Consolas", 10, "bold"),
            fg="#0D1117", bg=color, activebackground=color,
            relief="flat", padx=14, pady=7, cursor="hand2", bd=0
        )

    def _make_card(self, parent, label, value, accent):
        frame = tk.Frame(parent, bg=CLR_PANEL, padx=10, pady=8)
        tk.Label(
            frame, text=label, font=("Consolas", 8, "bold"),
            fg=accent, bg=CLR_PANEL
        ).pack(anchor="w")
        val_lbl = tk.Label(
            frame, text=value, font=("Consolas", 18, "bold"),
            fg=CLR_TEXT, bg=CLR_PANEL
        )
        val_lbl.pack(anchor="w")
        frame._value_label = val_lbl
        return frame

    def _update_card(self, card, value: str):
        card._value_label.configure(text=value)

    def _apply_treeview_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background      = CLR_TABLE_ODD,
            foreground      = CLR_TEXT,
            fieldbackground = CLR_TABLE_ODD,
            rowheight       = 26,
            font            = ("Consolas", 10)
        )
        style.configure(
            "Treeview.Heading",
            background = CLR_BORDER,
            foreground = CLR_ACCENT,
            font       = ("Consolas", 9, "bold"),
            relief     = "flat"
        )
        style.map("Treeview", background=[("selected", CLR_TABLE_SEL)])

    def _draw_no_camera(self):
        self.canvas.delete("all")
        self.canvas.create_text(
            320, 240,
            text="[ Camera Offline ]",
            font=("Consolas", 16), fill=CLR_TEXT_MUTED
        )

    def _tick_clock(self):
        self.lbl_clock.configure(
            text=datetime.now().strftime("  %A  %Y-%m-%d  %H:%M:%S  ")
        )
        self.after(1000, self._tick_clock)

    # ──────────────────────────────────────────────────────────────────────────
    #  CAMERA CONTROL
    # ──────────────────────────────────────────────────────────────────────────

    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera.")
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.running = True
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.lbl_status.configure(
            text="● Camera online — Recognition active", fg=CLR_ACCENT2
        )
        self._camera_loop()

    def _stop_camera(self):
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.lbl_status.configure(text="● Camera offline", fg=CLR_TEXT_MUTED)
        self._draw_no_camera()

    # ──────────────────────────────────────────────────────────────────────────
    #  CAMERA LOOP  (Main Thread — reads and displays only)
    # ──────────────────────────────────────────────────────────────────────────

    def _camera_loop(self):
        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.after(30, self._camera_loop)
            return

        # ── FPS counter ───────────────────────────────────────────────────
        self.frame_count += 1
        elapsed = time.time() - self.fps_start
        if elapsed >= 1.0:
            self.fps_display = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_start   = time.time()
            self._update_card(self.card_fps, f"{self.fps_display:.1f}")

        # ── Send frame to worker (non-blocking, skip if busy) ─────────────
        try:
            self.frame_queue.put_nowait(frame.copy())
        except queue.Full:
            pass

        # ── Annotate and display ──────────────────────────────────────────
        annotated = self._annotate_frame(frame)
        rgb       = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w      = rgb.shape[:2]
        img_tk    = self._cv2_to_photoimage(rgb, w, h)
        self.canvas.configure(width=w, height=h)
        self.canvas.create_image(0, 0, anchor="nw", image=img_tk)
        self.canvas._img_ref = img_tk   # Prevent GC

        self.after(16, self._camera_loop)   # ~60 FPS UI target

    def _annotate_frame(self, frame):
        """Draw bounding boxes and labels from self.current_detections."""
        out = frame.copy()

        for det in self.current_detections:
            x, y, w, h = det["x"], det["y"], det["w"], det["h"]
            name        = det["name"]
            acc         = det["accuracy"]

            if acc >= ACCURACY_GREEN:
                color     = (0, 230, 100)
                label     = f"{name}  {acc:.1f}%"
                thickness = 2
            elif acc >= ACCURACY_RED:
                color     = (0, 80, 255)
                label     = f"Unknown  {acc:.1f}%"
                thickness = 2
            else:
                continue

            cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)

            (lw, lh), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            cv2.rectangle(
                out, (x, y - lh - baseline - 8), (x + lw + 4, y), color, -1
            )
            cv2.putText(
                out, label, (x + 2, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA
            )

        return out

    @staticmethod
    def _cv2_to_photoimage(rgb_frame, w, h):
        """Fallback: slow pixel-by-pixel conversion (overridden below if PIL available)."""
        img_tk = tk.PhotoImage(width=w, height=h)
        return img_tk   # PIL override below replaces this

    # ──────────────────────────────────────────────────────────────────────────
    #  RESULT POLLING LOOP  (Main Thread)
    # ──────────────────────────────────────────────────────────────────────────

    def _poll_results(self):
        try:
            detections              = self.result_queue.get_nowait()
            self.current_detections = detections
            self._process_detections(detections)
        except queue.Empty:
            pass

        self.after(POLL_INTERVAL_MS, self._poll_results)

    def _process_detections(self, detections: list):
        """Log confirmed detections to DB and update UI metrics."""
        if not detections:
            return

        best = max(detections, key=lambda d: d["accuracy"])
        acc  = best["accuracy"]
        name = best["name"]

        if acc >= ACCURACY_GREEN:
            self.lbl_det_name.configure(text=name, fg=CLR_ACCENT2)
            self.lbl_det_meta.configure(
                text=f"Accuracy: {acc:.1f}%  |  Model: {MODEL_NAME}",
                fg=CLR_TEXT_MUTED
            )
            self._update_card(self.card_accuracy, f"{acc:.1f}%")

            # Progress bar
            self._prog_bg.update_idletasks()
            bar_w = int(self._prog_bg.winfo_width() * (acc / 100.0))
            color = CLR_ACCENT2 if acc >= 70 else "#E3B341"
            self.prog_bar.configure(width=max(0, bar_w), bg=color)
            self.prog_bar.place(x=0, y=0, relheight=1.0)

            # Log to DB
            inserted = self.db.log(name, acc)
            if inserted:
                self.total_logged += 1
                self._update_card(self.card_logged, str(self.total_logged))
                self._refresh_table()
                self.lbl_status.configure(
                    text=f"✔ Logged: {name} at {datetime.now().strftime('%H:%M:%S')}",
                    fg=CLR_ACCENT2
                )

        elif acc >= ACCURACY_RED:
            self.lbl_det_name.configure(text="Unknown", fg=CLR_WARNING)
            self.lbl_det_meta.configure(
                text=f"Low confidence: {acc:.1f}%", fg=CLR_TEXT_MUTED
            )
            self._update_card(self.card_accuracy, f"{acc:.1f}%")

    # ──────────────────────────────────────────────────────────────────────────
    #  TABLE REFRESH
    # ──────────────────────────────────────────────────────────────────────────

    def _refresh_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        rows = self.db.get_recent(MAX_RECORDS)
        for i, (name, date, time_, acc) in enumerate(rows):
            tag = "even" if i % 2 == 0 else "odd"
            self.tree.insert(
                "", "end",
                values=(name, date, time_, f"{acc:.1f}%"),
                tags=(tag,)
            )
        self.tree.tag_configure("even", background=CLR_TABLE_EVEN)
        self.tree.tag_configure("odd",  background=CLR_TABLE_ODD)

    # ──────────────────────────────────────────────────────────────────────────
    #  CLEANUP
    # ──────────────────────────────────────────────────────────────────────────

    def _on_close(self):
        self.running = False
        self.worker.stop()
        if self.cap:
            self.cap.release()
        self.destroy()


# ══════════════════════════════════════════════════════════════════════════════
#  FAST FRAME DISPLAY — Override slow fallback with PIL/ImageTk
# ══════════════════════════════════════════════════════════════════════════════

try:
    from PIL import Image, ImageTk

    def _fast_cv2_to_photoimage(rgb_frame, w, h):
        img    = Image.fromarray(rgb_frame)
        img_tk = ImageTk.PhotoImage(image=img)
        return img_tk

    AttendanceApp._cv2_to_photoimage = staticmethod(_fast_cv2_to_photoimage)
    print("[INFO] PIL found — fast frame rendering enabled.")

except ImportError:
    print("[WARN] Pillow not found — camera display will be slow. pip install Pillow")


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = AttendanceApp()
    app.mainloop()