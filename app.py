from pathlib import Path
import tempfile
import time
import sqlite3
import subprocess
import shutil
from datetime import date, datetime, time as datetime_time
from collections import defaultdict, deque, Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = APP_DIR / "models" / "best.pt"

# Proyek ini menggunakan tiga kelas kendaraan saja.
CLASS_NAMES = {"car", "bus", "truck"}
COLORS = {
    "car": (60, 220, 60),
    "bus": (255, 170, 50),
    "truck": (40, 180, 255),
}


st.set_page_config(
    page_title="TrafficVision | YOLO Monitoring",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background: #0b1220; color: #e5e7eb; }
[data-testid="stSidebar"] { background: #111827; }
.block-container { padding-top: 1.5rem; }
h1, h2, h3 { color: #f8fafc; }
div[data-testid="stMetric"] {
  background: #111c2f; border: 1px solid #263449;
  padding: 14px 16px; border-radius: 12px;
}
div[data-testid="stAlert"] { border-radius: 10px; }
.small-note { color: #9ca3af; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

st.title("🚦 TrafficVision")
st.caption(
    "Sistem Monitoring Lalu Lintas Berbasis YOLO • "
    "Deteksi, tracking, counting, dan analisis"
)


def convert_video_for_browser(input_path: Path) -> Path:
    """Konversi MP4 hasil OpenCV (mp4v) menjadi H.264 yang kompatibel browser."""
    output_path = input_path.with_name(input_path.stem + "_browser.mp4")

    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as exc:
            raise RuntimeError(
                "Pemutar video membutuhkan konversi H.264. Jalankan "
                "perintah `pip install imageio-ffmpeg`, lalu restart Streamlit."
            ) from exc

    command = [
        ffmpeg_exe, "-y", "-i", str(input_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(output_path),
    ]
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if completed.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
        detail = completed.stderr[-1800:] if completed.stderr else "Tidak ada detail dari FFmpeg."
        raise RuntimeError("Konversi video ke H.264 gagal: " + detail)
    return output_path


def normalize_names(names):
    if isinstance(names, dict):
        return {int(k): str(v).strip().lower() for k, v in names.items()}
    return {i: str(v).strip().lower() for i, v in enumerate(names)}


@st.cache_resource(show_spinner="Memuat model YOLO...")
def load_model(model_path: str, model_mtime: float):
    # model_mtime membuat cache berubah ketika file model berubah.
    return YOLO(model_path)


def density_label(active_count, light_max, medium_max):
    if active_count <= light_max:
        return "SEPI"
    if active_count <= medium_max:
        return "SEDANG"
    return "PADAT"



def is_plausible_vehicle_box(x1, y1, x2, y2, frame_width, frame_height):
    """
    Menolak kotak deteksi yang secara geometri tidak masuk akal untuk kendaraan.
    Batas dibuat longgar agar kendaraan besar/dekat kamera tetap dapat terdeteksi.
    """
    box_w = max(0, x2 - x1)
    box_h = max(0, y2 - y1)
    if box_w < 7 or box_h < 7:
        return False

    area_ratio = (box_w * box_h) / float(frame_width * frame_height)
    aspect_ratio = box_w / float(box_h)

    # Kotak yang hampir memenuhi seluruh frame biasanya false positive.
    if area_ratio > 0.38:
        return False

    # Batas rasio lebar/tinggi yang longgar untuk mobil, bus, dan truk.
    if aspect_ratio < 0.16 or aspect_ratio > 4.8:
        return False

    # Tolak koordinat yang keluar jauh dari batas frame.
    if x2 <= 0 or y2 <= 0 or x1 >= frame_width or y1 >= frame_height:
        return False

    return True




DB_DIR = APP_DIR / "database"
DB_PATH = DB_DIR / "traffic_history.db"


def init_database():
    """Membuat tabel riwayat jika belum tersedia."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS monitoring_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                saved_at TEXT NOT NULL,
                total_melintas INTEGER NOT NULL,
                car INTEGER NOT NULL,
                bus INTEGER NOT NULL,
                truck INTEGER NOT NULL,
                duration_seconds REAL,
                fps REAL,
                resolution TEXT,
                average_speed_kmh REAL,
                density_label TEXT
            )
        """)
        # Migrasi ringan agar database versi sebelumnya tetap dapat digunakan.
        session_columns = [row[1] for row in conn.execute("PRAGMA table_info(monitoring_sessions)").fetchall()]
        if "average_speed_kmh" not in session_columns:
            conn.execute("ALTER TABLE monitoring_sessions ADD COLUMN average_speed_kmh REAL")
        if "density_label" not in session_columns:
            conn.execute("ALTER TABLE monitoring_sessions ADD COLUMN density_label TEXT")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS speed_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                track_id INTEGER,
                kelas TEXT,
                waktu_detik REAL,
                speed_kmh REAL,
                FOREIGN KEY(session_id) REFERENCES monitoring_sessions(id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vehicle_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                frame INTEGER,
                waktu_detik REAL,
                track_id INTEGER,
                kelas TEXT,
                confidence REAL,
                FOREIGN KEY(session_id) REFERENCES monitoring_sessions(id)
            )
        """)
        conn.commit()


def save_monitoring_to_database(filename, observed_at, summary, events, speed_events):
    """Menyimpan satu sesi monitoring beserta kendaraan yang melintas."""
    init_database()
    saved_at = datetime.now().isoformat(timespec="seconds")

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("""
            INSERT INTO monitoring_sessions (
                filename, observed_at, saved_at, total_melintas,
                car, bus, truck, duration_seconds, fps, resolution, average_speed_kmh, density_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            filename,
            observed_at,
            saved_at,
            int(summary["total_melintas"]),
            int(summary["car"]),
            int(summary["bus"]),
            int(summary["truck"]),
            float(summary["durasi_detik"]),
            float(summary["fps_video"]),
            summary["resolusi"],
            float(summary["rata_rata_kecepatan_kmh"]) if pd.notna(summary["rata_rata_kecepatan_kmh"]) else None,
            str(summary.get("kepadatan_akhir_heuristik", "TIDAK DIKETAHUI")),
        ))
        session_id = cursor.lastrowid

        if not events.empty:
            rows = [
                (
                    session_id,
                    int(row.frame),
                    float(row.waktu_detik),
                    int(row.track_id),
                    str(row.kelas),
                    float(row.confidence),
                )
                for row in events.itertuples(index=False)
            ]
            conn.executemany("""
                INSERT INTO vehicle_events (
                    session_id, frame, waktu_detik, track_id, kelas, confidence
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, rows)

        if not speed_events.empty:
            speed_rows = [
                (session_id, int(row.track_id), str(row.kelas),
                 float(row.waktu_detik), float(row.speed_kmh))
                for row in speed_events.itertuples(index=False)
            ]
            conn.executemany("""
                INSERT INTO speed_events (session_id, track_id, kelas, waktu_detik, speed_kmh)
                VALUES (?, ?, ?, ?, ?)
            """, speed_rows)

        conn.commit()

    return session_id


def load_history():
    """Mengambil ringkasan semua sesi dari database."""
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT * FROM monitoring_sessions ORDER BY observed_at",
            conn,
        )

def create_manual_session(filename, observed_at, car, bus, truck, duration_seconds, average_speed_kmh, density_label_value):
    """Create: menambahkan satu catatan monitoring manual ke database."""
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """INSERT INTO monitoring_sessions (
                filename, observed_at, saved_at, total_melintas,
                car, bus, truck, duration_seconds, fps, resolution,
                average_speed_kmh, density_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                filename, observed_at, datetime.now().isoformat(timespec="seconds"),
                int(car + bus + truck), int(car), int(bus), int(truck),
                float(duration_seconds), None, "Input manual",
                float(average_speed_kmh) if average_speed_kmh > 0 else None,
                density_label_value,
            ),
        )
        conn.commit()
        return cursor.lastrowid


def update_monitoring_session(session_id, filename, observed_at, car, bus, truck,
                              duration_seconds, average_speed_kmh, density_label_value):
    """Update: memperbarui ringkasan satu sesi monitoring."""
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """UPDATE monitoring_sessions
               SET filename = ?, observed_at = ?, total_melintas = ?,
                   car = ?, bus = ?, truck = ?, duration_seconds = ?,
                   average_speed_kmh = ?, density_label = ?
               WHERE id = ?""",
            (
                filename, observed_at, int(car + bus + truck), int(car), int(bus), int(truck),
                float(duration_seconds),
                float(average_speed_kmh) if average_speed_kmh > 0 else None,
                density_label_value, int(session_id),
            ),
        )
        conn.commit()


def delete_monitoring_session(session_id):
    """Delete: hapus event terkait lalu sesi agar tidak meninggalkan data yatim."""
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM vehicle_events WHERE session_id = ?", (int(session_id),))
        conn.execute("DELETE FROM speed_events WHERE session_id = ?", (int(session_id),))
        conn.execute("DELETE FROM monitoring_sessions WHERE id = ?", (int(session_id),))
        conn.commit()


def load_speed_history():
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("""
            SELECT v.*, s.filename, s.observed_at
            FROM speed_events v
            JOIN monitoring_sessions s ON s.id = v.session_id
            ORDER BY s.observed_at, v.waktu_detik
        """, conn)


def load_event_history():
    """Mengambil event kendaraan beserta waktu absolut pengamatan."""
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("""
            SELECT
                e.session_id,
                e.frame,
                e.waktu_detik,
                e.track_id,
                e.kelas,
                e.confidence,
                s.filename,
                s.observed_at
            FROM vehicle_events e
            JOIN monitoring_sessions s ON s.id = e.session_id
            ORDER BY s.observed_at, e.waktu_detik
        """, conn)

def create_tracker_config(config_path: Path):
    """
    Membuat konfigurasi ByteTrack khusus.
    track_buffer diperpanjang agar ID kendaraan lebih tahan ketika
    kendaraan sesaat tidak terdeteksi. Ini membantu tracking, tetapi
    tidak dapat menggantikan deteksi YOLO yang hilang terlalu lama.
    """
    tracker_yaml = """tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.10
new_track_thresh: 0.25
track_buffer: 90
match_thresh: 0.80
fuse_score: True
"""
    config_path.write_text(tracker_yaml, encoding="utf-8")
    return config_path


def process_video(
    video_path,
    output_path,
    model,
    conf,
    imgsz,
    line_ratio,
    speed_line1_ratio,
    speed_line2_ratio,
    calibration_distance_m,
    light_max,
    medium_max,
    progress_bar,
    status_text,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(
            "Video tidak dapat dibuka. Coba format MP4, MOV, atau AVI."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fps = fps if fps and fps > 0 else 25.0
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Resolusi video tidak valid.")

    line_y = int(height * line_ratio)
    speed_line1_y = int(height * speed_line1_ratio)
    speed_line2_y = int(height * speed_line2_ratio)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Tidak dapat membuat video keluaran.")

    names = normalize_names(model.names)
    supported_ids = [k for k, v in names.items() if v in CLASS_NAMES]

    if not supported_ids:
        cap.release()
        writer.release()
        raise RuntimeError(
            f"Model tidak memiliki kelas car, bus, truck. Kelas terbaca: {names}"
        )

    # File konfigurasi tracker dibuat di folder sementara hasil pemrosesan.
    tracker_path = output_path.parent / "trafficvision_bytetrack.yaml"
    create_tracker_config(tracker_path)

    previous_y = {}
    last_seen_frame = {}
    # EMA per ID mengurangi kotak yang bergetar antar-frame tanpa
    # mengubah prediksi model atau memengaruhi ID dari ByteTrack.
    smoothed_boxes = {}
    speed_line_times = defaultdict(dict)
    speed_recorded_ids = set()
    speed_rows = []
    # Menyimpan riwayat kelas per ID tracking untuk menstabilkan label.
    class_history = defaultdict(lambda: deque(maxlen=9))
    counted_ids = set()
    class_counts = defaultdict(int)
    frame_rows = []
    frame_number = 0
    max_active = 0
    last_density = "SEPI"
    started = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_number += 1

            result = model.track(
                frame,
                persist=True,
                tracker=str(tracker_path),
                classes=supported_ids,
                conf=conf,
                imgsz=imgsz,
                max_det=500,
                iou=0.65,
                verbose=False,
            )[0]

            active_ids = set()

            cv2.line(
                frame,
                (0, line_y),
                (width, line_y),
                (0, 220, 255),
                3,
            )
            cv2.putText(
                frame,
                "COUNTING LINE",
                (12, max(25, line_y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 220, 255),
                2,
                cv2.LINE_AA,
            )

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                confs = result.boxes.conf.cpu().numpy()

                ids = (
                    result.boxes.id.cpu().numpy().astype(int)
                    if result.boxes.id is not None
                    else None
                )

                for i, box in enumerate(boxes):
                    class_id = int(classes[i])
                    raw_class_name = names.get(class_id, str(class_id)).lower()

                    if raw_class_name not in CLASS_NAMES:
                        continue

                    raw_x1, raw_y1, raw_x2, raw_y2 = map(float, box)
                    if not is_plausible_vehicle_box(
                        int(raw_x1), int(raw_y1), int(raw_x2), int(raw_y2),
                        width, height
                    ):
                        continue

                    # Stabilisasi posisi kotak berdasarkan ID tracking.
                    # Alpha lebih besar memberi respons cepat, tetapi tetap
                    # mengurangi perubahan posisi kecil yang terlihat sebagai glitch.
                    tid = int(ids[i]) if ids is not None else None
                    if tid is not None:
                        current_box = np.array(
                            [raw_x1, raw_y1, raw_x2, raw_y2], dtype=np.float32
                        )
                        if tid in smoothed_boxes:
                            previous_box = smoothed_boxes[tid]
                            current_box = (
                                0.65 * current_box + 0.35 * previous_box
                            )
                        smoothed_boxes[tid] = current_box
                        x1, y1, x2, y2 = np.round(current_box).astype(int)
                    else:
                        x1, y1, x2, y2 = map(
                            int, (raw_x1, raw_y1, raw_x2, raw_y2)
                        )

                    # Pastikan koordinat gambar tetap berada di dalam frame.
                    x1 = max(0, min(width - 1, x1))
                    y1 = max(0, min(height - 1, y1))
                    x2 = max(x1 + 1, min(width - 1, x2))
                    y2 = max(y1 + 1, min(height - 1, y2))
                    cy = (y1 + y2) // 2

                    # Stabilisasi kelas: kumpulkan hingga 9 prediksi terakhir
                    # untuk ID yang sama, lalu pilih kelas dengan suara terbanyak.
                    class_name = raw_class_name
                    if ids is not None:
                        active_ids.add(tid)
                        class_history[tid].append(raw_class_name)
                        votes = Counter(class_history[tid])
                        highest_votes = max(votes.values())
                        tied_classes = {
                            name for name, count in votes.items()
                            if count == highest_votes
                        }
                        # Jika seri, gunakan prediksi terbaru yang termasuk seri.
                        class_name = next(
                            name for name in reversed(class_history[tid])
                            if name in tied_classes
                        )

                    color = COLORS.get(class_name, (220, 220, 220))
                    label = f"{class_name.upper()}"

                    # Jika ID tersedia, tampilkan ID tanpa angka confidence
                    # agar tulisan tidak terlalu ramai pada video resolusi kecil.
                    if ids is not None:
                        label = f"{class_name.upper()}  ID:{tid}"

                        if tid in previous_y:
                            old_y = previous_y[tid]
                            # Abaikan lompatan posisi jika ID sempat hilang terlalu lama.
                            frame_gap = frame_number - last_seen_frame.get(tid, frame_number)
                            crossed = (
                                frame_gap <= 45
                                and (
                                    old_y < line_y <= cy
                                    or old_y > line_y >= cy
                                )
                            )

                            if crossed and tid not in counted_ids:
                                counted_ids.add(tid)
                                class_counts[class_name] += 1
                                frame_rows.append({
                                    "frame": frame_number,
                                    "waktu_detik": round(frame_number / fps, 3),
                                    "track_id": tid,
                                    "kelas": class_name,
                                    "confidence": round(float(confs[i]), 4),
                                })

                        # Estimasi kecepatan hanya setelah posisi sebelumnya tersedia.
                        if tid in previous_y and tid not in speed_recorded_ids and calibration_distance_m > 0:
                            current_time = frame_number / fps
                            for line_key, virtual_y in (("A", speed_line1_y), ("B", speed_line2_y)):
                                if old_y < virtual_y <= cy or old_y > virtual_y >= cy:
                                    speed_line_times[tid][line_key] = current_time
                            if "A" in speed_line_times[tid] and "B" in speed_line_times[tid]:
                                delta_t = abs(speed_line_times[tid]["B"] - speed_line_times[tid]["A"])
                                if delta_t > 0:
                                    speed_value = (calibration_distance_m / delta_t) * 3.6
                                    # Nilai di luar rentang ini diabaikan sebagai kemungkinan salah tracking.
                                    if 0 < speed_value <= 200:
                                        speed_rows.append({
                                            "track_id": tid,
                                            "kelas": class_name,
                                            "waktu_detik": round(current_time, 3),
                                            "speed_kmh": round(speed_value, 2),
                                        })
                                        speed_recorded_ids.add(tid)
                        previous_y[tid] = cy
                        last_seen_frame[tid] = frame_number

                    # Garis kotak lebih tipis dan label diberi latar agar terbaca.
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2,
                    )
                    font_scale = max(0.42, min(0.58, width / 1000))
                    (label_w, label_h), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
                    )
                    label_x = max(0, min(x1, width - label_w - 8))
                    label_y = y1 - 5
                    if label_y - label_h - baseline < 0:
                        label_y = min(height - baseline - 2, y1 + label_h + 8)
                    cv2.rectangle(
                        frame,
                        (label_x, max(0, label_y - label_h - 6)),
                        (min(width - 1, label_x + label_w + 8), min(height - 1, label_y + baseline)),
                        color,
                        -1,
                    )
                    cv2.putText(
                        frame,
                        label,
                        (label_x + 4, label_y - 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        (15, 20, 28),
                        1,
                        cv2.LINE_AA,
                    )

            # Garis kecepatan hanya ditampilkan jika jarak kalibrasi diisi.
            if calibration_distance_m > 0:
                cv2.line(frame, (0, speed_line1_y), (width, speed_line1_y), (255, 100, 80), 2)
                cv2.line(frame, (0, speed_line2_y), (width, speed_line2_y), (180, 100, 255), 2)
                cv2.putText(frame, "SPEED A", (12, max(22, speed_line1_y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 80), 2, cv2.LINE_AA)
                cv2.putText(frame, "SPEED B", (12, max(22, speed_line2_y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 100, 255), 2, cv2.LINE_AA)

            # Bersihkan cache ID yang sudah lama tidak muncul agar penggunaan
            # memori tetap stabil pada video berdurasi panjang.
            if frame_number % 150 == 0:
                stale_ids = [
                    tid for tid, last_frame in last_seen_frame.items()
                    if frame_number - last_frame > 180
                ]
                for stale_id in stale_ids:
                    last_seen_frame.pop(stale_id, None)
                    previous_y.pop(stale_id, None)
                    smoothed_boxes.pop(stale_id, None)
                    class_history.pop(stale_id, None)
                    speed_line_times.pop(stale_id, None)

            active_count = len(active_ids)
            max_active = max(max_active, active_count)
            last_density = density_label(
                active_count, light_max, medium_max
            )

            # Panel ringkasan pada video hasil.
            panel_h = 82
            overlay = frame.copy()
            cv2.rectangle(
                overlay,
                (0, 0),
                (width, panel_h),
                (12, 20, 34),
                -1,
            )
            cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

            cv2.putText(
                frame,
                f"Melintas: {len(counted_ids)}",
                (14, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Car: {class_counts['car']}  "
                f"Bus: {class_counts['bus']}  "
                f"Truck: {class_counts['truck']}",
                (14, 51),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Aktif: {active_count} | "
                f"Kepadatan (heuristik): {last_density}",
                (14, 74),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 220, 255),
                2,
            )

            writer.write(frame)

            if total_frames > 0 and (
                frame_number % 5 == 0 or frame_number == total_frames
            ):
                progress_bar.progress(
                    min(frame_number / total_frames, 1.0)
                )
                status_text.write(
                    f"Memproses frame {frame_number:,} "
                    f"dari {total_frames:,}…"
                )

    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - started

    if frame_number == 0:
        raise RuntimeError(
            "Tidak ada frame yang berhasil dibaca dari video."
        )

    summary = {
        "total_melintas": len(counted_ids),
        "car": class_counts["car"],
        "bus": class_counts["bus"],
        "truck": class_counts["truck"],
        "jumlah_frame": frame_number,
        "fps_video": round(fps, 3),
        "resolusi": f"{width}x{height}",
        "durasi_detik": round(frame_number / fps, 3),
        "waktu_proses_detik": round(elapsed, 2),
        "maks_kendaraan_aktif": max_active,
        "kepadatan_akhir_heuristik": last_density,
        "rata_rata_kecepatan_kmh": (round(sum(r["speed_kmh"] for r in speed_rows) / len(speed_rows), 2) if speed_rows else None),
    }

    events_df = pd.DataFrame(
        frame_rows,
        columns=[
            "frame",
            "waktu_detik",
            "track_id",
            "kelas",
            "confidence",
        ],
    )

    speed_df = pd.DataFrame(speed_rows, columns=["track_id", "kelas", "waktu_detik", "speed_kmh"])
    return summary, events_df, speed_df


with st.sidebar:
    st.header("⚙️ Pengaturan")
    st.write("**Model YOLO terlatih**")

    model_upload = st.file_uploader(
        "Unggah best.pt",
        type=["pt"],
        help=(
            "Jika models/best.pt belum tersedia, unggah bobot model "
            "hasil training."
        ),
    )

    st.caption("Kelas: car, bus, truck • Penyaringan kotak tidak wajar aktif • Maksimum 500 deteksi/frame")
    st.caption(
        "Mulai dari 0,25. Naikkan ke 0,30–0,40 jika banyak deteksi palsu; "
        "turunkan sedikit jika kendaraan kecil/jauh sering terlewat."
    )

    conf = st.slider(
        "Confidence minimum",
        0.10,
        0.95,
        0.25,
        0.05,
    )

    imgsz = st.select_slider(
        "Ukuran inferensi",
        options=[320, 416, 512, 640, 768, 960, 1280],
        value=960,
    )

    line_ratio = st.slider(
        "Posisi garis hitung (% tinggi video)",
        10,
        90,
        60,
        5,
    ) / 100

    st.divider()
    st.write("**Kalibrasi estimasi kecepatan**")
    speed_line1_ratio = st.slider("Posisi garis kecepatan A (%)", 10, 85, 40, 5) / 100
    speed_line2_ratio = st.slider("Posisi garis kecepatan B (%)", 15, 90, 70, 5) / 100
    calibration_distance_m = st.number_input(
        "Jarak nyata antara garis A dan B (meter)",
        min_value=0.0, max_value=500.0, value=0.0, step=0.5,
        help="Ukur jarak di jalan pada area yang diamati. Estimasi makin baik jika kedua garis mewakili jarak nyata yang sesuai dengan posisi kendaraan."
    )
    if speed_line1_ratio == speed_line2_ratio:
        st.warning("Posisi garis A dan B harus berbeda.")

    st.divider()
    st.write("**Ambang estimasi kepadatan**")

    light_max = st.number_input(
        "Sepi: maksimum kendaraan aktif",
        min_value=0,
        max_value=100,
        value=3,
    )

    medium_max = st.number_input(
        "Sedang: maksimum kendaraan aktif",
        min_value=int(light_max),
        max_value=200,
        value=max(7, int(light_max)),
    )

    if medium_max <= light_max:
        st.warning("Ambang sedang harus lebih besar daripada ambang sepi agar kategori kepadatan tidak tumpang tindih.")

    st.caption(
        "Kepadatan adalah estimasi sederhana dari kendaraan yang "
        "ter-track pada satu frame, bukan pengukuran kapasitas jalan "
        "terkalibrasi."
    )

    st.divider()
    st.write("**Waktu pengamatan video**")
    observation_date = st.date_input("Tanggal pengamatan", value=date.today())
    observation_time = st.time_input(
        "Jam mulai pengamatan",
        value=datetime_time(hour=datetime.now().hour, minute=0),
    )
    st.caption(
        "Isi sesuai waktu video direkam, bukan waktu ketika video diproses."
    )


video_upload = st.file_uploader(
    "📁 Unggah video lalu lintas",
    type=["mp4", "mov", "avi", "mkv", "m4v"],
)

col_a, col_b = st.columns([1, 1])

with col_a:
    st.info(
        "**Alur:** unggah video → jalankan deteksi → tinjau statistik "
        "→ unduh video dan CSV."
    )

with col_b:
    st.warning(
        "Penghitungan hanya terjadi saat ID tracking terdeteksi "
        "melintasi garis. Jika ID hilang atau tracking terputus, "
        "hasil penghitungan dapat terpengaruh."
    )

run = st.button(
    "▶️ Mulai Monitoring",
    type="primary",
    use_container_width=True,
)

if run:
    if video_upload is None:
        st.error("Silakan unggah video terlebih dahulu.")
        st.stop()

    temp_dir = Path(tempfile.mkdtemp(prefix="trafficvision_"))
    video_path = temp_dir / Path(video_upload.name).name
    output_path = temp_dir / "hasil_monitoring.mp4"
    video_path.write_bytes(video_upload.getbuffer())

    try:
        if model_upload is not None:
            model_path = temp_dir / "best.pt"
            model_path.write_bytes(model_upload.getbuffer())
            chosen_model = YOLO(str(model_path))

        elif DEFAULT_MODEL.exists():
            chosen_model = load_model(
                str(DEFAULT_MODEL),
                DEFAULT_MODEL.stat().st_mtime,
            )

        else:
            st.error(
                "File model belum tersedia. Unggah best.pt di sidebar "
                "atau letakkan file pada folder models/best.pt."
            )
            st.stop()

        names = normalize_names(chosen_model.names)
        st.write(
            "Kelas yang terbaca dari model:",
            ", ".join(names.values()),
        )

        if not CLASS_NAMES.issubset(set(names.values())):
            st.error(
                "Model harus memiliki ketiga kelas bernama persis "
                "car, bus, dan truck. Periksa model best.pt."
            )
            st.stop()

        progress = st.progress(0)
        status = st.empty()

        with st.spinner(
            "YOLO sedang memproses video. Durasi proses bergantung "
            "pada panjang video dan perangkat."
        ):
            if speed_line1_ratio == speed_line2_ratio:
                st.error("Garis kecepatan A dan B tidak boleh berada di posisi yang sama.")
                st.stop()
            summary, events, speed_events = process_video(
                video_path,
                output_path,
                chosen_model,
                conf,
                imgsz,
                line_ratio,
                speed_line1_ratio,
                speed_line2_ratio,
                float(calibration_distance_m),
                int(light_max),
                int(medium_max),
                progress,
                status,
            )

        observed_at = datetime.combine(
            observation_date, observation_time
        ).isoformat(timespec="minutes")
        history_id = save_monitoring_to_database(
            Path(video_upload.name).name,
            observed_at,
            summary,
            events,
            speed_events,
        )

        progress.progress(1.0)
        status.success("Pemrosesan selesai.")

        # OpenCV menghasilkan codec mp4v yang tidak selalu dapat diputar browser.
        # Konversi ke H.264 agar pemutar Streamlit dapat membacanya.
        browser_video_path = convert_video_for_browser(output_path)

        st.session_state["traffic_result"] = {
            "video": browser_video_path.read_bytes(),
            "video_download": output_path.read_bytes(),
            "events": events,
            "speed_events": speed_events,
            "summary": summary,
            "filename": Path(video_upload.name).stem,
            "history_id": history_id,
            "observed_at": observed_at,
        }

    except Exception as exc:
        st.error(f"Pemrosesan gagal: {exc}")
        st.exception(exc)


result = st.session_state.get("traffic_result")

if result:
    st.divider()
    st.header("📊 Hasil Monitoring")

    s = result["summary"]
    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Total melintas", s["total_melintas"])
    m2.metric("Car", s["car"])
    m3.metric("Bus", s["bus"])
    m4.metric("Truck", s["truck"])
    avg_speed = s.get("rata_rata_kecepatan_kmh")
    if avg_speed is not None:
        st.metric("Rata-rata kecepatan terukur", f"{avg_speed:.2f} km/jam")
    else:
        st.info("Kecepatan belum dapat dihitung. Pastikan kendaraan melintasi kedua garis dan jarak nyata sudah diisi.")

    st.caption(
        f"Durasi {s['durasi_detik']} detik • {s['resolusi']} • "
        f"{s['fps_video']} FPS • "
        f"Waktu proses {s['waktu_proses_detik']} detik"
    )

    st.subheader("▶️ Putar Video Hasil Deteksi")
    st.caption(
        "Video dapat diputar langsung di dashboard setelah proses monitoring selesai. "
        "Tidak perlu mengunduh file terlebih dahulu."
    )
    st.video(result["video"], format="video/mp4", start_time=0)
    st.download_button(
        "⬇️ Download Video Hasil Deteksi",
        data=result.get("video_download", result["video"]),
        file_name=f"{result['filename']}_hasil_deteksi.mp4",
        mime="video/mp4",
        use_container_width=True,
    )

    events = result["events"]

    if not events.empty:
        counts_by_class = (
            events["kelas"]
            .value_counts()
            .reindex(["car", "bus", "truck"], fill_value=0)
        )

        chart_df = (
            counts_by_class
            .rename_axis("kelas")
            .reset_index(name="jumlah")
        )

        st.subheader("Grafik kendaraan yang melintasi garis")
        st.bar_chart(chart_df.set_index("kelas"))

        timeline = events.copy()
        timeline["waktu_kelompok"] = (
            timeline["waktu_detik"].astype(int)
        )

        timeline_df = (
            timeline
            .groupby(["waktu_kelompok", "kelas"])
            .size()
            .unstack(fill_value=0)
        )

        st.subheader("Lintasan kendaraan per detik")
        st.line_chart(timeline_df)
        st.dataframe(
            events,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info(
            "Belum ada kendaraan yang tercatat melintasi garis. "
            "Coba ubah posisi garis atau periksa tracking pada video."
        )

    speed_events = result.get("speed_events", pd.DataFrame())
    if not speed_events.empty:
        st.subheader("Estimasi kecepatan kendaraan")
        st.bar_chart(speed_events.groupby("kelas")["speed_kmh"].mean())
        st.dataframe(speed_events, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Unduh data estimasi kecepatan CSV",
            speed_events.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{result['filename']}_kecepatan.csv",
            mime="text/csv",
        )

    summary_csv = (
        pd.DataFrame([s])
        .to_csv(index=False)
        .encode("utf-8-sig")
    )

    events_csv = events.to_csv(index=False).encode("utf-8-sig")

    c1, c2, c3 = st.columns(3)

    c1.download_button(
        "⬇️ Unduh log lintasan CSV",
        events_csv,
        file_name=f"{result['filename']}_lintasan.csv",
        mime="text/csv",
        use_container_width=True,
    )

    c2.download_button(
        "⬇️ Unduh ringkasan CSV",
        summary_csv,
        file_name=f"{result['filename']}_ringkasan.csv",
        mime="text/csv",
        use_container_width=True,
    )

    c3.download_button(
        "⬇️ Unduh video hasil MP4",
        result["video"],
        file_name=f"{result['filename']}_monitoring.mp4",
        mime="video/mp4",
        use_container_width=True,
    )


st.divider()
st.header("🧾 Pengelolaan Data Riwayat (CRUD)")
st.caption(
    "Kelola catatan monitoring yang tersimpan di SQLite. Data hasil deteksi video "
    "tetap otomatis dibuat sebagai sesi baru; formulir berikut juga dapat digunakan "
    "untuk demonstrasi tambah, lihat, ubah, hapus, dan pencarian data."
)

crud_history = load_history()

# READ + SEARCH
st.subheader("1. Read — Lihat dan cari data")
search_text = st.text_input(
    "Cari berdasarkan ID, nama video, tanggal, atau jenis catatan",
    placeholder="Contoh: sampel 1_AI atau 2026-11-24",
    key="crud_search_text",
)
if crud_history.empty:
    filtered_crud = crud_history
    st.info("Belum ada data. Tambahkan catatan manual atau proses video terlebih dahulu.")
else:
    filtered_crud = crud_history.copy()
    if search_text.strip():
        search_mask = filtered_crud.astype(str).apply(
            lambda column: column.str.contains(search_text.strip(), case=False, na=False)
        ).any(axis=1)
        filtered_crud = filtered_crud[search_mask]
    st.dataframe(filtered_crud, use_container_width=True, hide_index=True)
    st.caption(f"Menampilkan {len(filtered_crud)} dari {len(crud_history)} catatan.")

# CREATE
with st.expander("2. Create — Tambah catatan monitoring manual", expanded=False):
    with st.form("crud_create_form"):
        new_filename = st.text_input("Nama video / sumber data", value="Catatan monitoring manual")
        c_date, c_time = st.columns(2)
        new_date = c_date.date_input("Tanggal pengamatan", value=date.today(), key="crud_new_date")
        new_time = c_time.time_input("Jam pengamatan", value=datetime_time(hour=datetime.now().hour, minute=0), key="crud_new_time")
        c_car, c_bus, c_truck = st.columns(3)
        new_car = c_car.number_input("Jumlah mobil", min_value=0, max_value=100000, value=0, step=1, key="crud_new_car")
        new_bus = c_bus.number_input("Jumlah bus", min_value=0, max_value=100000, value=0, step=1, key="crud_new_bus")
        new_truck = c_truck.number_input("Jumlah truk", min_value=0, max_value=100000, value=0, step=1, key="crud_new_truck")
        c_duration, c_speed = st.columns(2)
        new_duration = c_duration.number_input("Durasi pengamatan (detik)", min_value=0.0, value=0.0, step=1.0, key="crud_new_duration")
        new_speed = c_speed.number_input("Rata-rata kecepatan (km/jam; 0 jika belum ada)", min_value=0.0, value=0.0, step=1.0, key="crud_new_speed")
        new_density = st.selectbox("Kategori kepadatan", ["SEPI", "SEDANG", "PADAT", "TIDAK DIKETAHUI"], key="crud_new_density")
        create_submitted = st.form_submit_button("➕ Simpan catatan baru", use_container_width=True)
    if create_submitted:
        if not new_filename.strip():
            st.error("Nama video/sumber data tidak boleh kosong.")
        else:
            created_id = create_manual_session(
                new_filename.strip(), datetime.combine(new_date, new_time).isoformat(timespec="minutes"),
                int(new_car), int(new_bus), int(new_truck), float(new_duration),
                float(new_speed), new_density,
            )
            st.success(f"Catatan baru berhasil ditambahkan dengan ID {created_id}.")
            st.rerun()

# UPDATE
with st.expander("3. Update — Ubah catatan monitoring", expanded=False):
    if crud_history.empty:
        st.info("Belum ada catatan yang dapat diubah.")
    else:
        edit_ids = crud_history["id"].astype(int).tolist()
        selected_edit_id = st.selectbox(
            "Pilih ID catatan yang akan diubah", edit_ids,
            format_func=lambda value: f"ID {value} — {crud_history.loc[crud_history['id'] == value, 'filename'].iloc[0]}",
            key="crud_edit_id",
        )
        edit_row = crud_history.loc[crud_history["id"] == selected_edit_id].iloc[0]
        try:
            edit_dt = pd.to_datetime(edit_row["observed_at"]).to_pydatetime()
        except Exception:
            edit_dt = datetime.now()
        with st.form("crud_update_form"):
            edit_filename = st.text_input("Nama video / sumber data", value=str(edit_row["filename"]))
            e_date, e_time = st.columns(2)
            edit_date = e_date.date_input("Tanggal pengamatan", value=edit_dt.date(), key=f"crud_edit_date_{selected_edit_id}")
            edit_time = e_time.time_input("Jam pengamatan", value=edit_dt.time().replace(second=0, microsecond=0), key=f"crud_edit_time_{selected_edit_id}")
            e_car, e_bus, e_truck = st.columns(3)
            edit_car = e_car.number_input("Jumlah mobil", min_value=0, max_value=100000, value=int(edit_row["car"]), step=1, key=f"crud_edit_car_{selected_edit_id}")
            edit_bus = e_bus.number_input("Jumlah bus", min_value=0, max_value=100000, value=int(edit_row["bus"]), step=1, key=f"crud_edit_bus_{selected_edit_id}")
            edit_truck = e_truck.number_input("Jumlah truk", min_value=0, max_value=100000, value=int(edit_row["truck"]), step=1, key=f"crud_edit_truck_{selected_edit_id}")
            e_duration, e_speed = st.columns(2)
            old_duration = float(edit_row["duration_seconds"]) if pd.notna(edit_row["duration_seconds"]) else 0.0
            old_speed = float(edit_row["average_speed_kmh"]) if pd.notna(edit_row["average_speed_kmh"]) else 0.0
            edit_duration = e_duration.number_input("Durasi pengamatan (detik)", min_value=0.0, value=old_duration, step=1.0, key=f"crud_edit_duration_{selected_edit_id}")
            edit_speed = e_speed.number_input("Rata-rata kecepatan (km/jam; 0 jika belum ada)", min_value=0.0, value=old_speed, step=1.0, key=f"crud_edit_speed_{selected_edit_id}")
            density_options = ["SEPI", "SEDANG", "PADAT", "TIDAK DIKETAHUI"]
            old_density = str(edit_row.get("density_label") or "TIDAK DIKETAHUI")
            density_index = density_options.index(old_density) if old_density in density_options else 3
            edit_density = st.selectbox("Kategori kepadatan", density_options, index=density_index, key=f"crud_edit_density_{selected_edit_id}")
            update_submitted = st.form_submit_button("💾 Simpan perubahan", use_container_width=True)
        if update_submitted:
            if not edit_filename.strip():
                st.error("Nama video/sumber data tidak boleh kosong.")
            else:
                update_monitoring_session(
                    selected_edit_id, edit_filename.strip(),
                    datetime.combine(edit_date, edit_time).isoformat(timespec="minutes"),
                    int(edit_car), int(edit_bus), int(edit_truck), float(edit_duration),
                    float(edit_speed), edit_density,
                )
                st.success(f"Catatan ID {selected_edit_id} berhasil diperbarui.")
                st.rerun()

# DELETE
with st.expander("4. Delete — Hapus catatan monitoring", expanded=False):
    if crud_history.empty:
        st.info("Belum ada catatan yang dapat dihapus.")
    else:
        delete_ids = crud_history["id"].astype(int).tolist()
        selected_delete_id = st.selectbox(
            "Pilih ID catatan yang akan dihapus", delete_ids,
            format_func=lambda value: f"ID {value} — {crud_history.loc[crud_history['id'] == value, 'filename'].iloc[0]}",
            key="crud_delete_id",
        )
        delete_row = crud_history.loc[crud_history["id"] == selected_delete_id].iloc[0]
        st.warning(
            f"Catatan yang dipilih: {delete_row['filename']} | "
            f"{delete_row['observed_at']} | Total {int(delete_row['total_melintas'])} kendaraan. "
            "Menghapus sesi juga akan menghapus event kendaraan dan kecepatan yang terkait."
        )
        confirm_delete = st.checkbox("Saya yakin ingin menghapus catatan ini", key="crud_confirm_delete")
        if st.button("🗑️ Hapus catatan terpilih", type="primary", disabled=not confirm_delete, key="crud_delete_button"):
            delete_monitoring_session(selected_delete_id)
            st.success(f"Catatan ID {selected_delete_id} dan data terkait berhasil dihapus.")
            st.rerun()

st.divider()
st.header("🗂️ Riwayat dan Analisis Historis")
st.caption(
    "Setiap video yang selesai diproses disimpan sebagai sesi pengamatan. "
    "Data kendaraan dan kecepatan digunakan untuk membandingkan kondisi lalu lintas "
    "berdasarkan jam dan tanggal."
)

# Batas interpretasi kecepatan dapat disesuaikan dengan kondisi jalan yang diamati.
with st.expander("⚙️ Pengaturan kategori kondisi lalu lintas", expanded=False):
    speed_jam_max = st.number_input(
        "Kecepatan maksimum kategori macet (km/jam)",
        min_value=1.0, max_value=100.0, value=20.0, step=1.0,
        key="history_speed_jam_max",
    )
    speed_lancar_min = st.number_input(
        "Kecepatan minimum kategori lancar (km/jam)",
        min_value=2.0, max_value=150.0, value=40.0, step=1.0,
        key="history_speed_lancar_min",
    )
    if speed_lancar_min <= speed_jam_max:
        st.warning("Batas lancar harus lebih besar daripada batas macet.")

try:
    history_df = load_history()

    if history_df.empty:
        st.info("Belum ada riwayat tersimpan. Jalankan monitoring video terlebih dahulu.")
    else:
        history_df["waktu_pengamatan"] = pd.to_datetime(
            history_df["observed_at"], errors="coerce"
        )
        history_df = history_df.dropna(subset=["waktu_pengamatan"]).copy()
        history_df["tanggal"] = history_df["waktu_pengamatan"].dt.strftime("%Y-%m-%d")
        history_df["jam_mulai"] = history_df["waktu_pengamatan"].dt.strftime("%H:%M")

        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Sesi tersimpan", len(history_df))
        h2.metric("Total mobil", int(history_df["car"].sum()))
        h3.metric("Total bus", int(history_df["bus"].sum()))
        h4.metric("Total truk", int(history_df["truck"].sum()))
        h5.metric("Total kendaraan", int(history_df["total_melintas"].sum()))

        # Ambil data event kendaraan yang melintasi garis hitung.
        event_history = load_event_history()
        if not event_history.empty:
            event_history["waktu_pengamatan"] = (
                pd.to_datetime(event_history["observed_at"], errors="coerce")
                + pd.to_timedelta(event_history["waktu_detik"], unit="s")
            )
            event_history = event_history.dropna(subset=["waktu_pengamatan"]).copy()
            event_history["tanggal"] = event_history["waktu_pengamatan"].dt.strftime("%Y-%m-%d")
            event_history["jam"] = event_history["waktu_pengamatan"].dt.hour
            event_history["label_jam"] = event_history["jam"].map(lambda x: f"{x:02d}:00")
            event_history["waktu_per_jam"] = event_history["waktu_pengamatan"].dt.floor("h")

            st.subheader("1. Perbandingan jumlah kendaraan berdasarkan jam")
            hourly_chart = (
                event_history.groupby(["label_jam", "kelas"])
                .size()
                .unstack(fill_value=0)
                .reindex(
                    [f"{hour:02d}:00" for hour in range(24)],
                    fill_value=0,
                )
                .reindex(columns=["car", "bus", "truck"], fill_value=0)
            )
            hourly_chart.columns = ["Mobil", "Bus", "Truk"]
            st.bar_chart(hourly_chart)
            st.caption(
                "Grafik menggabungkan seluruh tanggal pengamatan berdasarkan jam. "
                "Contoh: seluruh kendaraan yang tercatat pukul 08.00–08.59 dibandingkan."
            )

            st.subheader("2. Perbandingan jumlah kendaraan per hari")
            daily_chart = (
                event_history.groupby(["tanggal", "kelas"])
                .size()
                .unstack(fill_value=0)
                .reindex(columns=["car", "bus", "truck"], fill_value=0)
            )
            daily_chart.columns = ["Mobil", "Bus", "Truk"]
            # Tampilkan juga tanggal tanpa event sebagai nol agar selisih harian berurutan.
            all_dates = pd.date_range(
                event_history["waktu_pengamatan"].min().normalize(),
                event_history["waktu_pengamatan"].max().normalize(),
                freq="D",
            ).strftime("%Y-%m-%d")
            daily_chart = daily_chart.reindex(all_dates, fill_value=0)
            st.line_chart(daily_chart)

            st.subheader("3. Selisih jumlah kendaraan dibanding hari sebelumnya")
            daily_delta = daily_chart.diff().fillna(0).astype(int)
            daily_delta.columns = [
                "Selisih mobil", "Selisih bus", "Selisih truk"
            ]
            daily_delta["Selisih total"] = daily_delta.sum(axis=1)
            st.dataframe(daily_delta, use_container_width=True)
            st.caption(
                "Angka positif berarti jumlah kendaraan meningkat, angka negatif "
                "berarti menurun, dan nol berarti tidak berubah dibanding hari sebelumnya."
            )

            st.subheader("4. Perbandingan jumlah truk dengan kendaraan lain")
            hourly_relation = (
                event_history.assign(
                    kelompok=event_history["kelas"].map({
                        "truck": "Truk", "car": "Mobil", "bus": "Bus"
                    })
                )
                .pivot_table(
                    index="label_jam", columns="kelompok",
                    values="track_id", aggfunc="count", fill_value=0
                )
                .reindex([f"{hour:02d}:00" for hour in range(24)], fill_value=0)
            )
            for column in ["Truk", "Mobil", "Bus"]:
                if column not in hourly_relation.columns:
                    hourly_relation[column] = 0
            hourly_relation["Kendaraan lain"] = (
                hourly_relation["Mobil"] + hourly_relation["Bus"]
            )
            st.line_chart(hourly_relation[["Truk", "Kendaraan lain"]])

            daily_relation = (
                event_history.assign(
                    kelompok=event_history["kelas"].map({
                        "truck": "Truk", "car": "Mobil", "bus": "Bus"
                    })
                )
                .pivot_table(
                    index="tanggal", columns="kelompok",
                    values="track_id", aggfunc="count", fill_value=0
                )
            )
            for column in ["Truk", "Mobil", "Bus"]:
                if column not in daily_relation.columns:
                    daily_relation[column] = 0
            daily_relation["Kendaraan lain"] = (
                daily_relation["Mobil"] + daily_relation["Bus"]
            )
            daily_relation = daily_relation.reindex(all_dates, fill_value=0)
            st.subheader("Perbandingan truk dan kendaraan lain per hari")
            st.line_chart(daily_relation[["Truk", "Kendaraan lain"]])
            st.caption(
                "Kendaraan lain pada aplikasi ini berarti mobil dan bus, karena "
                "model YOLO yang digunakan hanya mendeteksi kelas car, bus, dan truck."
            )

            with st.expander("Lihat catatan kendaraan yang tersimpan"):
                event_display = event_history[
                    ["waktu_pengamatan", "track_id", "kelas", "confidence", "frame"]
                ].copy()
                event_display.columns = [
                    "Waktu tercatat", "ID kendaraan", "Jenis kendaraan",
                    "Confidence", "Frame"
                ]
                st.dataframe(event_display, use_container_width=True, hide_index=True)

            st.download_button(
                "⬇️ Unduh rekap kendaraan harian CSV",
                daily_chart.to_csv(index=True).encode("utf-8-sig"),
                file_name="rekap_kendaraan_harian.csv",
                mime="text/csv",
            )
        else:
            st.info(
                "Belum ada kendaraan yang tercatat melintasi garis hitung. "
                "Grafik jumlah kendaraan akan terisi setelah ada event."
            )

        st.subheader("5. Analisis kecepatan rata-rata dan kondisi lalu lintas")
        speed_history = load_speed_history()

        if not speed_history.empty:
            speed_history["waktu_pengamatan"] = (
                pd.to_datetime(speed_history["observed_at"], errors="coerce")
                + pd.to_timedelta(speed_history["waktu_detik"], unit="s")
            )
            speed_history = speed_history.dropna(
                subset=["waktu_pengamatan", "speed_kmh"]
            ).copy()
            speed_history["tanggal"] = speed_history["waktu_pengamatan"].dt.strftime("%Y-%m-%d")
            speed_history["jam"] = speed_history["waktu_pengamatan"].dt.hour
            speed_history["label_jam"] = speed_history["jam"].map(lambda x: f"{x:02d}:00")
            speed_history["waktu_per_jam"] = speed_history["waktu_pengamatan"].dt.floor("h")

            avg_speed = speed_history["speed_kmh"].mean()
            st.metric("Rata-rata kecepatan seluruh pengamatan", f"{avg_speed:.2f} km/jam")

            if speed_lancar_min > speed_jam_max:
                if avg_speed < speed_jam_max:
                    condition = "MACET"
                    explanation = "Kecepatan rata-rata rendah. Kondisi ini mengindikasikan lalu lintas padat atau macet."
                elif avg_speed < speed_lancar_min:
                    condition = "PADAT / MELAMBAT"
                    explanation = "Kecepatan berada di antara batas macet dan lancar."
                else:
                    condition = "LANCAR"
                    explanation = "Kecepatan rata-rata relatif tinggi sehingga lalu lintas terindikasi lancar."
                st.markdown(f"**Kondisi berdasarkan ambang kecepatan: {condition}**")
                st.write(explanation)
            else:
                st.warning("Kategori kondisi lalu lintas belum dapat dihitung karena batas kecepatan tidak valid.")

            st.subheader("Rata-rata kecepatan berdasarkan jam")
            speed_hourly = (
                speed_history.groupby("label_jam")["speed_kmh"]
                .mean()
                .reindex([f"{hour:02d}:00" for hour in range(24)])
            )
            st.line_chart(speed_hourly)
            st.caption(
                "Jam dengan kecepatan rata-rata rendah dapat menjadi indikasi kemacetan. "
                "Jam tanpa kendaraan yang melewati kedua garis kalibrasi tidak memiliki data kecepatan."
            )

            st.subheader("Rata-rata kecepatan berdasarkan tanggal")
            speed_daily = speed_history.groupby("tanggal")["speed_kmh"].mean()
            st.line_chart(speed_daily)

            st.subheader("Kondisi lalu lintas per jam")
            hourly_speed_condition = speed_hourly.dropna().rename(
                "Kecepatan rata-rata (km/jam)"
            ).to_frame()
            hourly_speed_condition["Kondisi"] = hourly_speed_condition[
                "Kecepatan rata-rata (km/jam)"
            ].apply(
                lambda value: (
                    "Macet" if value < speed_jam_max
                    else ("Padat / melambat" if value < speed_lancar_min else "Lancar")
                ) if speed_lancar_min > speed_jam_max else "Batas tidak valid"
            )
            st.dataframe(hourly_speed_condition, use_container_width=True)

            st.subheader("6. Hubungan jumlah truk dengan kecepatan rata-rata")
            # Gabungkan jumlah kendaraan dan pengukuran kecepatan pada jam pengamatan yang sama.
            if not event_history.empty:
                hourly_vehicle_counts = (
                    event_history.assign(
                        kelompok=event_history["kelas"].map({
                            "truck": "Jumlah truk",
                            "car": "Jumlah mobil",
                            "bus": "Jumlah bus",
                        })
                    )
                    .pivot_table(
                        index="waktu_per_jam", columns="kelompok",
                        values="track_id", aggfunc="count", fill_value=0
                    )
                )
                for column in ["Jumlah truk", "Jumlah mobil", "Jumlah bus"]:
                    if column not in hourly_vehicle_counts.columns:
                        hourly_vehicle_counts[column] = 0
                hourly_vehicle_counts["Jumlah kendaraan lain"] = (
                    hourly_vehicle_counts["Jumlah mobil"]
                    + hourly_vehicle_counts["Jumlah bus"]
                )
                hourly_speed_mean = (
                    speed_history.groupby("waktu_per_jam")["speed_kmh"]
                    .mean().rename("Kecepatan rata-rata (km/jam)")
                )
                relation_df = hourly_vehicle_counts.join(
                    hourly_speed_mean, how="inner"
                ).dropna()

                if not relation_df.empty:
                    st.line_chart(
                        relation_df[
                            ["Jumlah truk", "Jumlah kendaraan lain",
                             "Kecepatan rata-rata (km/jam)"]
                        ]
                    )
                    st.dataframe(relation_df, use_container_width=True)

                    if len(relation_df) >= 2 and relation_df["Jumlah truk"].nunique() > 1:
                        corr_truck_speed = relation_df["Jumlah truk"].corr(
                            relation_df["Kecepatan rata-rata (km/jam)"]
                        )
                        st.metric(
                            "Korelasi jumlah truk dan kecepatan",
                            f"{corr_truck_speed:.2f}"
                        )
                        if corr_truck_speed < -0.3:
                            st.write(
                                "Interpretasi: pada data yang tercatat, jam dengan jumlah "
                                "truk lebih banyak cenderung memiliki kecepatan rata-rata lebih rendah."
                            )
                        elif corr_truck_speed > 0.3:
                            st.write(
                                "Interpretasi: pada data yang tercatat, jumlah truk dan "
                                "kecepatan rata-rata cenderung meningkat bersama."
                            )
                        else:
                            st.write(
                                "Interpretasi: hubungan linear antara jumlah truk dan "
                                "kecepatan rata-rata terlihat lemah."
                            )
                    else:
                        st.info(
                            "Korelasi membutuhkan minimal dua jam pengamatan dengan "
                            "jumlah truk yang bervariasi."
                        )

                    st.scatter_chart(
                        relation_df.reset_index(),
                        x="Jumlah truk",
                        y="Kecepatan rata-rata (km/jam)",
                    )
                else:
                    st.info(
                        "Belum ada jam pengamatan yang memiliki data jumlah kendaraan "
                        "dan data kecepatan secara bersamaan."
                    )
            else:
                st.info("Data jumlah kendaraan belum tersedia untuk dibandingkan dengan kecepatan.")

            st.subheader("Rata-rata kecepatan berdasarkan jenis kendaraan")
            speed_by_class = speed_history.groupby("kelas")["speed_kmh"].mean()
            st.bar_chart(speed_by_class)

            st.download_button(
                "⬇️ Unduh seluruh data kecepatan CSV",
                speed_history.to_csv(index=False).encode("utf-8-sig"),
                file_name="riwayat_kecepatan.csv",
                mime="text/csv",
            )
        else:
            st.info(
                "Data kecepatan historis belum tersedia. Isi jarak nyata antara "
                "garis A dan B, lalu proses video yang memiliki kendaraan melintasi "
                "kedua garis tersebut."
            )

        st.subheader("7. Riwayat tingkat kepadatan per sesi")
        density_columns = [
            "waktu_pengamatan", "filename", "density_label", "total_melintas"
        ]
        if "density_label" in history_df.columns:
            density_history = history_df[density_columns].rename(columns={
                "waktu_pengamatan": "Waktu pengamatan",
                "filename": "Nama video",
                "density_label": "Kepadatan akhir sesi",
                "total_melintas": "Total kendaraan melintas",
            })
            st.dataframe(density_history, use_container_width=True, hide_index=True)
        else:
            st.info("Kolom kepadatan belum tersedia pada database.")

        st.caption(
            "Catatan: kategori macet, padat, dan lancar di atas merupakan interpretasi "
            "berdasarkan ambang kecepatan yang dapat diubah. Hasil dipengaruhi kalibrasi "
            "jarak, sudut kamera, pencahayaan, dan akurasi tracking. Korelasi jumlah truk "
            "dengan kecepatan bukan bukti bahwa truk menjadi satu-satunya penyebab kemacetan."
        )

        st.subheader("8. Tabel seluruh riwayat pengamatan")
        display_columns = [
            "filename", "waktu_pengamatan", "total_melintas",
            "car", "bus", "truck", "average_speed_kmh", "duration_seconds"
        ]
        if "density_label" in history_df.columns:
            display_columns.append("density_label")
        display_history = history_df[display_columns].rename(columns={
            "filename": "Nama video",
            "waktu_pengamatan": "Waktu pengamatan",
            "total_melintas": "Total melintas",
            "car": "Mobil",
            "bus": "Bus",
            "truck": "Truk",
            "average_speed_kmh": "Rata-rata kecepatan (km/jam)",
            "duration_seconds": "Durasi video (detik)",
            "density_label": "Kepadatan akhir sesi",
        })
        st.dataframe(display_history, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Unduh seluruh riwayat monitoring CSV",
            history_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="trafficvision_history.csv",
            mime="text/csv",
        )

except Exception as history_error:
    st.error(f"Riwayat belum dapat ditampilkan: {history_error}")


st.divider()
st.caption(
    "TrafficVision • Prototipe analisis video. Estimasi kecepatan memerlukan "
    "kalibrasi jarak nyata dan dipengaruhi perspektif kamera, pencahayaan, "
    "occlusion, serta kualitas tracking/model."
)
