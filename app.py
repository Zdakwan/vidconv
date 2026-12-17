from __future__ import annotations

from collections import Counter, deque
import io
import math
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from threading import Lock, Thread

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitAPIException

try:
    import av
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer
except ImportError:
    av = None
    RTCConfiguration = None
    VideoProcessorBase = object
    WebRtcMode = None
    webrtc_streamer = None

from src.config import CLASS_NAMES, IMAGE_EXTENSIONS, MODELS_DIR, RAW_DATASET_DIR, RUNS_DIR
from src.detector import ProductDetector, draw_overlay
from src.tracker import CentroidTracker, LineCounter


MODEL_CANDIDATES = [
    MODELS_DIR / "best.pt",
    RUNS_DIR / "beverage_yolov8n" / "weights" / "best.pt",
]
DEFAULT_MODEL_PATH = next((path for path in MODEL_CANDIDATES if path.exists()), MODEL_CANDIDATES[0])
DEFAULT_ICE_SERVERS = [{"urls": ["stun:stun.l.google.com:19302"]}]

MODE_UPLOAD = "Upload gambar / folder"
MODE_BROWSER = "Browser camera - Streamlit Cloud"
MODE_OPENCV = "OpenCV camera - local runtime"

MAX_IMAGES_PER_BATCH = 300


def _streamlit_version() -> tuple[int, int]:
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except ValueError:
        return 0, 0


STRETCH = {"width": "stretch"} if _streamlit_version() >= (1, 50) else {"use_container_width": True}


@dataclass
class SnapshotTrack:
    track_id: int
    centroid: tuple[int, int]


def unknown_log_row(unknown: dict, source: str | None = None) -> dict:
    ood_val = unknown.get("ood_score")
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "confidence": round(float(unknown.get("confidence", 0.0)), 3),
        "ood_score": round(float(ood_val), 3) if ood_val is not None else None,
        "reason": unknown.get("reason", "-"),
        "area": int(unknown.get("area", 0)),
        "aspect_ratio": round(float(unknown.get("aspect_ratio", 0.0)), 3),
    }
    if source is not None:
        row = {"file": source, **row}
    return row


def get_ice_servers() -> list[dict]:
    try:
        servers = st.secrets.get("ice_servers")
    except Exception:
        servers = None
    return [dict(item) for item in servers] if servers else DEFAULT_ICE_SERVERS


def init_state(class_names: list[str]) -> None:
    st.session_state.setdefault("running", False)
    st.session_state.setdefault("tracker", CentroidTracker())
    st.session_state.setdefault("counter", LineCounter(class_names))
    st.session_state.setdefault("product_logs", [])
    st.session_state.setdefault("counted_track_ids", set())
    st.session_state.setdefault("track_hits", {})
    st.session_state.setdefault("recent_counted", {})
    st.session_state.setdefault("unknown_logs", [])
    st.session_state.setdefault("chart_rows", [])
    st.session_state.setdefault("upload_results", None)


def reset_runtime(class_names: list[str]) -> None:
    st.session_state.tracker = CentroidTracker()
    st.session_state.counter = LineCounter(class_names)
    st.session_state.product_logs = []
    st.session_state.counted_track_ids = set()
    st.session_state.track_hits = {}
    st.session_state.recent_counted = {}
    st.session_state.unknown_logs = []
    st.session_state.chart_rows = []
    st.session_state.upload_results = None


@st.cache_resource(show_spinner="Memuat model YOLO...")
def load_detector(model_path: str, class_names: tuple[str, ...], _mtime: float = 0.0):
    import importlib, src.detector as _dm
    return importlib.reload(_dm).ProductDetector(model_path, list(class_names))


def resolve_model_path(raw_path: str) -> Path:
    path = Path(raw_path.strip()).expanduser() if raw_path.strip() else DEFAULT_MODEL_PATH
    if not path.is_absolute():
        base_dir = Path(__file__).resolve().parent
        path = (base_dir / path).resolve()
    return path



PRODUCER_MAP = {
    "Kapal_Api": "PT Santos Jaya Abadi",
    "Good_Day": "PT Santos Jaya Abadi",
    "Energen": "PT Mayora Indah Tbk",
    "Torabika": "PT Mayora Indah Tbk",
    "Kopi_Luwak": "PT Java Prima Abadi",
    "Luwak_White_Coffe": "PT Java Prima Abadi",
    "Indocafe": "PT Sari Incofood Corporation",
    "Maxtea": "PT Sari Incofood Corporation",
}
SACHET_WEIGHT_GRAM = 2.0  # Asumsi 2 gram (0,002 kg) per sachet sesuai Bab II.3 Proposal EPR-Lens

def sidebar() -> dict:
    st.sidebar.header("Konfigurasi")
    input_mode = st.sidebar.radio("Mode input", [MODE_UPLOAD, MODE_BROWSER, MODE_OPENCV])

    _mode_presets = {
        "Upload gambar / folder": (0.45, 0.50),
        "Browser camera - Streamlit Cloud": (0.72, 0.55),
        "OpenCV camera - local runtime": (0.70, 0.55),
    }
    _preset_conf, _preset_ood = _mode_presets.get(input_mode, (0.45, 0.50))
    if st.session_state.get("_last_input_mode") != input_mode:
        st.session_state["_last_input_mode"] = input_mode
        st.session_state["conf_slider"] = _preset_conf
        st.session_state["ood_slider"] = _preset_ood

    _model_candidates = sorted(
        [str(p) for p in Path("models").glob("*.onnx")]
        + [str(p) for p in Path("models").glob("*.pt")]
    )
    if not _model_candidates:
        _model_candidates = [str(DEFAULT_MODEL_PATH)]
    _pilihan_model = st.sidebar.selectbox(
        "Pilih Model YOLO",
        options=_model_candidates + ["Input path manual..."],
        index=0,
        help="Pilih bobot model inferensi: best.onnx (lebih cepat di CPU/real-time) atau best.pt (PyTorch standar).",
    )
    if _pilihan_model == "Input path manual...":
        model_path_str = st.sidebar.text_input("Path model YOLO", value=str(DEFAULT_MODEL_PATH))
    else:
        model_path_str = _pilihan_model
    confidence = st.sidebar.slider(
        "Confidence threshold",
        0.05,
        0.95,
        0.25,
        0.05,
        help="Batas minimum tingkat keyakinan model YOLOv8n (0.05–0.95) untuk menerima deteksi merek sachet. Nilai lebih rendah mendeteksi kemasan buram/miring, nilai lebih tinggi mengurangi salah deteksi.",
        key="conf_slider",
    )

    
    _mode_presets = {
        "Upload gambar / folder": (0.45, 0.50),
        "Browser camera - Streamlit Cloud": (0.72, 0.55),
        "OpenCV camera - local runtime": (0.70, 0.55),
    }
    _preset_conf, _preset_ood = _mode_presets.get(input_mode, (0.45, 0.50))
    if st.session_state.get("_last_input_mode") != input_mode:
        st.session_state["_last_input_mode"] = input_mode
        st.session_state["conf_slider"] = _preset_conf
        st.session_state["ood_slider"] = _preset_ood

    min_area = st.sidebar.number_input("Minimum area bbox", min_value=100, max_value=100_000, value=1_500, step=100)
    use_ood = st.sidebar.checkbox("Aktifkan OOD Guard", value=True)
    ood_threshold = st.sidebar.slider(
        "OOD threshold",
        0.10,
        0.95,
        0.60,
        0.01,
        help="Ambang batas penyaring objek asing (OOD Guard berbasis embedding MobileNetV3-small). Objek dengan skor kemiripan di bawah batas ini ditolak sebagai Unknown agar benda luar daftar tidak ikut terhitung.",
        key="ood_slider",
    )
    open("ood_thresh.txt", "w", encoding="utf-8").write(f"{ood_threshold:.2f}")
    line_position = 55
    camera_index = 0
    if input_mode != MODE_UPLOAD:
        line_position = st.sidebar.slider("Posisi garis counting (%)", 10, 90, 55, 1)
    if input_mode == MODE_OPENCV:
        camera_index = int(st.sidebar.number_input("Camera index", min_value=0, max_value=10, value=0, step=1))
    return {
        "mode": input_mode,
        "model_path": resolve_model_path(model_path_str),
        "confidence": float(confidence),
        "line_position": int(line_position),
        "min_area": int(min_area),
        "use_ood": use_ood,
        "ood_threshold": float(ood_threshold),
        "camera_index": camera_index,
    }


def render_state_metrics(counts: dict[str, int], unknown_count: int) -> None:
    total_known = sum(counts.values())
    total_all = total_known + unknown_count
    error_rate = (unknown_count / total_all) if total_all else 0.0
    total_weight_kg = (total_known * SACHET_WEIGHT_GRAM) / 1000.0
    fps_now = st.session_state.get("live_fps", 0.0)

    cols = st.columns(5)
    cols[0].metric("Total produk", f"{total_known} unit")
    cols[1].metric("Estimasi bobot", f"{total_weight_kg:.3f} kg", help="Konversi rata-rata 2 gram (0,002 kg) per sachet sesuai Bab II.3 Proposal EPR-Lens")
    cols[2].metric("Unknown (OOD)", f"{unknown_count} unit")
    cols[3].metric("Kecepatan", f"{fps_now:.1f} FPS" if fps_now > 0 else "Siap")
    cols[4].metric("Rasio Unknown", f"{error_rate:.2%}")

    if counts:
        count_cols = st.columns(min(len(counts), 4))
        for idx, (name, value) in enumerate(counts.items()):
            w_gram = value * SACHET_WEIGHT_GRAM
            count_cols[idx % len(count_cols)].metric(name, f"{value} unit", f"{w_gram:.0f} g")

        producer_totals: dict[str, int] = {}
        for brand, qty in counts.items():
            pt = PRODUCER_MAP.get(brand, "Produsen Lainnya")
            producer_totals[pt] = producer_totals.get(pt, 0) + qty
        st.caption("Rekap Ketertelusuran EPR per Produsen FMCG (4 PT)")
        pt_cols = st.columns(len(producer_totals))
        for idx, (pt_name, pt_qty) in enumerate(producer_totals.items()):
            pt_cols[idx].metric(pt_name, f"{pt_qty} unit", f"{(pt_qty * SACHET_WEIGHT_GRAM)/1000.0:.3f} kg")


def render_metrics() -> None:
    counter: LineCounter = st.session_state.counter
    render_state_metrics(counter.counts, counter.unknown_count)


def render_product_logs(logs: list[dict], show_download: bool = False) -> None:
    if logs:
        enriched_logs = [
            {
                **row,
                "produsen_fmcg": PRODUCER_MAP.get(row.get("class_name", row.get("label", "")), {"Energen":"PT Mayora Indah Tbk","Torabika":"PT Mayora Indah Tbk","Kapal_Api":"PT Santos Jaya Abadi","Good_Day":"PT Santos Jaya Abadi","Indocafe":"PT Sari Incofood Corporation","Kopi_Luwak":"PT Java Prima Abadi","Luwak_White_Coffe":"PT Java Prima Abadi","Maxtea":"PT Sari Incofood Corporation"}.get(str(row.get("class_name", row.get("label", ""))).strip(), "Lainnya")),
                "estimasi_bobot_gram": SACHET_WEIGHT_GRAM,
            }
            for row in logs
        ]
        df = pd.DataFrame(enriched_logs[-50:])
        st.dataframe(df, hide_index=True, **STRETCH)
        if show_download:
            st.download_button(
                "Download Laporan EPR-ESG (CSV)",
                pd.DataFrame(enriched_logs).to_csv(index=False).encode("utf-8"),
                file_name=f"data_produk_{datetime.now():%Y%m%d_%H%M%S}.csv",
                mime="text/csv",
                key="dl_prod_csv",
            )
    else:
        st.info("Belum ada data produk tercatat.")


def record_detected_products(tracks, detections: list[dict], line_y: int, counts_before: dict[str, int]) -> None:
    counter: LineCounter = st.session_state.counter
    counted_ids: set[int] = st.session_state.counted_track_ids
    recent_counted: dict[str, tuple[int, int, float]] = st.session_state.recent_counted
    cls_votes: dict[int, deque] = st.session_state.setdefault("track_cls_votes", {})
    det_by_centroid = {d["centroid"]: d for d in detections if d.get("class_name") != "unknown"}
    now = time.time()

    delta_by_cls = {
        cls_name: counter.counts[cls_name] - counts_before.get(cls_name, 0)
        for cls_name in counter.counts
        if counter.counts[cls_name] > counts_before.get(cls_name, 0)
    }

    for track in tracks:
        det = det_by_centroid.get(track.centroid)
        if det is None:
            continue

        tid = int(track.track_id)
        cls_name = str(det["class_name"])
        cx, cy = track.centroid

        # Lapis 2: Jendela voting (3 dari 8 frame terakhir, tidak pernah reset oleh 1 frame kedip)
        hist = cls_votes.setdefault(tid, deque(maxlen=8))
        hist.append(cls_name)
        top_cls, top_count = Counter(hist).most_common(1)[0]

        if tid in counted_ids:
            continue

        prev_pos = recent_counted.get(top_cls)
        is_duplicate_pos = (
            prev_pos is not None
            and (now - prev_pos[2]) < 2.0
            and math.hypot(cx - prev_pos[0], cy - prev_pos[1]) < 110.0
        )

        crossed_new = delta_by_cls.get(top_cls, 0) > 0
        voted_new = (top_count >= 3) and (not is_duplicate_pos)

        if not (crossed_new or voted_new):
            continue

        counted_ids.add(tid)
        recent_counted[top_cls] = (cx, cy, now)

        if crossed_new:
            delta_by_cls[top_cls] -= 1
        elif top_cls in counter.counts:
            counter.counts[top_cls] += 1

        ood_val = det.get("ood_score")
        st.session_state.product_logs.append({
            "waktu": datetime.now().strftime("%H:%M:%S"),
            "id_objek": tid,
            "merek": top_cls,
            "confidence": round(float(det.get("confidence", 0.0)), 3),
            "ood_score": round(float(ood_val), 3) if ood_val is not None else None,
            "posisi_y": int(cy),
        })
        st.session_state.product_logs = st.session_state.product_logs[-200:]

    for cls_name, leftover in delta_by_cls.items():
        if leftover > 0 and cls_name in counter.counts:
            counter.counts[cls_name] = max(0, counter.counts[cls_name] - leftover)

def render_logs(logs: list[dict]) -> None:
    if logs:
        st.dataframe(pd.DataFrame(logs[-50:]), hide_index=True, **STRETCH)
    else:
        st.info("Belum ada objek unknown.")


def render_model_missing() -> None:
    st.warning(
        "Model belum ditemukan. Jalankan training di Colab, salin best.pt ke models/best.pt, "
        "lalu deploy via GitHub/Streamlit Cloud."
    )
    st.code(
        "python -m src.dataset_generator --samples-per-class 200\n"
        "python train_yolo.py --data generated_dataset/dataset.yaml --epochs 80 --batch 8\n"
        "mkdir -p models\n"
        "cp runs/beverage_yolov8n/weights/best.pt models/best.pt",
        language="bash",
    )


def is_image_name(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in IMAGE_EXTENSIONS


def infer_expected_class(relative_path: str, class_names: list[str]) -> str | None:
    lookup = {name.lower(): name for name in class_names}
    path = PurePosixPath(relative_path.replace("\\", "/"))
    for part in reversed(path.parts[:-1]):
        if part.lower() in lookup:
            return lookup[part.lower()]
    stem = path.stem.lower()
    for key in sorted(lookup, key=len, reverse=True):
        if stem.startswith(key):
            return lookup[key]
    return None


def collect_uploaded_images(uploaded_files) -> list[tuple[str, bytes]]:
    items: list[tuple[str, bytes]] = []
    for uploaded in uploaded_files or []:
        name = uploaded.name
        data = uploaded.getvalue()
        if name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    for info in archive.infolist():
                        if info.is_dir() or "__MACOSX" in info.filename or not is_image_name(info.filename):
                            continue
                        items.append((f"{name}/{info.filename}", archive.read(info)))
            except zipfile.BadZipFile:
                st.error(f"File ZIP rusak: {name}")
        elif is_image_name(name):
            items.append((name, data))
    return items


def collect_folder_images(folder: Path) -> list[tuple[str, bytes]]:
    items: list[tuple[str, bytes]] = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and is_image_name(path.name):
            items.append((path.relative_to(folder).as_posix(), path.read_bytes()))
    return items


def analyze_image(
    detector: ProductDetector,
    name: str,
    data: bytes,
    settings: dict,
    class_names: list[str],
) -> dict:
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    expected = infer_expected_class(name, class_names)
    if frame is None:
        return {"name": name, "error": "Gambar tidak dapat dibaca", "expected": expected}

    detections, unknowns = detector.detect(
        frame,
        confidence_threshold=settings["confidence"],
        min_area=settings["min_area"],
        use_ood=settings.get("use_ood", True),
        is_video=False,
    )
    known = [item for item in detections if item.get("class_name") != "unknown"]
    best = max(known, key=lambda item: float(item.get("confidence", 0.0))) if known else None
    if best is not None:
        predicted = best["class_name"]
    elif unknowns or detections:
        predicted = "unknown"
    else:
        predicted = "tidak terdeteksi"

    counts = {cls: 0 for cls in class_names}
    for item in known:
        cls_name = item.get("class_name")
        if cls_name in counts:
            counts[cls_name] += 1

    all_objs = detections if detections else unknowns
    tracks = [SnapshotTrack(idx + 1, item["centroid"]) for idx, item in enumerate(all_objs) if "centroid" in item]
    output = draw_overlay(frame, all_objs, tracks, line_y=-10)
    ok, encoded = cv2.imencode(".jpg", output)

    return {
        "name": name,
        "error": None,
        "expected": expected,
        "predicted": predicted,
        "confidence": float(best["confidence"]) if best else None,
        "counts": counts,
        "unknown_count": len(unknowns),
        "num_objects": len(known) + len(unknowns),
        "unknown_logs": [unknown_log_row(item, source=name) for item in unknowns],
        "detections": [
            {
                "kelas": item.get("class_name", "unknown"),
                "confidence": round(float(item.get("confidence", 0.0)), 3),
                "ood_score": round(float(item["ood_score"]), 3) if item.get("ood_score") is not None else None,
                "bbox": item.get("bbox"),
                "alasan_unknown": item.get("reason") or "-",
            }
            for item in all_objs
        ],
        "annotated": encoded.tobytes() if ok else None,
    }


def render_upload_results(results: list[dict], class_names: list[str]) -> None:
    valid = [item for item in results if not item["error"]]
    failed = [item for item in results if item["error"]]

    total_counts = {cls: 0 for cls in class_names}
    unknown_total = 0
    for item in valid:
        for cls, value in item["counts"].items():
            total_counts[cls] = total_counts.get(cls, 0) + value
        unknown_total += item["unknown_count"]

    st.subheader("Ringkasan")
    render_state_metrics(total_counts, unknown_total)

    summary = pd.DataFrame(
        [
            {
                "file": item["name"],
                "label folder/nama": item["expected"] or "-",
                "prediksi": item["predicted"],
                "confidence": round(item["confidence"], 3) if item["confidence"] is not None else None,
                "jumlah objek": item["num_objects"],
                "unknown": item["unknown_count"],
                "sesuai": (
                    ("?" if item["predicted"] == item["expected"] else "?") if item["expected"] else "-"
                ),
            }
            for item in valid
        ]
    )

    labeled = [item for item in valid if item["expected"]]
    if labeled:
        correct = sum(item["predicted"] == item["expected"] for item in labeled)
        st.success(
            f"Akurasi terhadap label folder/nama file: {correct}/{len(labeled)} "
            f"({correct / len(labeled):.1%})"
        )
        per_class = (
            pd.DataFrame(
                [{"kelas": item["expected"], "benar": item["predicted"] == item["expected"]} for item in labeled]
            )
            .groupby("kelas")["benar"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "benar", "count": "total"})
        )
        per_class["akurasi"] = (per_class["benar"] / per_class["total"]).map("{:.1%}".format)
        st.dataframe(per_class, **STRETCH)

    if not summary.empty:
        st.dataframe(summary, hide_index=True, **STRETCH)
        st.download_button(
            "Download hasil (CSV)",
            summary.to_csv(index=False).encode("utf-8"),
            file_name=f"hasil_deteksi_{datetime.now():%Y%m%d_%H%M%S}.csv",
            mime="text/csv",
        )
        st.bar_chart(pd.Series(total_counts, name="jumlah"))

    if failed:
        st.error("Gagal dibaca: " + ", ".join(item["name"] for item in failed))

    unknown_logs = [row for item in valid for row in item["unknown_logs"]]
    if unknown_logs:
        st.subheader("Log unknown")
        render_logs(unknown_logs)

    st.subheader("Detail per gambar")
    per_page = 12
    pages = max(1, (len(valid) + per_page - 1) // per_page)
    page = int(st.number_input("Halaman", min_value=1, max_value=pages, value=1, step=1)) if pages > 1 else 1
    grid = st.columns(3)
    for idx, item in enumerate(valid[(page - 1) * per_page : page * per_page]):
        with grid[idx % 3]:
            caption = f"{item['name']} ? {item['predicted']}"
            if item["confidence"] is not None:
                caption += f" ({item['confidence']:.2f})"
            if item["annotated"]:
                st.image(item["annotated"], caption=caption, **STRETCH)
            if item["detections"]:
                with st.expander("Detail deteksi"):
                    st.dataframe(pd.DataFrame(item["detections"]), hide_index=True, **STRETCH)


def run_upload_mode(detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
    st.markdown(
        "Unggah satu/lebih gambar bungkus produk, **pilih semua file di dalam folder** (Ctrl+A pada dialog), "
        "atau unggah **folder yang di-ZIP**. Jika gambar berada di subfolder bernama kelas "
        f"(`{', '.join(class_names)}`) atau nama filenya diawali nama kelas, app menghitung akurasinya."
    )

    source = st.radio(
        "Sumber gambar",
        ["Upload file / ZIP", "Folder di server (path lokal)"],
        horizontal=True,
    )

    items: list[tuple[str, bytes]] = []
    if source == "Upload file / ZIP":
        uploaded = st.file_uploader(
            "Pilih gambar (jpg, jpeg, png, bmp, webp) atau ZIP berisi folder gambar",
            type=sorted(ext.lstrip(".") for ext in IMAGE_EXTENSIONS) + ["zip"],
            accept_multiple_files=True,
        )
        items = collect_uploaded_images(uploaded)
    else:
        folder_text = st.text_input("Path folder gambar", value=str(RAW_DATASET_DIR))
        folder = Path(folder_text).expanduser()
        if not folder.is_absolute():
            folder = (Path(__file__).resolve().parent / folder).resolve()
        if folder.is_dir():
            items = collect_folder_images(folder)
        else:
            st.error("Folder tidak ditemukan di server.")

    if items:
        st.caption(f"{len(items)} gambar siap diproses.")
    if len(items) > MAX_IMAGES_PER_BATCH:
        st.warning(f"Hanya {MAX_IMAGES_PER_BATCH} gambar pertama yang diproses.")
        items = items[:MAX_IMAGES_PER_BATCH]

    cols = st.columns([1, 1, 4])
    process = cols[0].button("Proses deteksi", type="primary", disabled=not items)
    if cols[1].button("Hapus hasil"):
        st.session_state.upload_results = None

    if process:
        results = []
        progress = st.progress(0.0, text="Memproses gambar...")
        for idx, (name, data) in enumerate(items, start=1):
            results.append(analyze_image(detector, name, data, settings, class_names))
            progress.progress(idx / len(items), text=f"Memproses {idx}/{len(items)}: {name}")
        progress.empty()
        st.session_state.upload_results = results

    if st.session_state.upload_results:
        render_upload_results(st.session_state.upload_results, class_names)
    elif not items:
        st.info("Belum ada gambar dipilih.")


class BrowserCameraProcessor(VideoProcessorBase):
    def __init__(self, detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
        self.detector = detector
        self.settings = dict(settings)
        self.tracker = CentroidTracker()
        self.counter = LineCounter(class_names)
        self.unknown_logs: list[dict] = []
        self.chart_rows: list[dict] = []
        self.lock = Lock()

    def update_settings(self, settings: dict) -> None:
        with self.lock:
            self.settings = dict(settings)

    def recv(self, frame):
        self._webrtc_skip = getattr(self, '_webrtc_skip', 0) + 1
        if self._webrtc_skip % 4 != 1 and hasattr(self, '_last_annotated'):
            return av.VideoFrame.from_ndarray(self._last_annotated, format='bgr24')
        image = frame.to_ndarray(format="bgr24")
        with self.lock:
            settings = dict(self.settings)
        line_y = int(image.shape[0] * settings["line_position"] / 100)
        if "ood_threshold" in settings:
            self.detector._cached_ood_thresh = float(settings["ood_threshold"])
            self.detector._last_thresh_read = time.time()
        detections, unknowns = self.detector.detect(
            image,
            confidence_threshold=settings["confidence"],
            min_area=settings["min_area"],
            use_ood=settings.get("use_ood", True),
            is_video=True,
        )

        all_for_draw = list(detections) + list(unknowns)
        with self.lock:
            tracks = self.tracker.update(detections)
            self.counter.apply(tracks, line_y)
            self.unknown_logs.extend(unknown_log_row(item) for item in unknowns)
            self.unknown_logs = self.unknown_logs[-200:]
            self.chart_rows.append({**self.counter.counts, "unknown": self.counter.unknown_count})
            self.chart_rows = self.chart_rows[-300:]

        output = draw_overlay(image, all_for_draw, tracks, line_y)
        self._last_annotated = output
        return av.VideoFrame.from_ndarray(output, format="bgr24")

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "counts": dict(self.counter.counts),
                "unknown_count": self.counter.unknown_count,
                "unknown_logs": list(self.unknown_logs[-50:]),
                "chart_rows": list(self.chart_rows[-100:]),
            }


def run_browser_camera(detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
    if webrtc_streamer is None or av is None:
        run_browser_snapshot(detector, settings, class_names)
        return

    st.info(
        "Kamera dibuka dari browser pengguna (WebRTC). Jika video tidak muncul di Streamlit Cloud, "
        "tambahkan TURN server di secrets (`ice_servers`) atau gunakan mode Upload gambar."
    )
    try:
        ctx = webrtc_streamer(
        video_html_attrs={"style": {"width": "100%"}, "autoPlay": True, "muted": True},
        
            key="browser-camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration({"iceServers": get_ice_servers()}),
            video_processor_factory=lambda: BrowserCameraProcessor(detector, settings, class_names),
            media_stream_constraints={"video": {"width": {"ideal": 320}, "height": {"ideal": 240}, "frameRate": {"ideal": 12}}, "audio": False},
            async_processing=True,
        )
    except StreamlitAPIException as exc:
        st.warning(f"Komponen WebRTC tidak dapat dimuat ({exc}). Beralih ke mode snapshot kamera browser.")
        run_browser_snapshot(detector, settings, class_names)
        return

    if ctx.video_processor:
        ctx.video_processor.update_settings(settings)
        st.button("Refresh metrik kamera browser")
        state = ctx.video_processor.snapshot()
        render_state_metrics(state["counts"], state["unknown_count"])
        if state["chart_rows"]:
            st.line_chart(pd.DataFrame(state["chart_rows"]))
        st.subheader("Log unknown")
        render_logs(state["unknown_logs"])


def run_browser_snapshot(detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
    st.warning(
        "WebRTC tidak tersedia di environment ini. Mode fallback memakai kamera browser bawaan Streamlit "
        "untuk deteksi per snapshot."
    )
    image_file = st.camera_input("Ambil gambar dari kamera browser")
    if image_file is None:
        render_state_metrics({name: 0 for name in class_names}, 0)
        return

    result = analyze_image(detector, "kamera.jpg", image_file.getvalue(), settings, class_names)
    if result["error"]:
        st.error("Gambar kamera tidak dapat dibaca.")
        return

    st.image(result["annotated"], caption=f"Prediksi: {result['predicted']}", **STRETCH)
    render_state_metrics(result["counts"], result["unknown_count"])
    if result["unknown_logs"]:
        st.subheader("Log unknown")
        render_logs(result["unknown_logs"])


class LatestFrame:
    """Thread kamera khusus agar model selalu memproses frame terbaru tanpa antrean buffer basi."""

    def __init__(self, src: int = 0, width: int = 640, height: int = 480) -> None:
        self.cap = cv2.VideoCapture(src); self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.frame: np.ndarray | None = None
        self.running = self.cap.isOpened()
        self.lock = Lock()
        self._thread: Thread | None = None
        if self.running:
            self._thread = Thread(target=self._loop, daemon=True)
            self._thread.start()

    def is_opened(self) -> bool:
        return self.cap.isOpened()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.005)

    def read(self) -> np.ndarray | None:
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self) -> None:
        self.running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self.cap.release()


def run_opencv_camera(detector: ProductDetector, settings: dict, class_names: list[str]) -> None:
    controls = st.columns([1, 1, 1, 3])
    if controls[0].button("Start kamera", type="primary"):
        st.session_state.running = True
    if controls[1].button("Stop kamera"):
        st.session_state.running = False
    if controls[2].button("Reset counter"):
        reset_runtime(class_names)

    left, right = st.columns([3, 2])
    video_slot = left.empty()
    metrics_slot = right.empty()
    chart_slot = right.empty()
    product_log_slot = right.empty()
    log_slot = right.empty()

    with metrics_slot.container():
        render_metrics()
    with product_log_slot.container():
        st.subheader("Data Produk Terdeteksi")
        render_product_logs(st.session_state.product_logs, show_download=not st.session_state.running)
    with log_slot.container():
        st.subheader("Log unknown")
        render_logs(st.session_state.unknown_logs)

    if not st.session_state.running:
        video_slot.info("Klik Start kamera untuk memulai deteksi real-time (hanya untuk menjalankan di komputer lokal).")
        return

    camera = LatestFrame(settings["camera_index"])
    if not camera.is_opened():
        st.session_state.running = False
        st.error(
            "Kamera tidak dapat dibuka. Cek camera index/izin kamera. "
            "Di Streamlit Cloud gunakan mode Browser camera atau Upload gambar."
        )
        return

    frame_idx = 0
    empty_retries = 0
    try:
        while st.session_state.running:
            t0 = time.perf_counter()
            frame = camera.read()
            if frame is None:
                empty_retries += 1
                if empty_retries > 200:
                    st.error("Frame kamera tidak dapat dibaca.")
                    break
                time.sleep(0.01)
                continue
            empty_retries = 0

            line_y = int(frame.shape[0] * settings["line_position"] / 100)
            detections, unknowns = detector.detect(
                frame,
                confidence_threshold=settings["confidence"],
                min_area=settings["min_area"],
                use_ood=settings.get("use_ood", True),
                is_video=True,
            )
            tracks = st.session_state.tracker.update(detections)
            counts_before = dict(st.session_state.counter.counts)
            st.session_state.counter.apply(tracks, line_y)
            record_detected_products(tracks, detections, line_y, counts_before)
            st.session_state.unknown_logs.extend(unknown_log_row(item) for item in unknowns)
            st.session_state.unknown_logs = st.session_state.unknown_logs[-200:]

            output = cv2.cvtColor(draw_overlay(frame, list(detections) + list(unknowns), tracks, line_y), cv2.COLOR_BGR2RGB)
            video_slot.image(output, channels="RGB", **STRETCH)

            counter = st.session_state.counter
            st.session_state.chart_rows.append({**counter.counts, "unknown": counter.unknown_count})
            st.session_state.chart_rows = st.session_state.chart_rows[-300:]

            st.session_state["live_fps"] = 1.0 / max(1e-6, time.perf_counter() - t0)
            frame_idx += 1
            if frame_idx % 5 == 0:
                chart_slot.line_chart(pd.DataFrame(st.session_state.chart_rows[-100:]))
                with metrics_slot.container():
                    render_metrics()
                with product_log_slot.container():
                    st.subheader("Data Produk Terdeteksi")
                    render_product_logs(st.session_state.product_logs, show_download=False)
                with log_slot.container():
                    st.subheader("Log unknown")
                    render_logs(st.session_state.unknown_logs)

            # Log diagnosa Langkah 0 tiap 15 frame ke terminal PowerShell
            if frame_idx % 15 == 0:
                fps = 1.0 / max(1e-6, time.perf_counter() - t0)
                diag = getattr(detector, "last_diag", {})
                print(
                    f"[DIAG] fps={fps:.1f} | raw_yolo={diag.get('raw_confs', [])} | lap={diag.get('lap_vars', [])} | ood={diag.get('ood_scores', [])} | drop={diag.get('drops', {})}",
                    flush=True,
                )

            time.sleep(0.005)
    finally:
        camera.stop()


def main() -> None:
    st.set_page_config(page_title="EPR-Lens (SI-RESIK) — DLHK Sidoarjo", page_icon="♻️", layout="wide")
    st.title("EPR-Lens (SI-RESIK): Sistem Ketertelusuran Residu Kemasan Sachet")
    st.caption("Falsafah Hamemayu Hayuning Bawana · Mitra: DLHK Kabupaten Sidoarjo · Clean Inside, Green Outside")

    settings = sidebar()

    if not CLASS_NAMES:
        st.error("Daftar kelas kosong. Cek folder dataset per kelas.")
        return

    if not settings["model_path"].exists():
        init_state(CLASS_NAMES)
        render_model_missing()
        render_metrics()
        return

    try:
        detector = load_detector(str(settings["model_path"]), tuple(CLASS_NAMES), (Path(__file__).resolve().parent / "src" / "detector.py").stat().st_mtime)
    except Exception as exc:
        st.error(f"Gagal memuat model: {exc}")
        return

    class_names = detector.class_names
    init_state(class_names)

    with st.sidebar.expander("Kelas yang dikenali model"):
        for name in class_names:
            st.write(f"- {name}")

    if settings["mode"] == MODE_UPLOAD:
        run_upload_mode(detector, settings, class_names)
    elif settings["mode"] == MODE_BROWSER:
        run_browser_camera(detector, settings, class_names)
    else:
        run_opencv_camera(detector, settings, class_names)


if __name__ == "__main__":
    main()
