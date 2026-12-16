from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
import math
import time

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from .guardrails import FaceAndGeometryGuardrail, SachetPreprocessor
except ImportError:
    from src.guardrails import FaceAndGeometryGuardrail, SachetPreprocessor


class TemporalVoteTracker:
    """Voting jendela (k dari n frame tajam) tanpa reset saat ada frame blur/gagal."""

    def __init__(self, window: int = 8, min_votes: int = 3, max_dist: float = 130.0, ttl: float = 0.85) -> None:
        self.window = window
        self.min_votes = min_votes
        self.max_dist = max_dist
        self.ttl = ttl
        self._next_id = 1
        self._tracks: dict[int, dict] = {}

    def _prune(self, now: float) -> None:
        expired = [tid for tid, data in self._tracks.items() if (now - data["last_seen"]) > self.ttl]
        for tid in expired:
            del self._tracks[tid]

    def _match_track(self, centroid: tuple[int, int], now: float) -> int:
        best_id = None
        best_dist = self.max_dist
        cx, cy = centroid
        for tid, data in self._tracks.items():
            px, py = data["centroid"]
            dist = math.hypot(cx - px, cy - py)
            if dist < best_dist:
                best_dist = dist
                best_id = tid

        if best_id is None:
            best_id = self._next_id
            self._next_id += 1
            self._tracks[best_id] = {
                "centroid": centroid,
                "last_seen": now,
                "last_valid": 0.0,
                "ood_hist": deque(maxlen=self.window),
                "cls_hist": deque(maxlen=self.window),
            }
        else:
            self._tracks[best_id]["centroid"] = centroid
            self._tracks[best_id]["last_seen"] = now
        return best_id

    def hold_if_blurry(self, centroid: tuple[int, int]) -> tuple[bool, int | None]:
        """Frame blur tidak dihitung lolos maupun gagal; pertahankan label jika baru saja valid."""
        now = time.time()
        self._prune(now)
        tid = self._match_track(centroid, now)
        track = self._tracks[tid]

        if (now - track["last_valid"]) <= 0.55 and track["cls_hist"]:
            voted_cls = Counter(track["cls_hist"]).most_common(1)[0][0]
            return True, voted_cls
        return False, None

    def update_sharp(
        self,
        centroid: tuple[int, int],
        is_known: bool,
        cls_id: int,
        ood_score: float | None,
        ood_thresh: float | None,
    ) -> tuple[bool, int]:
        now = time.time()
        self._prune(now)
        tid = self._match_track(centroid, now)
        track = self._tracks[tid]

        track["ood_hist"].append(bool(is_known))
        if is_known:
            track["last_valid"] = now
            track["cls_hist"].append(cls_id)

        strong_match = (
            is_known
            and ood_score is not None
            and ood_thresh is not None
            and ood_score >= (ood_thresh + 0.05)
        )
        votes = sum(track["ood_hist"])
        needed = min(self.min_votes, max(1, len(track["ood_hist"])))
        accepted = strong_match or (votes >= needed)

        if accepted and track["cls_hist"]:
            voted_cls = Counter(track["cls_hist"]).most_common(1)[0][0]
            return True, voted_cls
        return False, cls_id


class ProductDetector:
    def __init__(self, model_path: str | Path, class_names: list[str], ood_path: str | Path | None = None) -> None:
        self.model_path = str(model_path)
        self.model = YOLO(self.model_path)
        model_names = [self.model.names[i] for i in sorted(self.model.names)]
        if list(class_names) != model_names:
            print(f"[PERINGATAN] kelas config ({len(class_names)}) berbeda dari kelas model ({len(model_names)}); memakai nama dari model")
        self.class_names = model_names
        self.ood_guard = self._load_guard(model_path, ood_path)
        self._cached_ood_thresh: float | None = None
        self._last_thresh_read: float = 0.0

        self.preprocessor = SachetPreprocessor()
        self.human_guardrail = FaceAndGeometryGuardrail(max_area_ratio=0.99, face_iof_threshold=0.45)
        self.voter = TemporalVoteTracker(window=8, min_votes=3, max_dist=130.0, ttl=0.85)
        self.sharpness_thresh: float = 40.0
        self.last_diag: dict = {"raw_confs": [], "ood_scores": [], "lap_vars": [], "drops": {}}

    @staticmethod
    def _load_guard(model_path, ood_path):
        path = Path(ood_path) if ood_path else Path(model_path).with_name("ood_bank.npz")
        if not path.exists():
            return None
        try:
            try:
                from .ood_guard import OODGuard
            except ImportError:
                from src.ood_guard import OODGuard
            return OODGuard().load(path)
        except Exception as exc:
            print(f"[OOD] guardrail dinonaktifkan: {exc}")
            return None

    def _get_ood_threshold(self) -> float:
        now = time.time()
        if self._cached_ood_thresh is None or (now - self._last_thresh_read) > 0.5:
            thresh = float(getattr(self.ood_guard, "threshold", 0.60))
            thresh_file = Path("ood_thresh.txt")
            if thresh_file.exists():
                try:
                    thresh = float(thresh_file.read_text(encoding="utf-8").strip())
                except ValueError:
                    pass
            self._cached_ood_thresh = thresh
            self._last_thresh_read = now
        return self._cached_ood_thresh

    @staticmethod
    def _crop(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, margin: float = 0.05):
        h, w = frame.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = max(int(x1 - margin * bw), 0), max(int(y1 - margin * bh), 0)
        cx2, cy2 = min(int(x2 + margin * bw), w), min(int(y2 + margin * bh), h)
        if cx2 - cx1 < 10 or cy2 - cy1 < 10:
            return None
        return frame[cy1:cy2, cx1:cx2]

    @staticmethod
    def _laplacian_var(crop: np.ndarray) -> float:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _predict_raw(self, frame: np.ndarray, conf_arg: float) -> list[tuple[int, int, int, int, float, int]]:
        img_sz = 320 if self.model_path.lower().endswith(".onnx") else 640
        results = self.model.predict(frame, conf=conf_arg, iou=0.45, agnostic_nms=True, imgsz=img_sz, verbose=False)
        raw_boxes: list[tuple[int, int, int, int, float, int]] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                raw_boxes.append((x1, y1, x2, y2, float(box.conf[0]), int(box.cls[0])))
        return raw_boxes

    def _predict_with_closeup_fallback(self, frame: np.ndarray, conf_arg: float) -> list[tuple[int, int, int, int, float, int]]:
        raw_boxes = self._predict_raw(frame, conf_arg)
        if raw_boxes:
            return raw_boxes

        h, w = frame.shape[:2]
        scale = min(1.0, 180.0 / max(h, w))
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame

        rng = np.random.default_rng(42)
        canvas = rng.integers(80, 170, (sh * 4, sw * 4, 3), dtype=np.uint8)
        canvas[sh : sh * 2, sw : sw * 2] = small

        mapped: list[tuple[int, int, int, int, float, int]] = []
        for x1, y1, x2, y2, conf, cls_id in self._predict_raw(canvas, conf_arg):
            mx1 = max(0, min(w, int(round((x1 - sw) / scale))))
            my1 = max(0, min(h, int(round((y1 - sh) / scale))))
            mx2 = max(0, min(w, int(round((x2 - sw) / scale))))
            my2 = max(0, min(h, int(round((y2 - sh) / scale))))
            if mx2 - mx1 >= 10 and my2 - my1 >= 10:
                mapped.append((mx1, my1, mx2, my2, conf, cls_id))
        return mapped

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: float = 0.35,
        min_area: int = 1_500,
        min_aspect_ratio: float = 0.25,
        max_aspect_ratio: float = 4.0,
        use_ood: bool = True,
        gamma: float = 0.85,
        is_video: bool = False,
    ) -> tuple[list[dict], list[dict]]:
        h, w = frame.shape[:2]
        face_boxes = self.human_guardrail.detect_faces(frame)

        conf_arg = max(0.08, min(0.18, confidence_threshold * 0.40))
        raw_boxes = self._predict_raw(frame, conf_arg) if is_video else self._predict_with_closeup_fallback(frame, conf_arg)

        detections: list[dict] = []
        unknowns: list[dict] = []
        diag_confs: list[float] = []
        diag_oods: list[float] = []
        diag_laps: list[float] = []
        drops = {"human_or_big": 0, "geom": 0, "conf": 0, "blur_skip": 0, "ood": 0}
        ood_thresh = self._get_ood_threshold() if (use_ood and self.ood_guard is not None) else None

        for x1, y1, x2, y2, raw_conf, cls_id in raw_boxes:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            width = max(1, x2 - x1)
            height = max(1, y2 - y1)
            area = width * height
            aspect_ratio = width / height
            centroid = ((x1 + x2) // 2, (y1 + y2) // 2)

            if self.human_guardrail.should_drop(frame.shape, (x1, y1, x2, y2), face_boxes):
                drops["human_or_big"] += 1
                continue

            if area < min_area or not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
                drops["geom"] += 1
                continue

            diag_confs.append(round(raw_conf, 3))
            conf = float(np.clip(raw_conf ** gamma, 0.0, 0.99))

            if conf < confidence_threshold:
                drops["conf"] += 1
                continue

            final_cls_id = cls_id
            ood_score = None

            if use_ood and self.ood_guard is not None and self.ood_guard.bank:
                crop = self._crop(frame, x1, y1, x2, y2)
                if crop is None or crop.size == 0:
                    continue

                # Lapis 1: Gerbang kualitas frame (Laplacian) pada mode kamera
                if is_video:
                    lap_val = self._laplacian_var(crop)
                    diag_laps.append(round(lap_val, 1))
                    if lap_val < self.sharpness_thresh:
                        # Frame blur: lewati OOD/override agar tidak merusak voting
                        held, held_cls = self.voter.hold_if_blurry(centroid)
                        if not held or held_cls is None:
                            drops["blur_skip"] += 1
                            continue
                        final_cls_id = held_cls
                    else:
                        if cls_id in self.ood_guard.bank:
                            ood_score = float(self.ood_guard.score(crop, cls_id))
                            is_known = not (ood_thresh is not None and ood_score < ood_thresh)
                        else:
                            is_known = True

                        if ood_score is not None:
                            diag_oods.append(round(float(ood_score), 3))

                        is_known, final_cls_id = self.voter.update_sharp(
                            centroid, is_known, final_cls_id, ood_score, ood_thresh
                        )
                        if not is_known:
                            drops["ood"] += 1
                            unknowns.append({
                                "bbox": (x1, y1, x2, y2),
                                "centroid": centroid,
                                "confidence": conf,
                                "class_name": "unknown",
                                "reason": f"ood_score={ood_score:.3f}" if ood_score is not None else "ood_rejected",
                                "area": area,
                                "aspect_ratio": aspect_ratio,
                                "ood_score": ood_score,
                            })
                            continue
                else:
                    if cls_id in self.ood_guard.bank:
                        ood_score = float(self.ood_guard.score(crop, cls_id))
                        is_known = not (ood_thresh is not None and ood_score < ood_thresh)
                    else:
                        is_known = True

                    if not is_known:
                        drops["ood"] += 1
                        unknowns.append({
                            "bbox": (x1, y1, x2, y2),
                            "centroid": centroid,
                            "confidence": conf,
                            "class_name": "unknown",
                            "reason": f"ood_score={ood_score:.3f}" if ood_score is not None else "ood_rejected",
                            "area": area,
                            "aspect_ratio": aspect_ratio,
                            "ood_score": ood_score,
                        })
                        continue

            class_name = self.class_names[final_cls_id] if 0 <= final_cls_id < len(self.class_names) else "unknown"
            detections.append({
                "bbox": (x1, y1, x2, y2),
                "centroid": centroid,
                "confidence": conf,
                "class_name": class_name,
                "reason": None,
                "area": area,
                "aspect_ratio": aspect_ratio,
                "ood_score": ood_score,
            })

        self.last_diag = {
            "raw_confs": diag_confs,
            "ood_scores": diag_oods,
            "lap_vars": diag_laps,
            "drops": drops,
        }
        return detections, unknowns


def draw_overlay(frame: np.ndarray, detections: list[dict], tracks, line_y: int) -> np.ndarray:
    output = frame.copy()
    cv2.line(output, (0, line_y), (output.shape[1], line_y), (0, 255, 255), 2)
    track_by_centroid = {track.centroid: track for track in tracks}
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        color = (0, 0, 255) if detection["class_name"] == "unknown" else (0, 180, 0)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        track = track_by_centroid.get(detection["centroid"])
        track_text = f"ID {track.track_id} " if track else ""
        label = f"{track_text}{detection['class_name']} {detection['confidence']:.2f}"
        cv2.putText(output, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.circle(output, detection["centroid"], 4, color, -1)
    return output
