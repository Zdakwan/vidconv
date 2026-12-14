import cv2
import numpy as np
from typing import List, Tuple


class SachetPreprocessor:
    """Pass-through agar warna dan pencahayaan asli kemasan sesuai data latih model."""

    def __init__(self, clip_limit: float = 1.0, tile_grid_size: Tuple[int, int] = (8, 8)):
        self.clip_limit = clip_limit

    def enhance(self, frame_bgr: np.ndarray) -> np.ndarray:
        return frame_bgr


class FaceAndGeometryGuardrail:
    """Memblokir kotak raksasa dan wajah manusia (IoU), tetap meloloskan sachet di depan wajah."""

    def __init__(self, max_area_ratio: float = 0.55, face_iof_threshold: float = 0.45):
        self.max_area_ratio = max_area_ratio
        self.face_iou_threshold = face_iof_threshold
        self.cascades = []

        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        haarcascades = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if cascade_cls is not None and haarcascades:
            for fname in (
                "haarcascade_frontalface_default.xml",
                "haarcascade_frontalface_alt2.xml",
                "haarcascade_profileface.xml",
            ):
                c = cascade_cls(haarcascades + fname)
                if not c.empty():
                    self.cascades.append(c)

    def detect_faces(self, frame_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        if not self.cascades:
            return []

        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 320.0 / max(1, w))
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else frame_bgr
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

        boxes: List[Tuple[int, int, int, int]] = []
        for cascade in self.cascades:
            found = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(28, 28))
            for (x, y, fw, fh) in found:
                boxes.append((
                    int(x / scale),
                    int(y / scale),
                    int((x + fw) / scale),
                    int((y + fh) / scale),
                ))
        return boxes

    @staticmethod
    def _intersection_area(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> int:
        ix1 = max(box_a[0], box_b[0])
        iy1 = max(box_a[1], box_b[1])
        ix2 = min(box_a[2], box_b[2])
        iy2 = min(box_a[3], box_b[3])
        return max(0, ix2 - ix1) * max(0, iy2 - iy1)

    def should_drop(
        self,
        frame_shape: Tuple[int, ...],
        det_box: Tuple[int, int, int, int],
        face_boxes: List[Tuple[int, int, int, int]],
    ) -> bool:
        h, w = frame_shape[:2]
        frame_area = max(1, h * w)
        x1, y1, x2, y2 = det_box
        det_w = max(1, x2 - x1)
        det_h = max(1, y2 - y1)
        det_area = det_w * det_h

        # 1. Blokir kotak raksasa (> 55% frame: tubuh/wajah close-up/background penuh)
        if (det_area / frame_area) > self.max_area_ratio:
            return True

        # 2. Blokir hanya jika kotak deteksi hampir identik ukurannya dengan wajah (IoU >= 0.45) atau torso besar
        for fbox in face_boxes:
            fx1, fy1, fx2, fy2 = fbox
            face_area = max(1, (fx2 - fx1) * (fy2 - fy1))
            inter_area = self._intersection_area(det_box, fbox)
            if inter_area == 0:
                continue

            union_area = max(1, det_area + face_area - inter_area)
            iou = inter_area / union_area
            iof_face = inter_area / face_area
            face_center_y = (fy1 + fy2) * 0.5

            if iou >= self.face_iou_threshold:
                return True

            if iof_face >= 0.75 and det_area >= (2.2 * face_area) and face_center_y <= (y1 + 0.65 * det_h):
                return True

        return False
