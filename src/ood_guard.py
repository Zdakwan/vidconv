import numpy as np, torch, cv2, torchvision
from pathlib import Path
from torchvision import transforms as T

class OODGuard:
    def __init__(self, threshold=0.80):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = torchvision.models.mobilenet_v3_small(
            weights=torchvision.models.MobileNet_V3_Small_Weights.DEFAULT)
        self.net = torch.nn.Sequential(
            m.features, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()
        ).eval().to(self.dev)
        self.tf = T.Compose([T.ToPILImage(), T.Resize((128, 128)), T.ToTensor(),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.bank = {}          # id kelas -> (N, D) embedding
        self.threshold = threshold

    @torch.no_grad()
    def embed(self, crops_bgr):
        x = torch.stack([self.tf(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr]).to(self.dev)
        return torch.nn.functional.normalize(self.net(x), dim=1).cpu().numpy()

    def fit(self, crops_by_class):
        self.bank = {k: self.embed(v) for k, v in crops_by_class.items() if len(v)}

    def score(self, crop_bgr, cls_id):
        return float((self.bank[cls_id] @ self.embed([crop_bgr])[0]).max())

    def is_known(self, crop_bgr, cls_id):
        import os
        s = self.score(crop_bgr, cls_id)
        eff_thresh = min(float(self.threshold) * 0.55, 0.45)
        if os.path.exists("ood_thresh.txt"):
            try:
                with open("ood_thresh.txt", "r", encoding="utf-8") as f:
                    eff_thresh = float(f.read().strip())
            except Exception:
                pass
        known = s >= eff_thresh
        print(f"[OOD] cls={cls_id} | score={s:.3f} | thresh={eff_thresh:.3f} -> {'KNOWN' if known else 'UNKNOWN'}", flush=True)
        return known, s

    def classify_and_verify(self, crop_bgr, yolo_cls_id, margin=0.03):
        import os, time
        now = time.time()

        # Cache pembacaan ood_thresh.txt tiap 1 detik agar tidak bikin lag
        if not hasattr(self, "_cached_thresh") or (now - getattr(self, "_last_read", 0.0)) > 1.0:
            eff_thresh = min(float(self.threshold) * 0.55, 0.45)
            if os.path.exists("ood_thresh.txt"):
                try:
                    with open("ood_thresh.txt", "r", encoding="utf-8") as f:
                        eff_thresh = float(f.read().strip())
                except Exception:
                    pass
            self._cached_thresh = eff_thresh
            self._last_read = now
        eff_thresh = self._cached_thresh

        if not hasattr(self, "_last_known"):
            self._last_known = {}

        emb = self.embed([crop_bgr])[0]
        scores = {c: float((vecs @ emb).max()) for c, vecs in self.bank.items()}
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_cls, best_score = ranked[0]
        yolo_score = scores.get(yolo_cls_id, 0.0)

        # Hysteresis: jika kelas ini baru saja hijau (< 0.6 detik lalu), beri toleransi 0.06 agar tidak kedip merah
        candidate_cls = best_cls if (best_cls != yolo_cls_id and (best_score - yolo_score) >= margin) else yolo_cls_id
        candidate_score = scores.get(candidate_cls, best_score)
        recently_known = (now - self._last_known.get(candidate_cls, 0.0)) < 0.6
        active_thresh = max(0.10, eff_thresh - 0.06) if recently_known else eff_thresh

        if candidate_score < active_thresh:
            return False, yolo_cls_id, candidate_score

        self._last_known[candidate_cls] = now
        return True, candidate_cls, candidate_score

    def save(self, path):
        np.savez(path, threshold=self.threshold, **{f"c{k}": v for k, v in self.bank.items()})

    def load(self, path):
        d = np.load(path)
        self.threshold = float(d["threshold"])
        self.bank = {int(k[1:]): d[k] for k in d.files if k.startswith("c")}
        return self

def crops_from_yolo(root, split="train", per_class=60, margin=0.05):
    """Potong objek dari dataset YOLO (label: cls cx cy w h, ternormalisasi)."""
    out = {}
    for lbl in sorted((Path(root) / "labels" / split).glob("*.txt")):
        img = None
        for line in lbl.read_text().splitlines():
            c, cx, cy, w, h = line.split()[:5]; c = int(c)
            if len(out.setdefault(c, [])) >= per_class: continue
            if img is None:
                p = next((Path(root) / "images" / split).glob(lbl.stem + ".*"), None)
                img = cv2.imread(str(p)) if p else None
                if img is None: break
            H, W = img.shape[:2]
            cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            x1 = max(int(cx - w / 2 - margin * w), 0); y1 = max(int(cy - h / 2 - margin * h), 0)
            x2 = min(int(cx + w / 2 + margin * w), W); y2 = min(int(cy + h / 2 + margin * h), H)
            if x2 - x1 > 10 and y2 - y1 > 10: out[c].append(img[y1:y2, x1:x2])
    return out

