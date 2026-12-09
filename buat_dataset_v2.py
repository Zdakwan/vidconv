# 4) bangun ulang bank guardrail dari data baru dan ukur skornya
import numpy as np, cv2
from src.ood_guard import OODGuard, crops_from_yolo

g = OODGuard()
g.fit(crops_from_yolo("generated_dataset_v2", "train", per_class=80))
val = crops_from_yolo("generated_dataset_v2", "val", per_class=40)
ins = np.array([g.score(c, k) for k, v in val.items() if k in g.bank for c in v])

hold = open("generated_dataset_v2/ood_holdout.txt").read().split("\n")
ood = []
for f in [h for h in hold if h]:
    im = cv2.imread(f)
    if im is not None:
        e = g.embed([im])[0]
        ood.append(max(float((b @ e).max()) for b in g.bank.values()))
ood = np.array(ood)
print("sachet (val):", ins.min().round(3), np.percentile(ins, 5).round(3), np.median(ins).round(3))
print("objek asing tertahan:", len(ood), np.median(ood).round(3), ood.max().round(3))
for t in np.arange(0.4, 0.96, 0.05):
    print(f"ambang {t:.2f}  FRR={(ins<t).mean():.1%}  FAR={(ood>=t).mean():.1%}")
g.save("models/ood_bank.npz")