import cv2, time

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("kamera terbuka:", cap.isOpened())

ok, f = False, None
for _ in range(30):
    ok, f = cap.read()
    time.sleep(0.03)

if ok and f is not None:
    print("ukuran:", f.shape[1], "x", f.shape[0])
    print("kecerahan:", round(float(f.mean()), 1))
    cv2.imwrite("tes.jpg", f)
    print("gambar tersimpan: tes.jpg")
else:
    print("gagal membaca frame dari kamera")

cap.release()