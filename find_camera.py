"""
Bilgisayara bağlı tüm kameraları tarar ve hangisinin açıldığını gösterir.
Çalıştır: python find_camera.py
"""
import cv2

print("Kameralar taranıyor (0-9)...\n")

found = []
for i in range(10):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # CAP_DSHOW Windows için daha güvenilir
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  [✓] Index {i}  →  {w}x{h}  — ÇALIŞIYOR")
            found.append(i)
        else:
            print(f"  [~] Index {i}  →  Açıldı ama kare okunamadı")
        cap.release()
    else:
        print(f"  [✗] Index {i}  →  Yok")

print()
if found:
    print(f"Bulunan kameralar: {found}")
    print(f"main.py'de  CAMERA_INDEX = {found[-1]}  deneyin (genellikle son index USB'dir)")
else:
    print("Hiç kamera bulunamadı! Sürücü veya bağlantı sorununa bakın.")
