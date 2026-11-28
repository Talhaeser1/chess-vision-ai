# Chess Vision AI

A real-time chessboard analyser for a live camera feed:
1. YOLOv8 detects the board and corrects its perspective.
2. YOLOv8 recognises the pieces (13 classes).
3. The detected position is converted to FEN.
4. Stockfish computes the best move, which is drawn as an arrow on the video.

Optional features include opening the position on Lichess and rotating the board by 180°.

**Technology:** Python, Ultralytics YOLOv8, OpenCV, python-chess, Stockfish.

**Note:** the trained model file (`besttt.pt`) is not included in the repository.

The detailed documentation below is in Turkish.

---

# ♟️ Chess AI Vision

Kamera görüntüsünden satranç tahtasını gerçek zamanlı analiz eden, **YOLOv8** ile taşları tanıyan ve **Stockfish** motoru ile en iyi hamleyi ekranda ok olarak gösteren Python uygulaması.

---

## 🎬 Nasıl Çalışır?

```
Kamera → YOLO (tahta tespiti) → Perspektif düzeltme
       → YOLO (taş tespiti)   → FEN üretimi
       → Stockfish analizi    → Ekranda ok çizimi
```

---

## ✨ Özellikler

- 🔍 **Gerçek zamanlı tahta tespiti** — perspektif bozukluğu otomatik düzeltilir
- ♟️ **13 sınıf tespiti** — 6 beyaz + 6 siyah taş + tahta
- 🤖 **Stockfish entegrasyonu** — en iyi hamle anında hesaplanır
- 🟢 **Hamle oku** — hamle kamera görüntüsü üzerine renkli ok ile çizilir
- 🌐 **Lichess bağlantısı** — istenen anda FEN pozisyonu tarayıcıda açılır
- 🔄 **Tahta yön desteği** — ters yerleştirilen tahtalarda 180° döndürme

---

## 🖥️ Kurulum

### 1. Depoyu klonla

```bash
git clone https://github.com/KULLANICI_ADIN/chess-ai-vision.git
cd chess-ai-vision
```

### 2. Bağımlılıkları yükle

```bash
pip install -r requirements.txt
```

### 3. Stockfish'i indir

[https://stockfishchess.org/download/](https://stockfishchess.org/download/) adresinden işletim sisteminize uygun versiyonu indirin ve tam yolunu kopyalayın.

### 4. Model dosyasını yerleştir

Eğitilmiş `besttt.pt` dosyasını `models/` klasörüne koy.

### 5. `main.py` içindeki ayarları düzenle

```python
MODEL_PATH     = "models/besttt.pt"
STOCKFISH_PATH = r"C:/stockfish/stockfish.exe"   # ← kendi yolunu yaz
CAMERA_INDEX   = 0                               # ← find_camera.py ile bul
```

---

## ⌨️ Tuş Haritası

| Tuş | İşlev |
|---|---|
| `SPACE` | Taşları tanı ve en iyi hamleyi hesapla |
| `L` | Son analiz sonucunu Lichess'te aç |
| `T` | Sırayı değiştir (Beyaz ↔ Siyah) |
| `R` | Tahtayı 180° döndür |
| `Q` | Çıkış |

---

## 🗂️ Proje Yapısı

```
chess-ai-vision/
├── main.py                  # Ana uygulama
├── find_camera.py           # Kamera index bulucu
├── requirements.txt
├── .gitignore
├── dataset/
│   ├── images/
│   │   ├── train/           ← Eğitim görselleri
│   │   ├── val/
│   │   └── test/
│   ├── labels/
│   │   ├── train/           ← YOLO formatı etiketler (.txt)
│   │   ├── val/
│   │   └── test/
│   ├── data.yaml            # YOLOv8 eğitim konfigürasyonu
│   └── README.md
└── models/
    └── README.md            ← besttt.pt buraya gelecek (Git LFS)
```

---

## 🔧 Kamera İndeksi Bulma

Hangi kameranın USB kamera olduğunu bilmiyorsan:

```bash
python find_camera.py
```

Çıktıdaki index'i `main.py` içindeki `CAMERA_INDEX`'e yaz.

---

## ⚠️ Bilinen Sınırlamalar

- Tahta class index **6** olarak tanımlanmalıdır (model bağımlı).
- `white-rock` / `black-rock` sınıf adları intentional — model bu isimle eğitilmiştir.
- Işık koşulları taş tespitini doğrudan etkiler; `CONF_PIECES` değerini duruma göre ayarlayın.
- Rok ve en passant gibi özel hamleler için kural durumu otomatik belirlenmez.

---

## 🚀 Geliştirme Fikirleri

- [ ] Rok / en passant hakkı tespiti
- [ ] Hamle geçmişi kaydı ve PGN dışa aktarma
- [ ] ESP32-CAM desteği (kablosuz kamera)
- [ ] GUI arayüzü (PyQt / tkinter)
- [ ] Çoklu kamera desteği

---

## 📄 Lisans

MIT

---

*Talha Eser tarafından geliştirilmiştir.*
