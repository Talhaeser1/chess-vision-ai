"""
Chess AI Vision Assistant
=========================
Kamera görüntüsünden satranç tahtasını analiz eder,
YOLO ile taşları tanır, Stockfish ile en iyi hamleyi önerir.

Gereksinimler:
    pip install ultralytics opencv-python python-chess

Stockfish:
    https://stockfishchess.org/download/ adresinden indirip
    STOCKFISH_PATH değişkenine tam yolu yazın.

Tuş Haritası:
    SPACE  → Analiz et (taşları tanı + hamle öner)
    L      → Son analiz sonucunu Lichess'te aç
    T      → Sırayı değiştir (Beyaz ↔ Siyah)
    R      → Tahtayı 180° döndür (ters yerleştirme)
    Q      → Çıkış
"""

import threading
import webbrowser

import chess
import chess.engine
import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# AYARLAR — Buraya dokunun
# ---------------------------------------------------------------------------
MODEL_PATH     = "models/besttt.pt"              # YOLO model dosyası (models/ klasörüne koy)
STOCKFISH_PATH = r"STOCKFISH_PATH_BURAYA"        # örn: r"C:/stockfish/stockfish.exe"
CAMERA_INDEX   = 0                               # find_camera.py ile doğru indexi bul
STOCKFISH_TIME = 0.8                  # Stockfish düşünme süresi (saniye)
CONF_PIECES    = 0.4                  # Taş tespiti güven eşiği
CONF_BOARD     = 0.5                  # Tahta tespiti güven eşiği
BOARD_SIZE     = 800                  # Perspektif dönüşümü boyutu (piksel)
# ---------------------------------------------------------------------------

# YOLO sınıf adından FEN sembolüne eşleme
PIECE_MAP: dict[str, str] = {
    "white-pawn":   "P",
    "white-rock":   "R",   # rook yazım hatası modelden geliyor, olduğu gibi bırakıldı
    "white-knight": "N",
    "white-bishop": "B",
    "white-queen":  "Q",
    "white-king":   "K",
    "black-pawn":   "p",
    "black-rock":   "r",
    "black-knight": "n",
    "black-bishop": "b",
    "black-queen":  "q",
    "black-king":   "k",
}

# Renk sabitleri (BGR)
CLR_BG         = (30,  30,  30)
CLR_WHITE      = (255, 255, 255)
CLR_GREEN      = (80,  220,  80)
CLR_YELLOW     = (50,  200, 255)
CLR_RED        = (60,   60, 220)
CLR_ARROW_FILL = (0,   200, 100)
CLR_ARROW_OUT  = (0,    80,  40)
CLR_HINT       = (180, 180, 180)

# ---------------------------------------------------------------------------
# Global durum
# ---------------------------------------------------------------------------
last_best_move:  str         = "Analiz Bekleniyor..."
last_fen:        str | None  = None
current_turn:    str         = "w"   # 'w' = Beyaz, 'b' = Siyah
is_flipped:      bool        = False
is_analyzing:    bool        = False
last_move_obj:   chess.Move | None = None   # ok çizimi için


# ---------------------------------------------------------------------------
# Yardımcı: kare koordinatları → satranç karesi ismi
# ---------------------------------------------------------------------------
def pixel_to_square(x: float, y: float, flip: bool = False, size: int = BOARD_SIZE) -> str | None:
    """800×800 warped frame üzerindeki (x, y) pikselini satranç karesine çevirir."""
    col = int(x // (size / 8))
    row = 7 - int(y // (size / 8))
    if flip:
        col = 7 - col
        row = 7 - row
    if 0 <= col < 8 and 0 <= row < 8:
        return chess.SQUARE_NAMES[row * 8 + col]
    return None


# ---------------------------------------------------------------------------
# Yardımcı: satranç karesi → piksel merkezi (warped frame üzerinde)
# ---------------------------------------------------------------------------
def square_to_pixel(square_name: str, flip: bool = False, size: int = BOARD_SIZE) -> tuple[int, int]:
    """Satranç karesi adını (örn. 'e2') 800×800 warped frame piksel merkezine çevirir."""
    sq   = chess.parse_square(square_name)
    row  = sq // 8
    col  = sq  % 8
    if flip:
        col = 7 - col
        row = 7 - row
    # Warped frame'de satır 0 üstte, ama satranç'ta row 0 altta
    display_row = 7 - row
    px = int((col + 0.5) * size / 8)
    py = int((display_row + 0.5) * size / 8)
    return px, py


# ---------------------------------------------------------------------------
# Yardımcı: warped frame'deki kareyi ana kamerada tahmin et
# ---------------------------------------------------------------------------
def warped_pixel_to_frame(wx: int, wy: int, pts1: np.ndarray, size: int = BOARD_SIZE) -> tuple[int, int]:
    """Warped koordinatı orijinal frame koordinatına geri dönüştürür (yaklaşık)."""
    # pts1: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
    x1, y1 = pts1[0]
    x2, y2 = pts1[2]
    bw = x2 - x1
    bh = y2 - y1
    fx = int(x1 + wx * bw / size)
    fy = int(y1 + wy * bh / size)
    return fx, fy


# ---------------------------------------------------------------------------
# Ok çizimi (kamera frame'i üzerinde)
# ---------------------------------------------------------------------------
def draw_arrow_on_frame(
    frame: np.ndarray,
    move: chess.Move,
    pts1: np.ndarray,
    flip: bool = False,
) -> None:
    """
    Analiz sonucu hamleyi kamera görüntüsü üzerine renkli bir ok ile çizer.
    pts1: Perspektif dönüşümünde kullanılan orijinal köşe noktaları.
    """
    from_sq = chess.square_name(move.from_square)
    to_sq   = chess.square_name(move.to_square)

    wx1, wy1 = square_to_pixel(from_sq, flip=flip)
    wx2, wy2 = square_to_pixel(to_sq,   flip=flip)

    fx1, fy1 = warped_pixel_to_frame(wx1, wy1, pts1)
    fx2, fy2 = warped_pixel_to_frame(wx2, wy2, pts1)

    # Gölge (derinlik hissi)
    cv2.arrowedLine(frame, (fx1 + 3, fy1 + 3), (fx2 + 3, fy2 + 3),
                    (0, 0, 0), 10, tipLength=0.25)
    # Ana ok
    cv2.arrowedLine(frame, (fx1, fy1), (fx2, fy2),
                    CLR_ARROW_OUT, 10, tipLength=0.25)
    cv2.arrowedLine(frame, (fx1, fy1), (fx2, fy2),
                    CLR_ARROW_FILL, 5, tipLength=0.25)

    # Kaynak kare çemberi
    cv2.circle(frame, (fx1, fy1), 10, CLR_ARROW_FILL, -1)
    cv2.circle(frame, (fx1, fy1), 10, CLR_ARROW_OUT, 2)


# ---------------------------------------------------------------------------
# HUD (Heads-Up Display) çizimi
# ---------------------------------------------------------------------------
def draw_hud(frame: np.ndarray, analyzing: bool) -> None:
    h, w = frame.shape[:2]

    # Arka plan paneli
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (500, 195), CLR_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (10, 10), (500, 195), (80, 80, 80), 1)

    turn_str  = f"SIRA : {'BEYAZ  (W)' if current_turn == 'w' else 'SIYAH  (B)'}"
    turn_clr  = CLR_WHITE

    move_clr  = CLR_GREEN if not analyzing else CLR_YELLOW
    move_str  = "Analiz ediliyor..." if analyzing else last_best_move

    flip_str  = f"YON  : {'TERS (R tusu ile duzelt)' if is_flipped else 'DUZ'}"

    cv2.putText(frame, turn_str,  (25,  55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, turn_clr, 2)
    cv2.putText(frame, move_str,  (25, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, move_clr, 2)
    cv2.putText(frame, flip_str,  (25, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, CLR_YELLOW, 1)

    # Alt bilgi şeridi
    hints = "[SPACE] Analiz  |  [L] Lichess  |  [T] Sira  |  [R] Don.  |  [Q] Cikis"
    cv2.putText(frame, hints, (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, CLR_HINT, 1)


# ---------------------------------------------------------------------------
# Analiz iş parçacığı
# ---------------------------------------------------------------------------
def analyze_thread(warped_frame: np.ndarray, pts1: np.ndarray, turn: str, flip: bool) -> None:
    global last_best_move, last_fen, is_analyzing, last_move_obj

    is_analyzing = True
    last_move_obj = None

    try:
        # ── 1. YOLO ile taşları tanı ────────────────────────────────────────
        results   = model.predict(warped_frame, conf=CONF_PIECES, device="cpu", verbose=False)
        board_obj = chess.Board(None)          # Boş tahta
        board_obj.turn = (turn == "w")

        found = 0
        for box in results[0].boxes:
            cls_name = model.names[int(box.cls)]
            if cls_name == "board":
                continue
            x, y, _, _ = box.xywh[0].tolist()
            sq     = pixel_to_square(x, y, flip=flip)
            symbol = PIECE_MAP.get(cls_name)
            if sq and symbol:
                piece_sq = chess.parse_square(sq)
                # Aynı kareye birden fazla taş konmaya çalışılırsa en yüksek güvenli al
                existing = board_obj.piece_at(piece_sq)
                if existing is None:
                    board_obj.set_piece_at(piece_sq, chess.Piece.from_symbol(symbol))
                    found += 1

        if found == 0:
            last_best_move = "Tas Bulunamadi! (conf dusur veya kameray. kontrol et)"
            print("[UYARI] Hic tas tespit edilemedi.")
            return

        fen      = board_obj.fen()
        last_fen = fen
        print(f"[FEN] {fen}  ({found} tas bulundu)")

        # ── 2. Stockfish analizi ─────────────────────────────────────────────
        engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        result = engine.play(board_obj, chess.engine.Limit(time=STOCKFISH_TIME))
        engine.quit()

        if result.move is None:
            last_best_move = "Hamle Bulunamadi (mat/pat?)"
            return

        last_move_obj  = result.move
        last_best_move = f"HAMLE: {result.move.uci().upper()}"
        print(f"[ONERI] {last_best_move}")

    except FileNotFoundError:
        last_best_move = "Stockfish Bulunamadi! (STOCKFISH_PATH kontrol et)"
        print("[HATA] Stockfish yolu yanlis veya eksik.")
    except chess.engine.EngineTerminatedError:
        last_best_move = "Stockfish Crash! (model hatali FEN uretmis olabilir)"
        print("[HATA] Stockfish beklenmedik sekilde kapandi.")
    except Exception as exc:
        last_best_move = f"Hata: {type(exc).__name__}"
        print(f"[HATA] {exc}")
    finally:
        is_analyzing = False


# ---------------------------------------------------------------------------
# Ana döngü
# ---------------------------------------------------------------------------
def main() -> None:
    global current_turn, is_flipped

    model_global = YOLO(MODEL_PATH)
    model_global.to("cpu")

    # model nesnesini modül düzeyine taşı (analyze_thread erişebilsin)
    global model
    model = model_global

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[HATA] Kamera acilamadi. CAMERA_INDEX degerini kontrol edin.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("[OK] Kamera acildi. Tuslara basin.")
    print(f"[BILGI] Model siniflari: {model.names}")

    current_pts1: np.ndarray | None = None  # Aktif perspektif köşeleri

    while True:
        success, frame = cap.read()
        if not success:
            print("[UYARI] Kare okunamadi, yeniden deneniyor...")
            continue

        display_frame = frame.copy()
        warped_final: np.ndarray | None = None

        # ── Tahta tespiti & perspektif dönüşümü ─────────────────────────────
        board_res = model.predict(frame, conf=CONF_BOARD, classes=[6], verbose=False)
        for box in board_res[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            pts1 = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            pts2 = np.float32([[0, 0], [BOARD_SIZE, 0],
                                [BOARD_SIZE, BOARD_SIZE], [0, BOARD_SIZE]])
            matrix       = cv2.getPerspectiveTransform(pts1, pts2)
            warped_final = cv2.warpPerspective(frame, matrix, (BOARD_SIZE, BOARD_SIZE))
            current_pts1 = pts1

            # Tahta sınır kutusunu çiz
            cv2.rectangle(display_frame, (int(x1), int(y1)), (int(x2), int(y2)),
                          CLR_GREEN, 2)
            break

        # ── Hamle oku çiz ───────────────────────────────────────────────────
        if last_move_obj is not None and current_pts1 is not None:
            draw_arrow_on_frame(display_frame, last_move_obj, current_pts1, flip=is_flipped)

        # ── HUD ─────────────────────────────────────────────────────────────
        draw_hud(display_frame, is_analyzing)

        cv2.imshow("Chess AI Vision  —  Talha Eser", display_frame)
        if warped_final is not None:
            cv2.imshow("Odaklanmis Tahta", warped_final)

        # ── Tuş işlemleri ───────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("t"):
            current_turn = "b" if current_turn == "w" else "w"
            print(f"[SIRA] {'Siyah' if current_turn == 'b' else 'Beyaz'}")

        elif key == ord("r"):
            is_flipped = not is_flipped
            print(f"[YON] {'Ters' if is_flipped else 'Duz'}")

        elif key == ord(" "):  # SPACE → Analiz
            if is_analyzing:
                print("[UYARI] Onceki analiz henuz bitmedi.")
            elif warped_final is None:
                print("[UYARI] Tahta goruntusu alinamadi.")
            else:
                pts1_copy = current_pts1.copy() if current_pts1 is not None else None
                threading.Thread(
                    target=analyze_thread,
                    args=(warped_final.copy(), pts1_copy, current_turn, is_flipped),
                    daemon=True,
                ).start()

        elif key == ord("l"):  # L → Lichess
            if last_fen:
                url = f"https://lichess.org/analysis/{last_fen.replace(' ', '_')}"
                webbrowser.open(url)
                print(f"[LICHESS] {url}")
            else:
                print("[UYARI] Henuz analiz yapilmadi. Once SPACE'e basin.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
