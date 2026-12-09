import os
import cv2
import numpy as np
from ultralytics import YOLO

# ex8.py と同じフォルダにある動画・モデルを使う
base = os.path.dirname(os.path.abspath(__file__))
in_path = os.path.join(base, "ex5-26.mp4")
out_path = os.path.join(base, "ex8_result.mp4")
model_path = os.path.join(base, "best260408.pt")

MOVE_TH = 4      # 移動とみなす中心座標の移動量 [px]
TEAM_TH = 3      # 赤枠がこの個数以上で TEAM MOVING
SNAP_FRAMES = 30 # TEAM STATIONARY がこのフレーム数(1秒)以上続いた後に MOVING になったらスナップ

# 青いヘルメット(KG_helmet)検出用の学習済みモデル
# クラスは {0: 'KG_helmet'} の1クラスのみ
model = YOLO(model_path)

# 動画の読み込みと、結果を書き出す動画の準備(元動画と同じfps・サイズ)
cap = cv2.VideoCapture(in_path)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

prev_centers = {}  # 前のフレームの {トラックID: 中心座標}
still_count = 0    # TEAM STATIONARY が連続しているフレーム数
snap_frames = []   # スナップと判定したフレーム番号
snap_show = 0      # "SNAP" を画面に表示し続ける残りフレーム数
frame_no = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLOのtrack機能でヘルメットを検出し、フレーム間で同じヘルメットに同じIDを付ける
    # persist=True で前フレームまでの追跡状態を引き継ぐ
    result = model.track(frame, persist=True, imgsz=1280, conf=0.25,
                         tracker="bytetrack.yaml", verbose=False)[0]

    boxes = []
    if result.boxes.id is not None:
        xyxy = result.boxes.xyxy.cpu().numpy().astype(int)
        ids = result.boxes.id.cpu().numpy().astype(int)
        boxes = [(tid, *b) for tid, b in zip(ids, xyxy)]

    # 誤検出の除去: ユニフォームの一部などを小さな枠で誤検出することがあるため、
    # そのフレームの枠面積の中央値の40%未満の小さい枠は除外する(ex5と同じ)
    if boxes:
        areas = [(x2 - x1) * (y2 - y1) for _, x1, y1, x2, y2 in boxes]
        min_area = 0.4 * np.median(areas)
        boxes = [b for b, a in zip(boxes, areas) if a >= min_area]

    cur_centers = {}
    moving = 0
    for tid, x1, y1, x2, y2 in boxes:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cur_centers[tid] = (cx, cy)

        # 前のフレームの同じIDの中心座標との距離を移動量とする
        # (前のフレームにそのIDがない場合は移動量を判定できないので静止扱い)
        if tid in prev_centers:
            px, py = prev_centers[tid]
            dist = np.hypot(cx - px, cy - py)
        else:
            dist = 0.0

        if dist >= MOVE_TH:
            color = (0, 0, 255)  # BGRで赤: 4px以上移動
            moving += 1
        else:
            color = (0, 255, 0)  # BGRで緑: 4px未満
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    prev_centers = cur_centers

    # 赤枠(移動中)のヘルメットが3個以上なら TEAM MOVING、そうでなければ TEAM STATIONARY
    if moving >= TEAM_TH:
        status, s_color = "TEAM MOVING", (0, 0, 255)       # 赤
    else:
        status, s_color = "TEAM STATIONARY", (0, 255, 0)   # 緑

    # スナップ判定:
    # STATIONARY のフレームが続いた数を数えておき、MOVING になった瞬間に
    # それまでの STATIONARY が30フレーム(1秒)以上続いていればそのフレームをスナップとする
    snap = False
    if status == "TEAM MOVING":
        if still_count >= SNAP_FRAMES:
            snap = True
            snap_frames.append(frame_no)
            snap_show = int(fps)  # 1秒間 "SNAP" を表示する
            print(f"*** SNAP: frame {frame_no} ({frame_no / fps:.2f} s)  "
                  f"直前の STATIONARY {still_count} フレーム ***")
        still_count = 0
    else:
        still_count += 1

    cv2.putText(frame, f"helmet: {len(boxes)}  moving: {moving}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, f"frame: {frame_no}  stationary: {still_count}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # 文字列の幅を求めて、画面の右上(右端から10px)に表示する
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
    (tw, th), _ = cv2.getTextSize(status, font, scale, thick)
    # 芝生の上でも読めるよう、文字の後ろに黒い四角を敷く
    cv2.rectangle(frame, (w - tw - 20, 0), (w, th + 20), (0, 0, 0), -1)
    cv2.putText(frame, status, (w - tw - 10, th + 10), font, scale, s_color, thick)

    # スナップ後1秒間は画面中央上に "SNAP" を表示する
    if snap_show > 0:
        text = f"SNAP (frame {snap_frames[-1]})"
        (sw, sh), _ = cv2.getTextSize(text, font, 1.5, 3)
        sx = (w - sw) // 2
        cv2.rectangle(frame, (sx - 10, 80), (sx + sw + 10, 80 + sh + 20), (0, 0, 0), -1)
        cv2.putText(frame, text, (sx, 80 + sh + 10), font, 1.5, (0, 255, 255), 3)
        snap_show -= 1

    # スナップしたフレームは画像としても保存する
    if snap:
        cv2.imwrite(os.path.join(base, f"ex8_snap_{frame_no}.png"), frame)

    # 30フレームごとに検出数と移動中の数をターミナルに表示
    if frame_no % 30 == 0:
        print(f"frame {frame_no}: ヘルメット {len(boxes)} 個 / 移動中 {moving} 個 -> {status}")

    # 結果の保存と表示(qキーで途中終了)
    writer.write(frame)
    cv2.imshow("ex8", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame_no += 1

cap.release()
writer.release()
cv2.destroyAllWindows()

# スナップしたフレームの一覧を表示
print("----- スナップしたフレーム -----")
if snap_frames:
    for f in snap_frames:
        print(f"frame {f} ({f / fps:.2f} s)")
else:
    print("なし")
