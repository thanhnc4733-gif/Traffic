"""
video_normalize.py - Chuẩn hóa video về chuẩn chung cho hệ thống
Công việc của Hoàng: Đưa video về 1280x720, 25FPS, H.264 trước khi đưa vào YOLO

Chuẩn đầu ra:
  - Độ phân giải: 1280x720 (HD)
  - FPS: 25
  - Codec: mp4v (tương thích OpenCV)
  - Định dạng: .mp4

Cách dùng:
    python video_normalize.py video.mp4
    python video_normalize.py video.mp4 --fps 30 --width 1920 --height 1080
    python video_normalize.py          ← xử lý tất cả .mp4 trong thư mục
"""

import cv2
import sys
import os
import glob
import argparse
import time


# ── Cấu hình mặc định ──────────────────────────────────────────────
DEFAULT_WIDTH  = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS    = 25


def normalize_video(
    input_path: str,
    output_path: str = None,
    target_width: int = DEFAULT_WIDTH,
    target_height: int = DEFAULT_HEIGHT,
    target_fps: int = DEFAULT_FPS,
) -> bool:
    """
    Chuẩn hóa video: resize + đổi FPS + encode lại H.264.
    Trả về True nếu thành công.
    """
    if not os.path.exists(input_path):
        print(f"✗ Không tìm thấy file: {input_path}")
        return False

    # Tên output mặc định
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_normalized.mp4"

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"✗ Không mở được: {input_path}")
        return False

    # Thông tin video gốc
    orig_fps    = cap.get(cv2.CAP_PROP_FPS)
    orig_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\n  Input : {os.path.basename(input_path)}")
    print(f"          {orig_width}x{orig_height} @ {orig_fps:.1f}fps  ({total_frames} frames)")
    print(f"  Output: {os.path.basename(output_path)}")
    print(f"          {target_width}x{target_height} @ {target_fps}fps")

    # Kiểm tra nếu đã đúng chuẩn
    already_ok = (
        orig_width == target_width
        and orig_height == target_height
        and abs(orig_fps - target_fps) < 0.5
    )
    if already_ok:
        print("  ✅ Video đã đúng chuẩn, không cần xử lý.")
        cap.release()
        return True

    # Tính bước nhảy frame khi FPS gốc > target (giảm FPS)
    # Ví dụ: gốc 60fps → target 25fps: lấy mỗi 60/25 ≈ 2.4 frame
    frame_step = orig_fps / target_fps if orig_fps > target_fps else 1

    # Khởi tạo VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, target_fps, (target_width, target_height))

    if not out.isOpened():
        print("  ✗ Không tạo được file output")
        cap.release()
        return False

    frame_idx = 0
    written = 0
    start_time = time.time()

    print("  Đang xử lý", end="", flush=True)

    while True:
        # Với video FPS cao, nhảy đến frame cần đọc
        if frame_step > 1:
            target_frame = int(written * frame_step)
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

        ret, frame = cap.read()
        if not ret:
            break

        # Resize nếu cần (giữ tỉ lệ khung hình bằng letterbox)
        if frame.shape[1] != target_width or frame.shape[0] != target_height:
            frame = letterbox_resize(frame, target_width, target_height)

        out.write(frame)
        written += 1
        frame_idx += 1

        # In tiến trình mỗi 5 giây
        if time.time() - start_time > 5:
            pct = (written / (total_frames / max(frame_step, 1))) * 100
            print(f"\r  Đang xử lý: {pct:.0f}% ({written} frames)...", end="", flush=True)
            start_time = time.time()

        # Giới hạn số frame nếu gốc < target fps (không nhân frame giả)
        if frame_step <= 1 and frame_idx >= total_frames:
            break

        # Dừng khi đã đủ số frame cần cho target
        if frame_step > 1 and written >= int(total_frames / frame_step):
            break

    cap.release()
    out.release()

    elapsed = time.time() - start_time
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\r  ✅ Xong! {written} frames → {os.path.basename(output_path)} ({size_mb:.1f} MB)    ")
    return True


def letterbox_resize(frame, target_w: int, target_h: int):
    """
    Resize giữ tỉ lệ, thêm viền đen (letterbox) nếu tỉ lệ khác nhau.
    Tốt hơn cv2.resize thẳng vì không bóp méo hình.
    """
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Tạo canvas đen và dán vào giữa
    canvas = cv2.copyMakeBorder(
        resized,
        top=(target_h - new_h) // 2,
        bottom=(target_h - new_h + 1) // 2,
        left=(target_w - new_w) // 2,
        right=(target_w - new_w + 1) // 2,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    return canvas


def main():
    parser = argparse.ArgumentParser(
        description="Chuẩn hóa video về chuẩn chung cho hệ thống nhận diện xe"
    )
    parser.add_argument("videos", nargs="*", help="Đường dẫn tới video cần xử lý")
    parser.add_argument("--fps",    type=int, default=DEFAULT_FPS,    help=f"FPS đầu ra (mặc định: {DEFAULT_FPS})")
    parser.add_argument("--width",  type=int, default=DEFAULT_WIDTH,  help=f"Chiều rộng (mặc định: {DEFAULT_WIDTH})")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help=f"Chiều cao (mặc định: {DEFAULT_HEIGHT})")
    parser.add_argument("--output", type=str, default=None,           help="Tên file output (chỉ dùng khi có 1 video)")

    args = parser.parse_args()

    # Tìm video
    if args.videos:
        videos = args.videos
    else:
        videos = glob.glob("*.mp4") + glob.glob("*.avi") + glob.glob("*.mov") + glob.glob("*.mkv")
        if not videos:
            print("Không tìm thấy video nào.")
            print("Cách dùng: python video_normalize.py video.mp4")
            sys.exit(1)
        print(f"Tìm thấy {len(videos)} video, đang chuẩn hóa...")

    success = 0
    for i, v in enumerate(videos):
        out_path = args.output if (args.output and len(videos) == 1) else None
        ok = normalize_video(v, out_path, args.width, args.height, args.fps)
        if ok:
            success += 1

    print(f"\n{'═'*55}")
    print(f"  Hoàn thành: {success}/{len(videos)} video đã xử lý")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    main()
