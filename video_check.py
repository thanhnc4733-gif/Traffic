"""
video_check.py - Kiểm tra chất lượng video đầu vào
Công việc của Hoàng: Kiểm tra chất lượng video trước khi đưa vào hệ thống

Cách dùng:
    python video_check.py video.mp4
    python video_check.py          ← tự tìm tất cả .mp4 trong thư mục hiện tại
"""

import cv2
import sys
import os
import glob


def check_video(video_path: str) -> dict:
    """Kiểm tra thông tin và chất lượng một file video."""
    result = {
        "file": video_path,
        "exists": False,
        "readable": False,
        "warnings": [],
        "errors": [],
    }

    # Kiểm tra file tồn tại
    if not os.path.exists(video_path):
        result["errors"].append("File không tồn tại")
        return result
    result["exists"] = True

    # Kiểm tra dung lượng
    size_mb = os.path.getsize(video_path) / (1024 * 1024)
    result["size_mb"] = round(size_mb, 2)

    # Mở video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        result["errors"].append("Không mở được video (sai codec hoặc file bị lỗi)")
        return result
    result["readable"] = True

    # Lấy thông tin cơ bản
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])
    duration_s = total_frames / fps if fps > 0 else 0

    result.update({
        "resolution": f"{width}x{height}",
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "duration_s": round(duration_s, 1),
        "duration_str": f"{int(duration_s // 60)}:{int(duration_s % 60):02d}",
        "codec": fourcc.strip(),
    })

    # Kiểm tra frame đầu có đọc được không
    ret, frame = cap.read()
    if not ret:
        result["errors"].append("Không đọc được frame đầu tiên")
        cap.release()
        return result

    # Kiểm tra độ sáng trung bình (phát hiện video quá tối/sáng)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = gray.mean()
    result["brightness"] = round(brightness, 1)

    # Kiểm tra frame giữa và cuối để phát hiện lỗi giữa chừng
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
    ret_mid, _ = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 2)
    ret_end, _ = cap.read()

    cap.release()

    # ─── Đưa ra cảnh báo ───────────────────────────────────────────
    # FPS
    if fps < 15:
        result["warnings"].append(f"FPS thấp ({fps:.1f} fps) — có thể bỏ sót xe di chuyển nhanh")
    elif fps > 60:
        result["warnings"].append(f"FPS cao ({fps:.1f} fps) — xử lý chậm, nên normalize về 25-30fps")

    # Độ phân giải
    if width < 640 or height < 360:
        result["warnings"].append(f"Độ phân giải thấp ({width}x{height}) — YOLO sẽ kém chính xác")
    if width > 1920:
        result["warnings"].append(f"Độ phân giải rất cao ({width}x{height}) — nên resize để tăng tốc")

    # Độ sáng
    if brightness < 40:
        result["warnings"].append(f"Video quá tối (brightness={brightness:.0f}) — detect xe ban đêm sẽ khó")
    elif brightness > 220:
        result["warnings"].append(f"Video quá sáng (brightness={brightness:.0f}) — có thể bị overexposed")

    # Tính toàn vẹn
    if not ret_mid:
        result["warnings"].append("Không đọc được frame giữa — video có thể bị corrupt")
    if not ret_end:
        result["warnings"].append("Không đọc được frame cuối — video bị cắt đột ngột")

    # Codec
    if fourcc.strip() not in ["mp4v", "avc1", "H264", "h264", "x264"]:
        result["warnings"].append(f"Codec '{fourcc.strip()}' không phổ biến — nên convert sang H.264")

    # Đánh giá tổng thể
    if result["errors"]:
        result["status"] = "❌ LỖI"
    elif result["warnings"]:
        result["status"] = "⚠️  CẦN XỬ LÝ"
    else:
        result["status"] = "✅ ĐẠT CHUẨN"

    return result


def print_report(info: dict):
    """In báo cáo đẹp ra terminal."""
    print("\n" + "═" * 55)
    print(f"  {info['status']}  {os.path.basename(info['file'])}")
    print("═" * 55)

    if not info["exists"]:
        for e in info["errors"]:
            print(f"  ✗ {e}")
        return

    if info["readable"]:
        print(f"  📁 Dung lượng   : {info['size_mb']} MB")
        print(f"  🎞  Độ phân giải : {info['resolution']}")
        print(f"  ⏱  FPS          : {info['fps']}")
        print(f"  🕐 Thời lượng   : {info['duration_str']} ({info['duration_s']}s)")
        print(f"  🖥  Codec        : {info['codec']}")
        print(f"  💡 Độ sáng TB   : {info['brightness']}/255")
        print(f"  🖼  Tổng frames  : {info['total_frames']}")

    if info["errors"]:
        print("\n  Lỗi:")
        for e in info["errors"]:
            print(f"    ✗ {e}")

    if info.get("warnings"):
        print("\n  Cảnh báo:")
        for w in info["warnings"]:
            print(f"    ⚠  {w}")

    # Gợi ý hành động
    needs_normalize = any([
        info.get("fps", 0) not in [24, 25, 30],
        info.get("width", 0) != 1280,
        info.get("height", 0) != 720,
        info.get("codec", "") not in ["avc1", "H264", "h264"],
    ])
    if needs_normalize and not info["errors"]:
        print("\n  → Chạy video_normalize.py để chuẩn hóa file này")


def main():
    if len(sys.argv) > 1:
        videos = sys.argv[1:]
    else:
        # Tự tìm tất cả video trong thư mục hiện tại
        videos = glob.glob("*.mp4") + glob.glob("*.avi") + glob.glob("*.mov") + glob.glob("*.mkv")
        if not videos:
            print("Không tìm thấy video nào. Cách dùng: python video_check.py video.mp4")
            sys.exit(1)
        print(f"Tìm thấy {len(videos)} video, đang kiểm tra...")

    all_results = []
    for v in videos:
        info = check_video(v)
        print_report(info)
        all_results.append(info)

    # Tóm tắt nếu nhiều file
    if len(all_results) > 1:
        print("\n" + "═" * 55)
        print("  TÓM TẮT")
        print("═" * 55)
        for r in all_results:
            print(f"  {r['status']}  {os.path.basename(r['file'])}")

    print()


if __name__ == "__main__":
    main()
