from pathlib import Path

import cv2


def extract_video_frames(
    video_path: str | Path,
    output_dir: str | Path,
    frames_per_video: int = 8,
) -> list[Path]:
    """Extract evenly spaced frames from a video file."""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise RuntimeError(f"Video has no readable frames: {video_path}")

    if frames_per_video <= 1:
        indices = [frame_count // 2]
    else:
        indices = [
            int(i * max(frame_count - 1, 1) / (frames_per_video - 1))
            for i in range(frames_per_video)
        ]

    saved_paths = []
    for out_idx, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        out_path = output_dir / f"{video_path.stem}_frame_{out_idx:02d}.jpg"
        cv2.imwrite(str(out_path), frame)
        saved_paths.append(out_path)

    cap.release()
    if not saved_paths:
        raise RuntimeError(f"No frames extracted from: {video_path}")
    return saved_paths
