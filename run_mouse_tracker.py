import cv2
import logging
import torch
from sam2.build_sam import build_sam2_video_predictor
from pathlib import Path

from constants import DEFAULT_FRAME_EXTRACTION_STRIDE


def extract_video_to_images(
    video_fn: Path,
    output_dir: Path,
    start_idx: int,
    end_idx: int,
    stride: int = DEFAULT_FRAME_EXTRACTION_STRIDE,
):
    cap = cv2.VideoCapture(video_fn)
    frame_count = 0
    saved_frame_count = 0

    while frame_count < end_idx:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count < start_idx:
            continue

        if frame_count % stride == 0:
            img_name = output_dir / f"{saved_frame_count:05d}.jpg"
            cv2.imwrite(img_name, frame)
            saved_frame_count += 1

        frame_count += 1
    logging.info(f"Save {saved_frame_count + 1} images under {output_dir}")
    cap.release()
