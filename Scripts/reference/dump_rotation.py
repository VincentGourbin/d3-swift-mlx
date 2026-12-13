"""Rotated copies of the H.264 README clip and OpenCV's first frame of each (upstream applies the rotation).

usage: python -I dump_rotation.py <parity dir>     (needs ffmpeg; run dump_media.py first for the H.264 clip)
"""
import subprocess, sys
import cv2
from safetensors.numpy import save_file

out = sys.argv[1]
frames = {}
for r in ["90", "180", "-90"]:
    path = f"{out}/example-video-rot{r}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", r, "-i", f"{out}/example-video-h264.mp4",
                    "-c", "copy", path], check=True)
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    ok, frame = capture.read()
    frames[f"rot{r}"] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    print(r, frame.shape)
save_file(frames, f"{out}/video_rotation.safetensors")
