# Piège — AVFoundation ne décode pas l'exemple vidéo du modèle (2026-12-12)

**Symptôme** : `assets/example-video.mp4` du paquet : `AVAssetReader` lit 0 image, erreur -11821
« Cannot Decode » (OSStatus -12137).

**Cause** : la vidéo est en MPEG-4 Part 2 (`mpeg4`, Simple Profile, `ffprobe`), que le macOS actuel ne décode plus ;
OpenCV/FFmpeg (référence amont) le lit. AVFoundation ne lit pas non plus WebM ni Matroska, que l'amont accepte.

**Correctif** : limite documentée (README, CLI, API). Les parités vidéo utilisent une copie H.264 de l'exemple
(`ffmpeg -c:v libx264 -crf 10 -pix_fmt yuv420p -profile:v high`, faite par `Scripts/reference/dump_media.py`), lue
par les deux côtés, et un cas « tableau d'images » où l'entrée est identique.

**Écart mesuré** sur la copie H.264 : AVFoundation contre OpenCV, 0,08 niveau d'écart moyen par pixel (max 93 sur
les bords de chrominance) ; probabilités fp32 à 4·10⁻³ de la référence ; même entrée en tableau d'images : 2·10⁻⁵.
