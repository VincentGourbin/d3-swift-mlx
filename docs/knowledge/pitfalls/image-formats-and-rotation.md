# Piège — formats d'image et orientation vidéo : lire comme PIL et OpenCV (2026-12-12)

**Symptôme** (relecture de l'advisor, confirmé par test) : une PNG à palette donnait des indices répliqués en gris
(écart moyen 120 niveaux), une PNG 16 bits en gris 125 niveaux d'écart, une JPEG CMYK était refusée — réponses
fausses sans erreur pour les deux premières. Une vidéo avec métadonnée de rotation arrivait couchée.

**Cause** : `ImageDecoder` lisait les échantillons bruts en supposant gris/RGB 8 ou 16 bits. PIL `convert("RGB")` :
palette développée, gris 16 bits **écrêté à 255** (I;16 → L, pas l'octet haut), CMYK par `cmyk2rgb`, et ImageIO
livre le CMYK Adobe inversé. OpenCV ≥ 4.5 applique la rotation (`CAP_PROP_ORIENTATION_AUTO`), `AVAssetReader` non.

**Correctif** : palettes 1-8 bits et gris < 8 bits (`lowBit`), CMYK inversé + `cmyk2rgb`, gris 16 bits écrêté ;
`preferredTransform` appliqué par quarts de tour. Tests : `ImageFormatTests` (fixtures PIL de
`Scripts/reference/make_image_fixtures.py` : palette, gris+alpha, RGBA, 16 bits, WebP exacts ; CMYK ±1 ; JPEG
moyenne 0,54 niveau, max 9 — décodeur d'Apple contre libjpeg) ; `rotatedVideosMatchOpenCV` (90, 180, −90 : même
orientation, 0,07 niveau d'écart moyen).

**Règle** : un nouveau format d'entrée se teste contre la sortie de PIL / OpenCV, pas contre une image du même
décodeur ; toute disposition non gérée lève une erreur.
