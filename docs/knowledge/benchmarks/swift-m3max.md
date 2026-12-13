# Port Swift sur M3 Max — profils de référence (2026-12-12)

Machine : Apple M3 Max, 96 Go, macOS 27.2.1 ; mlx-swift 0.33.1 ; binaire Release (`Scripts/check-build.sh`).
Protocole : `Scripts/bench-references.sh 5 45` — un processus par profil, `d3 bench --runs 5` (une chauffe par type
de requête puis médiane de 5), pause entre profils, pic process par `/usr/bin/time -l`. Requêtes du README :
texte (3 questions, 219 jetons), reçu 900 × 1000 (3 questions, 1084 jetons), vidéo synthétique 16 images
640 × 360 en tableau d'images (2 questions, 1665 jetons).

## Passage B (après l'accélération du décodage d'image), machine calme

| Profil | Chargement | Poids MLX | Texte | Image | Vidéo | Pic MLX (vidéo) | Pic process (footprint) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16bit-fast | 0,55 s | 4,43 Go | 0,127 s | 0,894 s | 1,242 s | 5,69 Go | 8,16 Go |
| 16bit-lean | 0,58 s | 4,43 Go | 0,131 s | 0,900 s | 1,249 s | 5,69 Go | 6,24 Go |
| 8bit-fast | 0,64 s | 2,67 Go | 0,118 s | 0,891 s | 1,274 s | 4,27 Go | 6,68 Go |
| 8bit-lean | 0,67 s | 2,67 Go | 0,122 s | 0,928 s | 1,295 s | 4,25 Go | 4,78 Go |

## Passage A (avant l'accélération du décodage d'image : image +0,09 s), machine calme

| Profil | Chargement | Poids MLX | Texte | Image | Vidéo | Pic MLX (vidéo) | Pic process (footprint) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4bit-fast | 0,69 s | 1,72 Go | 0,118 s | 0,986 s | 1,263 s | 3,37 Go | 5,82 Go |
| 4bit-lean | 0,65 s | 1,72 Go | 0,122 s | 1,027 s | 1,288 s | 3,37 Go | 3,93 Go |
| 16bit-fast-text | 0,51 s | 3,77 Go | 0,127 s | — | — | 4,13 Go (texte) | 4,52 Go |

Les passages B de ces trois profils ont été faits pendant qu'une machine virtuelle (≈ 100 % CPU), un processus du
simulateur iOS (≈ 85 %) et une sauvegarde Time Machine tournaient, avec un GPU occupé par intermittence :
temps ×1,5 à ×2,5 et écart médiane/min de 20 %. Écartés.

## Lecture

- Le temps est le même à 4, 8 et 16 bits (±5 %) : la requête est bornée par le calcul (≈ 2 × 2,2 G paramètres ×
  jetons, ≈ 8 TFLOP/s mesurés, la moitié du pic bf16), pas par la lecture des poids. La quantification sert la
  mémoire : poids 4,43 → 2,67 → 1,72 Go.
- Décomposition d'une requête image (16 bits) : décodage + redimensionnement + patchs 0,125 s avant l'accélération du
  décodage (dont décodage 0,098 s ; la requête a ensuite gagné 0,098 s), tour vision ≈ 0,4 s (3472 patchs), passe d'état 0,335 s (927 jetons), blocs de question le reste.
- `lean` ne change pas le pic MLX d'une requête mais abaisse le pic du processus de 1,9 à 2,0 Go (cache libéré).
- Le pic process de `fast` dépasse les poids : cache MLX gardé (2 Go) et, pour 8/4 bits, le bf16 transitoire au
  chargement avant quantification.
- La première requête d'un processus coûte quelques secondes (compilation des noyaux) : `d3 serve` chauffe avant
  d'annoncer qu'il est prêt.
- Référence Python CPU sur la même machine : texte 17 s, image 84-111 s, vidéo 49-67 s
  (`reference-python-cpu.md`).
