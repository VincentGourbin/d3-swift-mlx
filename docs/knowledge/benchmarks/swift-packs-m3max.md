# Packs préquantifiés — tailles, identité, empreinte (M3 Max, 2026-12-13)

Machine : Apple M3 Max 96 Go, macOS 27.2.1, build Release ; une autre session (Fluxforge, tests) chargeait le CPU
à plus de 1 100 % pendant les mesures : les temps de chargement ne sont pas publiés, seuls les tailles, l'identité
et les empreintes le sont.

Dépôt `VincentGOURBIN/d3-mlx-packs` @ `94830a4f` (privé à la création). `RealPrequantizedPackTests` sur chaque pack
(export local, puis d3-edge int8 et d3.1-nano int4 retéléchargés par `d3 download --pack` dans un dossier vide) :
tous les tenseurs identiques au bit près à la quantification au chargement, réponses identiques (texte, JSON, reçu).

| Pack | `model.safetensors` | Pack entier | Paquet bf16 | Tenseurs identiques |
|---|---:|---:|---:|---:|
| d3.1-nano int8 | 2,66 Go | 2,68 Go | 4,4 Go | 992 |
| d3.1-nano int4 | 1,72 Go | 1,74 Go | 4,4 Go | 992 |
| d3-edge int8 | 0,73 Go | 0,74 Go | 1,2 Go | 488 |
| d3-lite int8 | 1,00 Go | 1,02 Go | 1,7 Go | 848 |
| d3-nano int8 | 2,66 Go | 2,68 Go | 4,4 Go | 992 |
| d3-mini int8 | 5,14 Go | 5,15 Go | 9,1 Go | 1 222 |
| d3-mini int4 | 3,03 Go | 3,05 Go | 9,1 Go | 1 222 |
| d3-flash int8 | 9,35 Go | 9,36 Go | 16,8 Go | 1 258 |
| d3-flash int4 | 5,38 Go | 5,40 Go | 16,8 Go | 1 258 |

Pic MLX au chargement (`Memory.peakMemory`) : identique avec ou sans pack (poids quantifiés seuls ; d3-edge int8
0,78 Go en quantifiant au chargement contre 0,73 Go depuis le pack).

Empreinte process d'un `d3 ask` texte (`/usr/bin/time -l`, peak memory footprint, deux passes alternées) :

| Profil | Depuis le pack | Quantifié au chargement |
|---|---:|---:|
| d3.1-nano `4bit-lean` | 2,29 / 2,30 Go | 2,41 / 2,39 Go |
| d3-edge `8bit-lean` | 1,14 / 1,16 Go | 1,19 / 1,21 Go |

Conclusion : le pack sert le téléchargement et le disque (−40 à −60 %), pas la mémoire (−0,05 à −0,1 Go).
