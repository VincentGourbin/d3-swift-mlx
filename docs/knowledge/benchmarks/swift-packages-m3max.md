# Mesure — les six paquets (M3 Max 96 Go, macOS 27.2.1, 2026-12-12)

`d3 bench --package <p> --profile <bits>bit-fast --runs 5` (requêtes du README : texte 3 questions, reçu
3 questions, vidéo synthétique 8 s 2 questions), un processus par ligne, 5 s de pause. Journal brut :
`.local-runs/bench-packages.log` (non commité).

**Machine chargée** : le GPU était déjà occupé à 77-99 % par un processus étranger avant chaque passe (et
Spotlight indexait les nouveaux poids) ; d3.1-nano 16 bits texte 0,180 s contre 0,127 s à vide. **Les temps ne
sont pas publiés** ; les pics mémoire et les poids le sont (d3.1-nano : 4,79 / 5,72 Go, identiques à la mesure à
vide de `swift-m3max.md`).

| Paquet | Profil | Poids MLX | Jetons texte / image / vidéo | Pic MLX texte / image / vidéo |
|---|---|---:|---|---|
| d3.1-nano | 16bit-fast | 4,43 Go | 219 / 1 084 / 1 665 | 4,79 / 5,72 / 5,69 Go |
| d3.1-nano | 8bit-fast | 2,67 Go | idem | 3,09 / 4,05 / 4,27 Go |
| d3.1-nano | 4bit-fast | 1,72 Go | idem | 2,15 / 3,17 / 3,37 Go |
| d3-edge | 16bit-fast | 1,19 Go | 345 / 2 938 / 3 224 | 1,78 / 2,43 / 2,47 Go |
| d3-edge | 8bit-fast | 0,73 Go | idem | 1,28 / 1,97 / 2,10 Go |
| d3-lite | 16bit-fast | 1,71 Go | idem | 2,36 / 2,97 / 3,05 Go |
| d3-lite | 8bit-fast | 1,00 Go | idem | 1,62 / 2,27 / 2,37 Go |
| d3-nano | 16bit-fast | 4,43 Go | idem | 4,92 / 5,72 / 5,54 Go |
| d3-nano | 8bit-fast | 2,67 Go | idem | 3,38 / 3,96 / 3,89 Go |
| d3-mini | 16bit-fast | 9,08 Go | idem | 9,55 / 10,38 / 10,15 Go |
| d3-mini | 8bit-fast | 5,14 Go | idem | 6,00 / 6,44 / 6,32 Go |
| d3-mini | 4bit-fast | 3,04 Go | idem | 4,06 / 4,33 / 4,28 Go |
| d3-flash | 16bit-fast | 16,79 Go | idem | 17,16 / 17,98 / 18,01 Go |
| d3-flash | 8bit-fast | 9,35 Go | idem | 10,03 / 10,54 / 10,57 Go |
| d3-flash | 4bit-fast | 5,38 Go | idem | 6,23 / 6,57 / 6,61 Go |

4 bits refusé (CLI) sur d3-edge, d3-lite, d3-nano. Les paquets `noncausal_full_attention` comptent chaque prompt
complet : le reçu pèse 2 938 jetons pour 3 questions contre 1 084 en `prefix_bidir` (état une fois), d'où un
coût par requête qui croît avec le nombre de questions.

**À refaire** : les temps, sur une machine au repos (GPU < 5 % avant la passe).

## Parité par paquet (`RealPackageParityTests`, même jour)

Max |Δp| Swift fp32 contre le runtime fp32 CPU de chaque paquet (`.local-runs/parity-packages.txt`) ; « image »
inclut la requête reçu + frames ; bf16 / int8 / int4 via `D3Engine` contre la même référence fp32 (texte, JSON,
reçu).

| Paquet | texte | image | frames | clip | bf16 | int8 | int4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| d3.1-nano | 3,1e-6 | 7,8e-7 (both 5,1e-6) | 2,2e-5 | 2,0e-3 | 0,0035 | 0,022 | 0,10 |
| d3-edge | 2,1e-6 | 3,2e-5 (both 5,2e-5) | 2,3e-4 | 1,9e-2 | 0,014 | 0,039 | 0,26, réponse inversée (image.route) |
| d3-lite | 2,4e-6 | 2,1e-6 (both 1,0e-5) | 3,6e-4 | 1,9e-2 | 0,0052 | 0,014 | 0,084, réponse inversée (text.urgency) |
| d3-nano | 6,1e-6 | 1,4e-6 (both 2,7e-6) | 9,1e-5 | 1,9e-3 | 0,0074 | 0,035 | 0,38, réponse inversée (json) |
| d3-mini | 3,6e-6 | 1,8e-6 (both 2,9e-5) | 4,4e-5 | 4,5e-4 | 0,0004 | 0,0053 | 0,047 |
| d3-flash | 2,6e-6 | 2,1e-6 (both 2,7e-6) | 3,2e-5 | 1,5e-3 | 0,0031 | 0,0016 | 0,033 |
