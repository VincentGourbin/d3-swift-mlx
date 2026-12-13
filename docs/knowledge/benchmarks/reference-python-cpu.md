# Référence Python amont sur M3 Max (CPU) — 2026-12-12

Runtime du paquet vllm-sr/d3.1-nano @ `2235850e`, transformers 5.17.0, torch 2.15.0, `D3.from_pretrained(device="cpu",
verify="none")` : pas de chemin rapide (« not a ROCm GPU »), `StateOnce`, noyaux torch de référence. Le runtime amont
n'a pas de backend MPS : sur Mac il tourne sur le CPU. Script : `Scripts/reference/readme_requests.py`.

| Requête du README | bf16 CPU (1er passage) | Jetons d'entrée |
|---|---:|---:|
| texte (3 questions) | 17 s | 219 |
| image (reçu 900 × 1000, 3 questions) | 111 s ; 84 s au second lancement | 1084 |
| vidéo (8 images 640 × 360, 2 questions) | 67 s (MPEG-4 Part 2) ; 49 s (copie H.264) | 913 |

Réponses (bf16) : route `returns` 0,9963, reçu 0,9948, urgence 1,7245 ; image : `returns` 0,9727, `on_receipt`
0,9941, `card` 0,9976 ; vidéo : `right` 0,9882 (0,9880 sur la copie H.264), changement de couleur 0,9800.
Ces sorties (et leurs versions fp32) sont les références des suites `Real*` ; elles vivent hors dépôt
(`$D3_PARITY_DIR`).
