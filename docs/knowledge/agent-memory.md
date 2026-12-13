# Mémoire d'agent — d3-swift-mlx

À lire en début de session. État au 2026-12-12.

- **État** : port complet (texte, images, vidéos, assets/refus, CLI, serveur, profils), parités vertes ; cinq
  paquets de plus (d3-edge, d3-lite, d3-nano, d3-mini, d3-flash, `noncausal_full_attention`), chacun vert contre
  son propre runtime ; `D3Core` compile pour iOS (jamais exécuté sur un appareil). Dépôt local
  seulement : aucun commit, pas de GitHub (attendre le feu vert de Vincent).
- **Poids** : `~/Library/Caches/models/vllm-sr/<paquet>` (révisions dans `D3Packages.swift`, complets avec les
  `d3_*.py` amont qui servent de référence — `d3 download --package` ne prend que ce que le port lit).
- **Dumps de parité** : `~/Library/Caches/models/parity/d3/` (`text_*_float32`, `media_*`, `video_frames`,
  `cases_float32.json`, `readme_bf16.json`, `example-video-h264.mp4`, `package_<nom>.json` par paquet). Les régénérer avec les scripts de
  `Scripts/reference/` sous `.venv-ref` (transformers 5.17.0, torch 2.15.0 ; CPU, quelques minutes chacun).
- **Commandes** : `Scripts/check-build.sh` ; `Scripts/check-tests.sh [Suite]` ;
  `D3_MODELS_DIR=~/Library/Caches/models D3_PARITY_DIR=~/Library/Caches/models/parity/d3 Scripts/check-tests.sh <Real…>` ;
  `Scripts/bench-references.sh 5 60`.
- **À savoir** : l'exemple vidéo du paquet est en MPEG-4 Part 2, illisible par AVFoundation (piège dédié) ;
  `JSONValue` accepte `nil` comme littéral (piège dédié) ; le runtime amont n'a pas de backend MPS (CPU sur Mac).
- **Ouvert** : d3 27B, d3-turbo, d3-ultra (Box/track, `prompt_layout`, température par nombre de questions) ; packs pré-quantifiés (non demandés), vision 8 bits pour l'iPhone, app de test (non demandée),
  re-mesure des profils 4 bits et `-text` après l'accélération du décodage d'image sur une machine calme.
