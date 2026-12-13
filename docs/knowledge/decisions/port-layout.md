# Décision — organisation du port (2026-12-12)

**Contexte** : vllm-sr/d3.1-nano est un modèle de décision (Qwen3.5-2B + tour vision 0,33 B + tête 255 codes)
livré avec un runtime Python (`d3_runtime.py`, transformers 5.17.0) qui porte presque tout le contrat : rendu du
prompt, validation des questions, réponses, médias, refus, serveur HTTP.

**Décision** :
- 100 % Swift dans le processus, mlx-swift seul (pas de mlx-swift-lm : rien à générer, une seule passe de
  lecture par bloc de question). Tokenizer : swift-transformers (`Tokenizers`), sans repli (MLX-022).
- La référence numérique est le runtime amont **sur cette machine** (CPU, torch, `verify="none"`), pas un autre
  port. Parité en deux étages (conseil de l'advisor) : fp32 tenseur par tenseur, puis bf16 de bout en bout jugé
  sur |Δp| et l'option en tête.
- Chemin unique « état une fois » (`StateOnce`) pour toutes les requêtes, y compris composées : avec le masque
  `prefix_bidir`, le bloc d'état est le même pour toutes les questions, donc une ligne par question (chemin
  composé amont) et l'état partagé donnent le même résultat (vérifié : 9 cas limites identiques, dont `assets`).
- De `d3_compose.py`, seuls le contrôle des références, le hissage `[image k]` et les refus sont portés :
  d3.1-nano n'a pas de bloc `systemone` (ni Box, ni track, ni images dans une question).
- Vidéo : AVFoundation (pas d'OpenCV/FFmpeg). Limite assumée et documentée : ni WebM, ni Matroska, ni MPEG-4
  Part 2 (piège `avfoundation-mpeg4-part2`).
- Serveur : contrat de `d3_server.py` dans une classe sans transport (`SystemOneService`, testable sans réseau),
  transport HTTP/1.1 Network.framework lié à 127.0.0.1 seulement (MLX-011) — pas d'option `--host`.
- Copié de haru-swift-mlx : `Dense`, noyau Metal Gated DeltaNet, téléchargeur épinglé, `MLXWorker`, scripts de
  build et de tests (exécution en série, deadlock ABBA de mlx-swift).
