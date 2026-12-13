# AGENTS.md — instructions pour un agent qui travaille sur ce dépôt

Portage **vllm-sr/d3.1-nano → MLX Swift** (modèle de décision multimodal), plus d3-edge, d3-lite, d3-nano,
d3-mini et d3-flash (`noncausal_full_attention`). Documents en français
(`docs/knowledge/`), code, commentaires et doc utilisateur en anglais.

## 1. Démarrage d'une session

1. Lis `docs/knowledge/agent-memory.md` (état, chemins, commandes) puis la fin de `docs/knowledge/log.md`.
2. Lis `CLAUDE.md` (faits d'architecture à ne pas redériver).
3. Avant de toucher au modèle ou au prompt : les pièges de `docs/knowledge/pitfalls/`.

## 2. Règles de travail

- La référence est le runtime Python de chaque paquet (`~/Library/Caches/models/vllm-sr/<paquet>/d3_*.py` ;
  d3-lite pour toute l'ancienne génération), lu par
  `grep` d'un identifiant précis. Un comportement porté cite sa fonction amont dans l'en-tête du fichier Swift.
- Build : `Scripts/check-build.sh` après chaque fichier ; ne continue pas sur un `BUILD FAILED`.
- Tests : `Scripts/check-tests.sh <Suite>` ; jamais `swift test`, jamais en parallèle. Les suites `Real*` exigent
  `D3_MODELS_DIR` (et `D3_PARITY_DIR` pour la parité).
- Une nouvelle référence se génère avec `.venv-ref/bin/python -I Scripts/reference/<script>.py` ; jamais de
  fixture écrite à la main, jamais de dump réel ni de chemin local commité.
- Un chiffre (temps, mémoire, |Δp|) n'entre dans la doc que mesuré dans la session, consigné dans
  `docs/knowledge/benchmarks/` et `log.md`.
- Pas de push, de dépôt GitHub, d'upload ou de release sans le feu vert explicite de Vincent.

## 3. Avant de conclure

1. `Scripts/check-tests.sh` (sans filtre) vert, puis les suites `Real*` concernées avec leurs variables.
2. `python3 ~/.claude/skills/mlx-swift-patterns/scripts/apply.py scan .` : chaque occurrence corrigée ou justifiée.
3. Doc utilisateur et `CHANGELOG.md` à jour ; entrée datée dans `docs/knowledge/log.md`.
