# Décision — six paquets d3, deux modes d'attention, un seul code (2026-12-12)

**Contexte** : vllm-sr publie neuf paquets d3 `qwen3_5` au même format (`d3-code-readout-v1`, 255 codes, prompt
`d3`, même tokenizer, même gabarit, mêmes configs de prétraitement). Deux générations de runtime :
`prefix_bidir` (d3.1-nano, d3-turbo, d3-ultra : `StateOnce`, chemin composé, `reason` sur les erreurs) et
`noncausal_full_attention` (d3-edge, d3-lite, d3-nano, d3-mini, d3-flash, d3 : runtime de d3-lite @ 6c01fba, même
`d3_runtime.py` sauf d3 27B, ni assets ni `reason`).

**Choix** :
- Un seul `D3Runtime`. `noncausal_full_attention` = la passe d'état appliquée à chaque prompt complet (état +
  bloc question), en lot, remplissage à droite avec masque de clés ; les médias et l'embedding de l'état sont
  calculés une fois et diffusés. Positions : celles de l'état, puis le texte de la question à `max + 1`. Équivalent
  au remplissage à gauche de l'amont (RoPE ne dépend que des écarts de position ; le scan causal ne voit pas le
  remplissage qui suit).
- Le comportement de génération suit `attention_mode` : sans `reason`, sans chemin composé (assets refusés, Box /
  track = question invalide via `normalize_question`), `usage.input_tokens` = somme des prompts complets.
- Poids en plusieurs fichiers : `model.safetensors.index.json` ; les fichiers doivent tenir exactement les
  tenseurs que l'index nomme. Aucun `lm_head` dans ces checkpoints. `output_gate_type: swish` (d3 27B) est ignoré
  par `qwen3_5` dans transformers 5.17 : rien à porter.
- Catalogue `D3Package` généré (`Scripts/reference/make_packages.py` : révision figée, tailles et SHA-256 de l'API
  LFS du Hub ou du fichier haché) ; `D3Weights` reste l'alias de d3.1-nano. `--package` dans la CLI.
- Précision minimale recommandée par paquet (`lowestBits`), mesurée contre la référence fp32 de chaque paquet :
  4 bits change une réponse en tête sur d3-edge (image), d3-lite (texte) et d3-nano (JSON, |Δp| 0,38) → 8 bits ;
  d3.1-nano, d3-mini, d3-flash gardent 4 bits. La CLI refuse les profils en dessous.
- Refusés au chargement, pas approchés : Box / track, images dans les questions, `prompt_layout`,
  `temperature_by_questions` (d3-turbo, d3-ultra) ; mode `causal`.

**Pas porté** : d3 (27B, 52 Go ; référence fp32 sur CPU impossible en 96 Go), d3-turbo, d3-ultra (fonctions
ci-dessus).

**Preuve** : `RealPackageParityTests` sur les six paquets (dumps `Scripts/reference/dump_package.py`, runtime de
chaque paquet en fp32 CPU) ; journal `log.md` du 2026-12-12.
