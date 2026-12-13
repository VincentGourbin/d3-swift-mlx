# Décision — packs préquantifiés (2026-12-13)

**Contexte** : sur iPhone (étape 1 du plan mémoire, inspiré du moteur YuE2-mlx-swift,
`Loading/PrequantizedCheckpoint.swift` et `VincentGOURBIN/yue2-mlx-packs`), quantifier au chargement impose de
télécharger et stocker le checkpoint bf16 (4,4 Go pour d3.1-nano).

**Choix** :
- Format `d3-mlx-swift-prequantized-v1` : le `model.safetensors` du paquet source, chaque couche linéaire de la tour
  texte (embeddings compris) remplacée par `weight` uint32 / `scales` / `biases` (affine, groupe 64, exactement
  `D3Model.quantize`), tout le reste tel que publié (bf16). Métadonnées : `format`, `bits`, `group_size`,
  `source_repository`, `source_revision`. Un format `d3-*` inconnu ou des bits ≠ 4/8 sont refusés ; des `scales`
  sans métadonnées aussi (jamais relus comme du bf16).
- Un pack ne se requantifie pas : la précision demandée doit être la sienne (`D3Engine.load` lève sinon).
- Un dossier de pack se charge seul : configs, tokenizer, `MODEL_MANIFEST.json` (sinon le champ `model` des
  réponses change), readout, image d'exemple, `LICENSE` et `NOTICE` du paquet source (Apache-2.0, modification
  déclarée dans la fiche).
- Publication : un dépôt `VincentGOURBIN/d3-mlx-packs`, un dossier `<paquet>/int<bits>/` par pack, `SHA256SUMS`
  et `.sha256` (calque de yue2-mlx-packs) ; catalogue `D3PackCatalogue.swift` généré par `make_packages.py` à la
  révision publiée. 4 bits seulement pour d3.1-nano, d3-mini, d3-flash (`lowestBits`).
- CLI : un profil 8 / 4 bits prend le pack s'il est dans le dossier des modèles (`--no-pack` force la
  quantification au chargement) ; `d3 download --pack <bits>`, `d3 export-pack`.

**Mesures (M3 Max, `RealPrequantizedPackTests`)** : tenseurs identiques au bit près (d3.1-nano int4 : 992,
d3-edge int8 : 488), réponses identiques. Empreinte process d'un `ask` : d3.1-nano `4bit-lean` 2,29-2,30 Go contre
2,39-2,41 Go en quantifiant au chargement ; d3-edge `8bit-lean` 1,14-1,16 contre 1,19-1,21 Go. Le gain mémoire est
faible (MLX lit le bf16 tenseur par tenseur, jamais en entier) ; le gain réel est le téléchargement et le disque.

**Piège rencontré** : `~/Library/Caches/models/VincentGOURBIN` est un lien vers `/Volumes/Lexar/...` ; SSD
débranché → `export-pack` échoue (« couldn't be saved »). Export fait dans un dossier de modèles temporaire.
