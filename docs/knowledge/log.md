# Journal

## 2026-12-12 — portage complet en une session

- Paquet `vllm-sr/d3.1-nano` @ `2235850e` téléchargé (617 tenseurs, 4,43 Go) ; runtime amont lancé sur le CPU
  (pas de backend MPS) : sorties des trois requêtes du README (`benchmarks/reference-python-cpu.md`).
- Dumps fp32 du chemin texte (3 cas, toutes les couches) ; Swift : erreur relative ≤ 3,2·10⁻⁶ sur 24 couches,
  logits à 1,2·10⁻⁵.
- Prompt, questions, réponses : fixtures générées par le Python amont (96 prompts, 26 valeurs JSON, réponses,
  hissage) ; un bogue trouvé (`nil` → `.null`, piège dédié). Tokenizer : mêmes ids et blocs d'état que transformers.
- Images : redimensionnement de Pillow porté (torchvision ≈ Pillow à 2 niveaux près) ; tour vision à 2·10⁻⁴ ;
  requête image fp32 à 8·10⁻⁷. Bogue de comptage de jetons (merge² appliqué deux fois, piège dédié).
- Vidéo : AVFoundation ne lit pas l'exemple (MPEG-4 Part 2, piège dédié) ; parités sur copie H.264 (4·10⁻³ par le
  décodeur, 2·10⁻⁵ en tableau d'images).
- Cas limites (assets, refus Box/track/images dans une question, score refusé, questions invalides, jetons
  littéraux, moyenne des permutations, erreurs de requête) : 9 requêtes identiques à l'amont.
- bf16 / int8 / int4 de bout en bout contre torch bf16 : même option en tête partout ; |Δp| max 0,0065 / 0,0028 /
  0,045.
- CLI `d3` (info, download, references, ask, serve, bench) ; serveur au contrat de `d3_server.py`, boucle locale ;
  essais curl (dont corps découpé).
- Profils de référence mesurés (`benchmarks/swift-m3max.md`) ; une requête est bornée par le calcul (≈ 8 TFLOP/s) ;
  décodage d'image accéléré (allocations par pixel retirées : requête image 0,992 → 0,894 s). Un passage de banc perturbé par
  une VM, le simulateur et Time Machine a été écarté.
- Build contre mlx-swift 0.31.6 exact (borne basse, copie hors dépôt) : OK ; requête du reçu à 10⁻⁴ de 0.33.1.
- Scan `mlx-swift-patterns` (28 patterns) : le premier passage était aveugle (dépôt git sans fichier suivi :
  `git ls-files` vide) ; relancé sur une copie sans `.git` : 6 occurrences. MLX-002 × 5 VOULU (blocs fp32 qui
  recastent : tables RoPE texte castées vers le dtype d'activation, rotation vision recastée, readout fp32 par
  contrat) ; MLX-009 × 1 RÉEL latent (`patchEmbed` jamais quantifié, mais cast vers `weight.dtype`) : corrigé
  (dtype de `posEmbed`). Dépendance `swift-mlx-profiler` inutilisée retirée.
- Relecture de l'advisor : téléchargement à neuf vérifié (8 fichiers épinglés seuls : download, --verify, info,
  ask image, tokenizer) ; formats d'image et rotation vidéo corrigés (piège dédié) ; notices complètes ; `serve`
  chauffe aussi la vision.
- 2026-12-12 : `D3Core` compile pour iOS (`generic/platform=iOS`, Release) après remplacement de
  `homeDirectoryForCurrentUser` (indisponible sur iOS) par `NSHomeDirectory()` dans `HubToken`. Pas encore exécuté
  sur un appareil. Relevé des autres tailles D3 (config.json / decision_config.json du Hub) : même architecture
  `qwen3_5`, mais d3, d3-lite, d3-edge, d3-nano, d3-mini, d3-flash sont en `noncausal_full_attention` (refusé net
  par `DecisionConfiguration`), poids découpés en plusieurs fichiers pour mini/flash/27B (non lus), d3-turbo/ultra
  ajoutent Box/track, `temperature_by_questions`, `prompt_layout: header-v1`, `lm_head` non lié, porte `swish`.
- 2026-12-12 (suite, « enchaîne ») : cinq paquets de plus. `noncausal_full_attention` porté (`TextModel.prompts`,
  `D3Runtime.runPrompts`), poids en plusieurs fichiers (`WeightStore.load(directory:)`), catalogue `D3Package`
  généré (`make_packages.py`, SHA de d3.1-nano identiques aux précédents), `--package` / `d3 packages`, nom du
  modèle tiré du manifeste. Parité `RealPackageParityTests` (dumps `dump_package.py`, runtime de chaque paquet en
  fp32 CPU) sur d3.1-nano, d3-edge, d3-lite, d3-nano, d3-mini, d3-flash : texte et image ≤ 6·10⁻⁶ (d3-edge image
  3·10⁻⁵), frames 2·10⁻⁵ à 3,6·10⁻⁴, clip ≤ 1,9·10⁻², erreurs / usage / nom identiques. Écart vision analysé
  bloc par bloc (piège « amplification fp32 »). bf16 ≤ 0,014, int8 ≤ 0,039 contre la référence fp32 ; int4
  inverse une réponse sur d3-edge (image.route, |Δp| 0,26), d3-lite (text.urgency) et d3-nano (json, 0,38) →
  `lowestBits` 8, profils 4 bits refusés par la CLI ; d3.1-nano int4 json 0,10 (inchangé, 4 bits). Bug amont noté
  (`AttributeError` du chemin composé de d3.1-nano). Banc des paquets : GPU déjà occupé à 77-99 % par un autre
  processus avant chaque passe (d3.1-nano texte 0,18 s contre 0,127 s à vide) : chiffres relatifs seulement.
- 2026-12-12 (clôture) : suite complète verte (32 tests, 12 suites, 644 s) puis `splitPasses` (une ligne par passe,
  6 paquets, ≤ 3·10⁻⁶) ; `d3 serve --package d3-lite` : health, models, POST, Box → 422 strict ; build iOS de
  `D3Core` OK ; scan patterns inchangé (5 × MLX-002 voulus). NOTICE des cinq paquets ajoutées aux notices.
  d3 27B non vérifié (son `d3_runtime.py` diffère de celui de d3-lite ; 52 Go, référence fp32 hors mémoire).
- 2026-12-13 : packs préquantifiés (étape 1 du plan iPhone, calque du moteur YuE2-mlx-swift) : format
  `d3-mlx-swift-prequantized-v1`, `d3 export-pack`, `download --pack`, catalogue `D3PackCatalogue.swift`. 9 packs
  publiés dans `VincentGOURBIN/d3-mlx-packs` (privé) @ `94830a4f`, chacun : tenseurs identiques au bit, réponses
  identiques ; SHA locaux = LFS du Hub (9/9) ; d3-edge int8 et d3.1-nano int4 retéléchargés dans un dossier vide et
  lancés seuls. Gain = téléchargement (−40 à −60 %), pas la mémoire (−0,05 à −0,1 Go). Lexar débranché : export
  dans un dossier temporaire.
