---
okf_version: "0.1"
---

# Base de connaissances — d3-swift-mlx

Journal d'ingénierie du portage de vllm-sr/d3.1-nano (bundle OKF). `log.md` porte l'historique horodaté ; les
sous-répertoires accumulent les conclusions durables. `agent-memory.md` : à lire en début de session.

## Benchmarks
- [Port Swift sur M3 Max](benchmarks/swift-m3max.md) — texte 0,12-0,13 s, image 0,89 s, vidéo 1,24 s quelle que soit la largeur (borné par le calcul) ; poids 4,43 / 2,67 / 1,72 Go ; `lean` −2 Go de pic process.
- [Référence Python amont, CPU](benchmarks/reference-python-cpu.md) — pas de backend Apple GPU : texte 17 s, image 84-111 s, vidéo 49-67 s ; sorties de référence.

## Decisions
- [Organisation du port](decisions/port-layout.md) — 100 % Swift, mlx-swift seul, référence = runtime amont sur la même machine, état une fois pour toutes les requêtes, AVFoundation, serveur en boucle locale.
- [Six paquets, deux modes d'attention](decisions/packages-and-attention-modes.md) — `noncausal_full_attention` par prompt complet, poids en plusieurs fichiers, catalogue `D3Package`, 8 bits minimum sur edge / lite / nano.
- [Profils de référence](decisions/reference-profiles.md) — 4/8/16 bits × fast/lean + variante `-text` ; quantification au chargement, vision bf16 partout ; points ouverts.

## Pitfalls
- [Texte JSON de Python](pitfalls/python-json-order-and-repr.md) — ordre des clés, séparateurs, `repr` des flottants : `PythonJSON` partout.
- [Fin de l'état en octets NFC](pitfalls/state-end-byte-offsets.md) — offsets de tokenizer en octets UTF-8, jamais en `Character`.
- [`nil` devient `.null`](pitfalls/jsonvalue-nil-literal.md) — `JSONValue` est `ExpressibleByNilLiteral` : annoter les closures.
- [Redimensionnement d'image](pitfalls/image-resize-pillow.md) — algorithme de Pillow porté ; arrondi au pair ; alpha pré-multiplié d'ImageIO.
- [AVFoundation et MPEG-4 Part 2](pitfalls/avfoundation-mpeg4-part2.md) — l'exemple vidéo du paquet est illisible ; parités sur une copie H.264.
- [Bug amont : chemin composé de d3.1-nano](pitfalls/upstream-composed-crash.md) — `AttributeError` sur une question non-objet à côté d'une question Box ; le port répond par question.
- [Amplification fp32 de la tour de vision](pitfalls/vision-float32-amplification.md) — ×100 du bloc 8 au bloc 23, comme la référence contre elle-même ; barre 1e-3 avec médias.
- [Mesure des six paquets](benchmarks/swift-packages-m3max.md) — poids, pics mémoire, jetons ; temps à refaire (GPU chargé).
- [Formats d'image et orientation vidéo](pitfalls/image-formats-and-rotation.md) — palette, 16 bits, CMYK lus comme PIL ; rotation appliquée comme OpenCV ; JPEG à 0,5 niveau.
- [Jetons d'image et grilles vidéo](pitfalls/video-merge-and-grids.md) — diviser par merge² une fois ; une grille MRoPE par groupe temporel.
- [Mesure des packs](benchmarks/swift-packs-m3max.md) — tailles, tenseurs identiques, empreinte ; gain = téléchargement.
- [Packs préquantifiés](decisions/prequantized-packs.md) — format, chargement sans bf16, publication `VincentGOURBIN/d3-mlx-packs` ; tenseurs identiques au bit, gain = téléchargement.
