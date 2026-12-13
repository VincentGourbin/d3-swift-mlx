# Décision — profils de référence 4/8/16 bits × fast/lean (2026-12-12)

**Contexte** : standard des profils de référence (skill `mlx-swift-audit`, `references/profiles-standard.md`) :
un profil fige tous les réglages qui comptent, chaque champ est un bouton existant de `D3Engine.Options`.

**Décision (v0)** :

| Champ | fast | lean |
|---|---|---|
| Poids | bf16 épinglé ; 8 et 4 bits = tour texte quantifiée au chargement (affine, groupe 64, embedding compris) | idem |
| `cacheLimit` | 2 Go | 256 Mo |
| `clearCacheAfterRequest` | non | oui |
| `maxRowsPerPass` | 64 (valeur amont) | 16 |
| `loadVision` | oui | oui ; variante `-text` (`textOnlyVariant()`) sans tour vision |

Défaut recommandé : `16bit-fast` (numérique du checkpoint publié). Mesures : `benchmarks/swift-m3max.md`.
Le `docs/References.md` du standard est fusionné dans `docs/Benchmarks.md` (table mesurée, réglages, choix par
machine) : un seul document utilisateur pour les chiffres ; `d3 references` liste les profils.

**Choix motivés** :
- Pas de pack pré-quantifié publié : la quantification au chargement prend moins d'une seconde de plus et évite
  un second dépôt à maintenir.
- La tour vision reste en bf16 dans tous les profils (0,33 B, sensible : c'est l'étage d'entrée).
- Vision chargée dans `lean` (décision K-5 de qwen38 transposée) ; « sans vision » est une variante.
- Pas de `memoryLimit` : la charge d'une requête est petite et bornée par les budgets image/vidéo amont.

**Points ouverts** :
- Packs pré-quantifiés sur le Hub (aucune demande pour l'instant ; ne rien publier sans le feu vert de Vincent).
- Quantifier la tour vision en 8 bits pour un profil iPhone : à mesurer (parité image + vidéo).
- `maxRowsPerPass` 16 en `lean` ne change le pic qu'avec beaucoup de questions longues : à mesurer sur une requête
  de 64+ questions.
