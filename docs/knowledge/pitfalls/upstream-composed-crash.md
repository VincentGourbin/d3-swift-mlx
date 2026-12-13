# Piège — le chemin composé de d3.1-nano plante sur une question qui n'est pas un objet (2026-12-12)

**Symptôme** : `dump_package.py` sur d3.1-nano @ 2235850, requête `mixed_invalid` (une question Box + une question
`"text"`) : le runtime amont lève `AttributeError: 'str' object has no attribute 'get'` au lieu de répondre par
question. La même requête sans question Box répond normalement (`dump_cases.py`), et les paquets
`noncausal_full_attention` (sans chemin composé) aussi.

**Cause** : `_system_one_composed` lit `question.get("type")` avant la validation de `normalize_question`.

**Choix** : le port ne reproduit pas un plantage : il répond par question (`invalid_question` pour la chaîne,
refus `box_unsupported` pour la Box). `RealPackageParityTests` n'exige l'égalité que pour les erreurs de requête
`ValueError` / `TypeError` (le contrat) et affiche les autres.

**Règle** : une exception Python autre que `ValueError` / `TypeError` dans un dump de référence est un bug amont à
noter ici, pas un comportement à copier.
