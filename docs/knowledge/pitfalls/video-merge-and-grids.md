# Piège — jetons d'image : diviser par merge², une fois (2026-12-12)

**Symptôme** : requête image : 276 ids d'état au lieu de 927, puis `reshape` impossible dans les positions 3D.

**Cause** : `VisionGrid.tokens(merge:)` attend la taille de fusion (2) et divise par son carré ; on lui passait
déjà le carré (4) : 3472 / 16 = 217 jetons au lieu de 868.

**Aussi, vidéo** : chaque groupe temporel est sa propre grille MRoPE (t = 1) séparée par son horodatage
`<t.t seconds>` ; après une grille, la position avance de max(h, w) / 2. Le bloc d'état de la vidéo d'exemple :
807 jetons, positions identiques à `get_rope_index`.
