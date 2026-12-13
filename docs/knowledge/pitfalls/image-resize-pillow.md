# Piège — le redimensionnement d'image fait partie du résultat (2026-12-12)

**Constat** : le processeur amont redimensionne en uint8 avec torchvision (`BICUBIC`, `antialias=True`) ; Core
Image, vImage ou `CGContext` donnent d'autres pixels. Mesuré : torchvision et Pillow diffèrent d'au plus 2
niveaux sur 0,02 % des pixels du reçu du README.

**Correctif** : `Resampler.swift` porte `ImagingResample` de Pillow (noyau bicubique a = −0,5 étiré à la réduction,
poids en virgule fixe 22 bits, passe horizontale puis verticale, arrondi et écrêtage 8 bits). Résultat sur le reçu :
pixels normalisés à 2 niveaux au plus, 0,018 % différents ; probabilités fp32 à 8·10⁻⁷ de la référence.

**Aussi** : `smart_resize` arrondit à la Python (au pair), facteur 32, 65 536 à 1 638 400 pixels ; ImageIO
pré-multiplie l'alpha (PIL garde la couleur stockée) : `ImageDecoder` l'annule.
