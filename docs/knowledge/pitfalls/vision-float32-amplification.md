# Piège — la tour de vision amplifie ×100 l'arrondi fp32 : un écart de 10⁻⁴ n'est pas un bug (2026-12-12)

**Symptôme** : sur des pixels identiques, la tour de vision Swift fp32 s'écarte de la référence de 2,2·10⁻⁴
(image) à 5,7·10⁻⁴ (vidéo) en relatif, quand la tour texte reste à 2·10⁻⁶ sur 24 couches. Les petits paquets
(d3-edge, d3-lite) le reportent sur les probabilités : 2-4·10⁻⁴ sur le cas « frames ».

**Mesure** (d3.1-nano, reçu du README, écart max / max de la référence, par bloc) :

| | entrée blocs | bloc 0 | bloc 8 | bloc 10 | bloc 23 | sortie |
|---|---|---|---|---|---|---|
| Swift vs torch | 1,1e-6 | 3,6e-6 | 1,0e-5 | 1,1e-4 | 1,4e-3 | 2,2e-4 |
| torch 1 thread vs torch défaut | — | 4e-9 | 9,8e-7 | 7,5e-6 | 1,2e-4 | 4,1e-5 |

Les activations explosent à partir du bloc 10 (max 134, puis 6 339 au bloc 23 pour une moyenne de 10,8) :
les deux colonnes s'amplifient du même facteur (×120-140 du bloc 8 au bloc 23). L'écart de départ côté Swift
(~10⁻⁶ par opération) est l'arrondi fp32 ordinaire d'un autre ordre de sommation (GPU MLX contre CPU torch).

**Écarté par essai** : attention explicite fp32 avec `softmax(precise: true)` au lieu de
`MLXFast.scaledDotProductAttention` (inchangé), LayerNorm en deux passes au lieu de `MLXFast.layerNorm`
(inchangé). Le calcul sur CPU MLX n'a pas pu être essayé (dépassement de délai GPU en mêlant les appareils).

**Règle** : barre des parités de bout en bout avec images ou vidéo à 1e-3 sur les probabilités (texte 1e-4),
toujours avec la même réponse en tête ; une régression se lit bloc par bloc contre la colonne « torch contre
torch », pas contre zéro.
