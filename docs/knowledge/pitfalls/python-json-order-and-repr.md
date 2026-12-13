# Piège — le texte JSON doit être celui de Python, octet pour octet (2026-12-12)

**Symptôme attendu** : un état ou des critères JSON rendus autrement que par `json.dumps(ensure_ascii=False)`
changent les jetons, donc les probabilités (et la clé de la légende des scores).

**Cause** : le prompt amont contient `json.dumps` de l'état, des instructions non textuelles et des critères ;
Python garde l'ordre des clés (dernier doublon gagnant, à la position du premier), sépare par `", "` et `": "`,
écrit les flottants avec `repr` (`1e-07`, `1e+16`, `100.0`, `-0.0`) et les entiers géants tels quels.
`JSONSerialization` ou `JSONDecoder` perdent l'ordre et le format.

**Correctif** : `JSONValue` ordonné, `JSONParser` maison (entier vs flottant comme Python, NaN refusé, paires de
substitution), `PythonJSON.dumps` (dont `floatRepr`). Fixtures : 26 valeurs générées par Python
(`Scripts/reference/make_fixtures.py`), test `FormatTests.pythonJSONText`.

**Règle** : tout texte JSON qui entre dans un prompt ou une réponse passe par `PythonJSON`.
