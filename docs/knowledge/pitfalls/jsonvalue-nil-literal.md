# Piège — `nil` dans une closure qui rend `JSONValue?` devient `.null` (2026-12-12)

**Symptôme** : une question choix avec `"instructions": 0` rendait `Question:\nnull` au lieu de
`Choose the best matching option.` (test de rendu contre Python).

**Cause** : `JSONValue` est `ExpressibleByNilLiteral`. Dans `object["instructions"].flatMap { $0.isTruthy ? $0 : nil }`,
Swift infère le type de la closure comme `JSONValue` et le `nil` devient `.null`, une valeur, au lieu de l'absence.

**Correctif** : type explicite et `Optional<JSONValue>.none` (`Question.swift`).

**Règle** : dans du code qui manipule `JSONValue?`, ne jamais écrire `nil` dans une branche ternaire ou une
closure sans annoter le type ; préférer `Optional<JSONValue>.none`.
