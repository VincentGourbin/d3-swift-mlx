# Piège — la fin du bloc d'état se trouve en octets, sur du texte NFC (2026-12-12)

**Constat** : l'amont coupe le prompt entre bloc d'état et bloc de question avec `return_offsets_mapping` (positions
en caractères Python, donc en points de code) et `state_end_char`. Les offsets de swift-transformers ne sont pas
exposés et les `String.Index` Swift comptent des graphèmes.

**Correctif** : le texte est normalisé NFC comme le pré-tokeniseur Qwen, chaque jeton est ramené à ses octets par
le décodeur d'octets GPT-2 ; la fin de l'état est un offset UTF-8 ; on vérifie que les octets des jetons couvrent
exactement le texte. Testé sur 96 prompts (dont `Café`, émojis, `<|im_start|>` littéral, 3000 caractères) :
mêmes ids et même taille de bloc d'état que transformers (`RealTokenizerTests`).

**Règle** : ne jamais compter des `Character` pour un offset de tokenizer.
