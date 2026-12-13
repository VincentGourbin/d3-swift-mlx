"""Requests shared by the reference dumps and the Swift parity tests (same names on both sides)."""

ROUTE = {"type": "choice", "instructions": "Which team should handle this request?",
         "criteria": {"returns": "Refunds, replacements and damaged deliveries",
                      "billing": "Payments, invoices and charges", "technical": "Product setup and faults"}}

TEXT_CASES = {
    "readme": {
        "state": "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.",
        "questions": {"route": ROUTE,
                      "receipt": {"type": "noul", "instructions": "Does the customer have a receipt?"},
                      "urgency": {"type": "score", "instructions": "How urgent is this request?",
                                  "criteria": ["Routine", "Soon", "Today"]}},
    },
    "json": {
        "state": {"user": "Écris une fonction Python qui fusionne deux listes triées.", "lang": "fr",
                  "history": [1, 2.5, None, True], "nested": {"b": "z", "a": "ü—é"}},
        "questions": {"kind": {"type": "choice", "instructions": "What kind of work is this?",
                               "criteria": {"code": "Writing or fixing code", "math": "Mathematics",
                                            "chat": "Anything else"}},
                      "reasoning": {"type": "noul", "instructions": "Does answering this need multi-step reasoning?",
                                    "criteria": {"true": "Yes, several steps", "false": None}},
                      "lang": {"type": "choice", "criteria": {"fr": None, "en": None, "de": None}}},
    },
    "empty": {
        "state": "",
        "questions": {"q": {"type": "noul"}},
    },
}
