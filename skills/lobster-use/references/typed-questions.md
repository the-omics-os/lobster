# Typed questions

`ask_user` pauses the run and asks the user for a decision instead of assuming an
answer. It takes a short `question` and a `context` that carries the fields; the
answer comes back as values, not as prose.

A view decides how a field is drawn and never changes the answer: `slider` (one
number in a range), `plate_map` (cells of a plate), `ontology_browser` (terms
from an ontology), `sequence` (a region read from a file), and `dashboard`
(several decisions on one screen). A profile names a domain meaning on top of a
field type, such as `interval` (a start and an end). A surface without the view
draws the plain controls, and the answer is the same.

A question can carry checks: `each_option_kept` (an answer may not drop an
option the question offered), `reason_required` (a choice must say why) and
`no_default_for` (the user chooses it, never a pre-filled value). A refused
answer is asked again with what the user got right; after repeated refusals the
supervisor is told rather than the user being asked once more. If the user
answers in free text instead of through the fields, the answer was not checked:
say how you understood it and confirm before acting on it.

Typed questions can be turned off: `lobster init` asks, `lobster config
typed-questions on` or `off` changes it later, and `lobster mcp` keeps them.
