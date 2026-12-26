# Adapting a reference

Use the user's own data. Identify what each panel represents and check for missing inputs against
`assembly_rules.md`. Credit the source design. Confirm the mode only when the request is ambiguous.

- **House-Style Mode** borrows the comparison structure and panel layout. See `compose.md`.
- **Fidelity Mode** measures a reference image with `bp.look.read`. Compare `look.describe()` with the
  original and check fonts manually. Apply corrections locally with `look.change` and `look.apply()`.
  For a PDF or slide first obtain a full-resolution image of the relevant figure.

Compare the saved PNG side by side with the reference for panel hierarchy, relative size, keys and annotations.
Separate requested departures from accidental ones. Keep QA enabled in both modes.
