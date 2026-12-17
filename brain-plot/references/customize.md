# Reference-to-Figure (`customize`) Dual-Mode Workflow

Read after `SKILL.md` when the user supplies a reference figure (PNG, PDF, PPTX slide, or published figure) and asks to replicate its look or adapt its layout to their own data.

## Dual Modes

Always confirm which mode the user wants in Round 1 (default: **House-Style Mode** unless the user explicitly asks to match the reference's colors, typography, or slide aesthetic):

| Dimension | Fidelity Mode | House-Style Mode |
|---|---|---|
| **Goal** | Match the reference figure's visual style closely for a talk, grant, or collaborator deck | Borrow only the reference's panel layout / visual hierarchy while keeping publication house standards |
| **Style scope** | **Local style box only** (`with bp.theme(...):` or per-figure spec overrides) — **never** mutate global `set_style()` or house tokens | Default `brain-paper` (or user-requested house preset) |
| **Tier-1 QA checks** (text overlap, canvas/legend clip, topomap circularity, data bounds) | Hard `FAIL` — must fix | Hard `FAIL` — must fix |
| **Tier-2 QA checks** (house canvas width/height limits, house palette/tone heuristics, non-house font scale) | Advisory `WARN` — report clearly, do not block delivery if faithful to the reference | Standard enforcement |
| **Assembly-only rule** | Strict — see `assembly_rules.md` | Strict — see `assembly_rules.md` |

## Fidelity Mode Protocol (Local Style Box)

1. **Audit the reference figure** before writing code:
   - Identify panel grid geometry (rows, columns, aspect ratios, shared legends/colorbars).
   - Extract **local style tokens**: background/transparency, palette hex colors, line widths, font family/sizes, axis style (`box` vs `cross`), polarity (`positive_up` vs `negative_up`), and annotation style.
2. **Isolate tokens in a local style box**:
   - Use a context-managed `with bp.theme(...):` (or `with bp.ppt.ppt_context(...):` for free-aspect slides) or figure-local spec keys (`colors`, `linestyles`, `cmap`, `axes`, `polarity`, `width_mm`, `height_mm`).
   - **Non-pollution guarantee**: Never call global `bp.set_style(...)` with ad-hoc reference tokens in a way that leaks into subsequent figures or mutates repository presets in `brainplot/_tokens.py`.
3. **Map data honestly**:
   - Inspect the user's actual data first (`brainplot inspect <path>`).
   - Verify every visual block in the reference has corresponding real data on disk. If a panel requires upstream statistics or signal features not present in the data, stop and follow `references/assembly_rules.md`.
4. **Evaluate QA with Tier-1 vs Tier-2 separation**:
   - Fix all Tier-1 `FAIL` issues (clipping, overlapping text, distorted topomap aspect ratio, out-of-range values).
   - Treat Tier-2 aesthetic/size deviations (e.g., wide 16:9 banner, custom collaborator palette) as advisory `WARN` and document why they match the reference in `_run.json["qa"]`.

## House-Style Mode Protocol

1. **Extract structure only**: Panel count, grid layout, comparison pairing (`overlay: "groups"` vs `"conditions"`), inset vs side topomaps, and shared colorbar/legend placement.
2. **Apply house standards**: Use `brain-paper` defaults (180 mm double-column / 88 mm single-column, `positive_up` ERP polarity, Lancet/Okabe-Ito palette, left/bottom box axes).
3. **Run full QA**: Resolve both Tier-1 `FAIL` and actionable Tier-2 `WARN` findings.
