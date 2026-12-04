# Microstate drawing API: draft

This branch drafts two composable plotters for results already computed outside
the plotter: prepared scalp templates and integer state labels. State colors
follow the saved S numbers. Ribbon coordinates use seconds and show ms by
default. Existing spec paths, CLI, slide helpers and segmentation computation
remain unchanged.

Before marking this PR ready: share the ribbon artist with the spec code,
establish pixel parity with old microstate layouts, cover existing
`state_names`, `amp_uv`, `gfp_max_uv` and `group_labels` behavior, integrate
the shared 64-channel repeated-measures generator, build docs and execute the
full release suite. The draft's synthetic smoke case is not that full
validation.
