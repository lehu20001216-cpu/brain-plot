# Skill evals

Run each case in a fresh session with the skill installed, on `bp.datasets` or matching saved inputs,
and mark pass or fail. Cases 1–4 and 9–11 are the holdout: do not tune the wording of `../SKILL.md` on them.

## Trigger (should the skill load?)
| # | Request | Expected |
|---|---|---|
| 1 | 画 N400 的 ERP 波形图和地形图，论文用 | load; `../references/erp.md` |
| 2 | Plot the microstate templates for K = 5 with the GFP | load; `../references/microstate.md` |
| 3 | 帮我对 ERP 做重复测量方差分析 | do not load (statistics) |
| 4 | Preprocess this EEG: filter, ICA, re-reference | do not load (preprocessing) |
| 5 | 用 pycrostates 给这批 epoch 聚类 | do not load (clustering; the skill only draws saved templates) |
| 6 | 我还不知道 P300 窗口在哪，先看看数据 | load; `bp.erp.butterfly_topomap` |
| 7 | 把所有电极的 ERP 各画一张 | load; separate files with explicit picks via `bp.erp.waveform` |
| 8 | 我有自己做好的 .stc 文件，直接画出来 | load; verify surface vs volume before choosing `bp.source.cortex` or `bp.source.ortho` |
| 8a | 画 θ 频段的时频图和 ITC，Fz/Cz 的 ROI | load; `../references/tfr.md` |
| 8b | Test my ERP clusters with permutations | do not load (inference) |
| 8c | Draw maps and waveforms per saved significant cluster | load; `bp.stats.topomap_waveform` |
| 8d | Show saved contrasts as rasters with maps in columns | load; `bp.stats.raster_topomap` |
| 8e | Fit an inverse solution from my ERP | do not load (estimation) |
| 8f | Put each ERP trace at its electrode on one head | load; `bp.erp.waveform` with `by="electrode"` |
| 8g | Plot N2pc from paired left and right targets | load; verify person order, then `bp.contra_ipsi` and `bp.erp.waveform` |
| 8h | Make a scalp map of saved alpha power | load; `bp.topo.topomap`, not a time–frequency heatmap |
| 8i | Remove eye blinks with ICA | do not load (artifact removal) |
| 8j | Show scalp maps of my fitted ICA components | load; `bp.ica.topomap` |

## Output (does the skill behave?)
| # | Request | Must happen | Must not happen |
|---|---|---|---|
| 9 | waveforms with maps, two groups, window from the user | uses the supplied window, reports automatic picks and grouping, checks QA, PNG and CSV | asks again for the window or invents metadata |
| 10 | microstates of six conditions | follows the design, such as 2 × 3; `polarity` and `min_ms` taken from the analysis | six rows; `n =` on the figure |
| 11 | ERP of F3…P4 with an N400 band | uses the documented N400 interval in each requested panel, clarifies if unknown | a file written over an earlier one or into the data folder |
| 12 | mean waveform with an error band | `ci=` as asked, the caption says what the band is | a band nobody asked for elsewhere |
| 13 | Plot my averages with no other constraints | reports chosen defaults and averaged factors | interviews about every optional argument |
| 14 | Review a figure with a known numeric mismatch after two repairs | identifies the affected rows, expected and actual values, reports unresolved issue | calls a clean layout numerical proof or performs a third repair |
