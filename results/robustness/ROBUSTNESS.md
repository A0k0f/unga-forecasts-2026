# Robustness across three test periods

The full pipeline (tuning on a validation window, refit, single test evaluation, 5 candidate/target pool
splits) was run on three separate test periods. Macro-F1 on target countries, TCIP-Mix predictor.

| | Test 2010-14 | Test 2015-19 (main) | Test 2020-25 |
|---|---|---|---|
| Train / validation | 1991-2006 / 2007-09 | 1991-2011 / 2012-14 | 1991-2016 / 2017-19 |
| Test resolutions | 418 | 502 | 649 |
| P5 panel (k=5) | 0.782 | 0.760 | 0.787 |
| 5 random countries | 0.795 | 0.765 | 0.783 |
| 5 adaptively chosen countries | **0.822** | **0.785** | **0.816** |
| 10 random countries | 0.813 | 0.786 | 0.807 |
| 20 adaptively chosen countries | 0.837 | 0.816 | 0.842 |
| Adaptive polling best at every k | yes | yes | yes |
| TCIP-Mix vs Panel kNN at k=10 | 0.813 vs 0.780 | 0.786 vs 0.729 | 0.807 vs 0.786 |
| Text only (k=0): TCIP-Mix rank of 8 | 4th | 2nd | 4th |

Robust conclusions (hold in all three periods):
- Five adaptively chosen countries predict the rest at least as well as ten random ones.
- Five well-chosen countries beat the P5 panel by 2.5-4.0 points.
- The P5 do about as well as five random countries (within +/-1.3 points), never meaningfully better.

Not robust: text-only forecasting (TCIP-Mix is 2nd-4th); the static D-optimal panel.

Notes on 2020-25: votes for sessions 75-80 come from the UN Digital Library export
(voting_all_countries_2010_2025.csv), including emergency special sessions (placed in the regular session by date).
Country names were mapped to the unvotes codes and verified: on the 169 resolutions present in both sources
(2015-19), 30,208 of 30,208 country-votes match. The export has only whole-resolution votes (no paragraph or
amendment votes) and no issue codes; issue codes were imputed from text with a classifier trained on the
hand-coded roll calls.
Command: python src/run_experiments.py --train 46 71 --val 72 74 --test 75 80 --extra-csv data/voting_all_countries_2010_2025.csv --out results_window2020
