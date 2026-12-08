# Forecasting the UN General Assembly

**A well-chosen handful of countries predicts UN votes better than the great powers.**

This repository holds publicly sealed forecasts for UN General Assembly votes in December 2026, the results as they come in, and the code behind them.

People trying to guess how the world will vote at the UN usually watch the five permanent members of the Security Council: the US, Russia, China, the UK and France. An analysis of nearly a million General Assembly votes from 1946 to 2025 suggests that this is a weak shortcut. Those five predict the rest of the world about as well as five countries picked at random. A small, well-chosen group does consistently better.

![Forecast quality with five known votes](figures/fig_p5_vs_chosen.png)

## Status

| | |
|---|---|
| Forecasts sealed | 24 November 2026, 04:40 UTC (SHA-256 in `SEAL.txt`) |
| Votes scored so far | 2 of 7. See **[RESULTS.md](RESULTS.md)** |
| Next update | country-by-country scoring once the UN Digital Library posts the official records |

So far, the model's sealed forecasts missed the official counts by a total of **54 votes**, against 69 and 84 for two simpler methods. That covers only two votes, so it's a first public test, not a verdict.

## What's in this repository

| Path | What it is |
|---|---|
| `SEALED_FORECASTS.md`, `SEAL.txt`, `sealed_forecasts_*.{csv,json}` | The sealed forecasts. **Never modified after 24 Nov 2026.** |
| `RESULTS.md` | Scorecard: sealed forecasts vs. official results, updated as votes happen |
| `METHODS.md` | How the model works, in plain English |
| `src/` | All model and experiment code (Python) |
| `live.py`, `seal_forecasts.py` (top level) | The two scripts exactly as published with the seal. The same code is in `src/`, which also has the modules they import |
| `scripts/score_tallies.py` | Recomputes the scorecard from the sealed files and `results/actual_tallies.csv` |
| `scripts/score_countries.py` | Country-by-country scoring from a UN Digital Library voting export |
| `results/` | Official tallies, scorecard and robustness results for three test periods |
| `figures/` | Charts used in the write-up |
| `data/README.md` | Where the voting data comes from and how to get it |

## Main findings (tested on three separate periods)

Each period was forecast using only votes from earlier years.

| Forecast quality for the other countries (macro-F1), 5 known votes | 2010–14 | 2015–19 | 2020–25 |
|---|---|---|---|
| The P5 (US, Russia, China, UK, France) | .782 | .760 | .787 |
| 5 random countries (average of many draws) | .795 | .765 | .783 |
| 5 countries chosen by the model | **.822** | **.785** | **.816** |

- Five well-chosen countries beat the P5 by 2.5 to 4 points in every period.
- They are as informative as about ten random countries.
- The P5 do about as well as five random countries, never meaningfully better.

Full details are in [`results/robustness/ROBUSTNESS.md`](results/robustness/ROBUSTNESS.md).

## How to verify the seal

```bash
cat sealed_forecasts_country.csv sealed_forecasts_summary.json sealed_forecasts_meta.json | shasum -a 256
```

The output must match the SHA-256 value in `SEAL.txt`.

## Reproducing the work

```bash
pip install -r requirements.txt
python src/run_experiments.py                  # main study (test 2015–19); the 1946–2019 data downloads automatically
python src/run_experiments.py --train 46 71 --val 72 74 --test 75 80 \
       --extra-csv data/voting_all_countries_2010_2025.csv --out results_window2020   # 2020–25 test
python src/summarize.py && python src/make_figures.py
python src/live.py fit                         # final model on all votes up to Dec 2025
python src/seal_forecasts.py                   # December 2026 forecasts
python scripts/score_tallies.py                # scorecard
```

The 2020–25 test and the live model need the UN Digital Library export described in `data/README.md`. Every random choice is seeded, so reruns reproduce the reported numbers, up to tiny floating-point differences between machines.

## Data and credits

- Votes for 1946–2019 come from Erik Voeten's *United Nations General Assembly Voting Data* (Harvard Dataverse), via the `unvotes` package.
- Votes for 2020–25 come from the UN Digital Library.
- Official results for scoring come from UN Meetings Coverage press releases.

## Author and acknowledgements

Ali Karamifard, PhD student in Industrial Engineering, University of Massachusetts Dartmouth.

The analysis code was developed with the help of AI tools. The research design, decisions and conclusions are the author's.

## License

- Code: MIT (see `LICENSE`).
- Forecasts, results and figures: CC BY 4.0. Please cite this repository (see `CITATION.cff`).
