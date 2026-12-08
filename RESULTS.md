# Results: sealed forecasts vs. actual votes

_Last updated: 8 December 2026_

The forecasts in this repository were sealed on **24 November 2026 (04:40 UTC)**, before any of these votes took place. The sealed files have **not been changed since**. You can check this with the SHA-256 fingerprint in `SEAL.txt` (see "How to verify" below). This file records how the forecasts compare with the official results as the votes happen.

All tallies are **yes – no – abstain**. "Votes off" adds up the absolute misses on all three numbers. For example, forecast 158–6–11 against actual 151–8–17 is off by 7 + 2 + 6 = 15.

## Scorecard

| Item | Vote date | Actual | My model | Copy similar past votes | Copy last time |
|---|---|---|---|---|---|
| Peaceful settlement of the question of Palestine | 1 Dec 2026 | **151–8–17** | 158–6–11 (off by 15) | 157–7–11 (off by 13) | 155–10–11 (off by 12) |
| The Syrian Golan | 1 Dec 2026 | **138–7–30** | 119–11–46 (off by 39) | 110–8–57 (off by 56) | 102–11–62 (off by 72) |
| **Total, items scored so far (2)** | | | **54** | 69 | 84 |
| Jerusalem | pending | | 150–7–19 | 150–8–18 | 131–13–31 |
| Committee on the Exercise of the Inalienable Rights of the Palestinian People | pending | | 116–13–46 | 109–12–55 | 104–18–53 |
| Division for Palestinian Rights of the Secretariat | pending | | 114–15–47 | 107–18–51 | 99–30–46 |
| Special information programme on the question of Palestine | pending | | 153–7–15 | 154–8–13 | 148–12–15 |
| Situation in the temporarily occupied territories of Ukraine | pending | | 96–15–64 | 100–15–61 | 88–18–70 |

Source for the actual results: UN Meetings Coverage, GA/12811 (1 December 2026). The official counts are in `results/actual_tallies.csv`. To recompute this table, run `python scripts/score_tallies.py`.

**The comparison methods:**
- *Copy similar past votes:* each country's votes on the 5 most similar past resolutions, weighted by similarity.
- *Copy last time:* each country repeats its vote on the single most similar past resolution, which is usually last year's version of the same item.

## What the first two votes show

- **Palestine:** all three methods were close. The two simple methods were slightly closer than the model.
- **Syrian Golan:** support rose sharply, from 123 yes votes last year to 138. Every method underestimated the rise, and the model's miss was the smallest.
- **Overall so far:** the model is closest, missing by 54 votes in total against 69 and 84 for the two simpler methods. Two votes is a small sample, so this is a first public test, not a verdict.

## First country-level check (Syrian Golan, "no" votes)

According to news reports of the UN announcement, the seven countries voting **no** on the Syrian Golan were Colombia, Israel, Micronesia, Palau, Papua New Guinea, Paraguay and the United States. Here they are ranked by the model's sealed probability of a "no" vote, out of 192 countries:

| Country | Model's rank for "no" | Sealed forecast |
|---|---|---|
| Israel | 1 | no |
| United States | 2 | no |
| Micronesia | 3 | no |
| Palau | 5 | no |
| Papua New Guinea | 16 | abstain |
| Paraguay | 52 | abstain |
| Colombia | 87 | yes |

- **Caught:** 4 of the 7 "no" votes were among the model's top 5.
- **Missed:** Colombia's "no" was the biggest surprise relative to its past voting.
- **Wrong the other way:** the model also expected Canada, Australia and the Marshall Islands to vote no, and none of them did.

The full country-by-country scoring for every item will follow once the UN Digital Library publishes the official voting records. It will use `scripts/score_countries.py`.

## How to verify the seal

The SHA-256 fingerprint in `SEAL.txt` was computed from the three forecast files joined together in this order: `sealed_forecasts_country.csv`, `sealed_forecasts_summary.json`, `sealed_forecasts_meta.json`. To check it on macOS or Linux:

```
cat sealed_forecasts_country.csv sealed_forecasts_summary.json sealed_forecasts_meta.json | shasum -a 256
```

The output should match the value in `SEAL.txt`. GitHub's commit history also shows that the files were uploaded on 24 November 2026 and have not been modified since.

## Changelog

- **24 Nov 2026:** forecasts sealed and published.
- **8 Dec 2026:** added this results file, with the 1 December results for Palestine and the Syrian Golan and a first country-level check on the Golan "no" votes. Also added the full source code (`src/`), the scoring scripts, the robustness results, METHODS.md, a README and a license.
