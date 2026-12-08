# Data

The voting data is not stored in this repository. It comes from public sources and can be downloaded as follows.

## 1946–2019: UN General Assembly Voting Data (Voeten et al.)

These are the three files from the `unvotes` package: `un_votes.rda`, `un_roll_calls.rda` and `un_roll_call_issues.rda`. Running `src/data.py` or `src/run_experiments.py` downloads them into this folder automatically from github.com/dgrtwo/unvotes.

Original source: Erik Voeten, Anton Strezhnev and Michael Bailey, *United Nations General Assembly Voting Data*, Harvard Dataverse.

## 2020–25: UN Digital Library voting records

This is a CSV export of General Assembly voting records from the UN Digital Library (digitallibrary.un.org). It has one row per country per resolution, with these columns:

```
ms_name, ms_vote, date, year, session, resolution, title, total_yes, total_no, total_abstentions
```

`ms_vote` is Y (yes), N (no), A (abstain) or X (not voting). Save the export as `data/voting_all_countries_2010_2025.csv` to run the 2020–25 test and the live model.

On the 169 resolutions present in both sources (2015–19), 30,208 of 30,208 country-votes match.

## Official results used for scoring

`results/actual_tallies.csv` holds the official yes–no–abstain counts from UN Meetings Coverage press releases (press.un.org). The source is given for each row.
