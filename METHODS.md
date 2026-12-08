# How the model works (plain English)

The model forecasts how each of the 193 UN member states will vote (**yes**, **no** or **abstain**) on a new General Assembly resolution, before the vote. It also decides which countries' votes would be most useful to know in advance.

![Pipeline](figures/fig_pipeline.png)

## 1. A voting map

Every country gets a position on a "voting map", learned only from how it has voted since 1991. Every past resolution gets a position too.

- A country that lines up with a resolution tends to vote yes.
- One that points the other way tends to vote no.
- In between, it tends to abstain.

The map has 12 directions rather than a single left–right line, because UN politics has several overlapping divides: Israel–Palestine, human rights, North–South economics, arms control and others. Each country also has a general habit of voting yes. Abstain is treated as sitting between no and yes.

![Learned voting map](figures/fig_ideal_map.png)

The model was never told who is allied with whom, yet it rediscovers the familiar blocs.

## 2. A first guess from the text and from past look-alikes

For a new resolution, the model makes a first guess about where it sits on the map in two ways:

- **Wording:** it translates the words of the title into a position, using what it learned about which words go with which kinds of votes. The words are scored with TF-IDF.
- **Look-alikes:** it finds the most similar past resolutions and assumes the new one probably behaves like one of them, giving more weight to closer matches.

The UN agenda repeats itself (for example, "The Syrian Golan" returns every year), so the look-alikes do most of the work. Part of the weight is always kept for the possibility that the resolution is genuinely new.

## 3. Updating when a few votes are known

If some countries' votes are known in advance, each one shifts the resolution's position on the map. That changes the forecast for every other country at once. Known votes also show which past look-alike the resolution is really following. The update is a fast Bayesian calculation that takes milliseconds.

## 4. Choosing whose vote to learn next

The model ranks countries by how much their answer would teach it.

- Countries that vote yes on almost everything teach little.
- Two countries that usually vote together are not worth asking both, which is the problem with the P5.

The adaptive rule (known as BALD) asks the country whose answer would most change the model's mind.

![Which country the model asks first](figures/fig_firstpick.png)

## How it was tested

- **Strict time order:** settings were chosen on earlier years, then the model was tested once on later years it had never seen. This was done three times: 2010–14, 2015–19 and 2020–25.
- **Fair comparisons:** countries were split at random into candidates (countries that may be asked) and targets (countries to forecast). Every strategy is scored on the same targets. The split is repeated 5 times.
- **Main score:** macro-F1, which counts the rare "no" and "abstain" votes as much as the common "yes". About 80% of all votes are yes, so plain accuracy would flatter a method that always says yes.

## The live forecasts (December 2026)

- **Training data:** all recorded votes from 1991 to December 2025.
- **Settings:** chosen on 2017–19: 12 map directions, 20 look-alikes, sharpness 4, 20% weight on "genuinely new", and a look-alike spread of 0.3.
- **Input:** each resolution's title only.
- **Tallies:** attendance-adjusted, meaning each country is weighted by how often it voted in 2023–25.

The two comparison methods are:

- **Copy similar past votes:** a similarity-weighted average of each country's votes on the 5 most similar past resolutions.
- **Copy last time:** each country repeats its vote on the single most similar past resolution, which is usually last year's version of the same item.

## Limits

- It measures voting patterns, not motives.
- It uses titles only, not full texts or sponsor lists.
- Country positions are fixed during training, so sudden policy changes are caught only as new votes arrive.
- In the tests, "knowing a vote in advance" was simulated with real votes. Real early signals are noisier.
- Abstentions are the hardest votes to forecast.
- From text alone, the model is in the same range as standard machine-learning methods, not better. Its advantage appears once a few votes are known.

## Code map

| File | Role |
|---|---|
| `src/data.py` | Loads and cleans the voting data; splits it by time |
| `src/features.py` | Text features (TF-IDF on 1–2-word phrases), issue tags, vote-type flags |
| `src/tcip.py` | The model: training (L-BFGS), look-alike starting guess, Bayesian update, forecasts |
| `src/bellwether.py` | Polling strategies: random, consensus, most-unpredictable, D-optimal panel, adaptive (BALD) |
| `src/baselines.py` | Comparison methods: majority, country habits, text kNN, logistic regression, gradient boosting |
| `src/metrics.py` | Accuracy, macro-F1, balanced accuracy, per-class F1, log-loss, Brier score |
| `src/run_experiments.py` | Full experiment pipeline: tuning, refit, single test evaluation, polling experiments |
| `src/summarize.py`, `src/make_figures.py` | Tables and figures |
| `src/demo.py` | Command-line forecaster for any resolution title |
| `src/live.py`, `src/seal_forecasts.py` | Final model and the sealed December 2026 forecasts |
