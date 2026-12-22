# Data card: v3 training dataset

53,222 English texts, half human and half AI, in nine kinds of writing. Rebuild it with:

```bash
python -m data_pipeline.build    # 5 minutes, plus about 3 for the first download
```

It needs two inputs that are not in git: `data/AI_Human_Cleaned.csv` (from `Cleaning.py`) and
`data/test_texts/` (the frozen evaluation suites: `*.jsonl` and `split.csv`). Everything else is
downloaded from a pinned commit or checked against a SHA-256.

Every number here comes from `data_pipeline/manifest.json`, which the build writes, unless the text
says it was a one-off check. The build fails if the dataset's hash differs from the manifest.

SHA-256 of the rows: `885fcdcf58807091beb9eebc7df8e7037c126b19fdf258a49cb42c3a9863ddb0`

## Contents

| Kind of writing | Human | AI |
|---|---|---|
| Essays | 14,994 | 14,994 |
| Abstracts | 1,739 | 1,739 |
| Wikipedia | 1,731 | 1,731 |
| Reddit | 1,675 | 1,675 |
| Recipes | 1,636 | 1,636 |
| Poetry | 1,527 | 1,527 |
| Book summaries | 1,336 | 1,336 |
| News | 1,312 | 1,312 |
| Film reviews | 661 | 661 |

Train has 47,924 rows and validation 5,298. Passages of one article, and a RAID human text with the AI
texts written from the same prompt, always stay in the same split.

Columns: `text`, `label` (0 = human, 1 = AI), `domain`, `source`, `generator`, `group`, `split`.

## Sources and licences

| Source | Used | What it is | Licence |
|---|---|---|---|
| Original course dataset | 3,948 human, 14,994 AI | School essays; AI model unknown | **Not recorded. Find out before sharing the data.** |
| [ASAP 2.0](https://github.com/scrosseye/ASAP_2.0) | 3,928 human | US state test essays, grades 6 to 10 | CC BY 4.0 |
| [eLife](https://github.com/elifesciences/elife-article-xml) | 2,360 human | Insights, feature articles and editorials, 2021 or earlier | CC BY or CC0, checked per article |
| [OpenStax](https://github.com/openstax) | 4,758 human | Ten humanities, social science and business textbooks, as of June 2022 | CC BY 4.0 |
| [RAID](https://huggingface.co/datasets/liamdugan/raid) | 11,617 human, 11,617 AI | Train split without attacks, no code; 11 AI models | MIT for the collection |

RAID's human texts come from other collections (arXiv, BBC, IMDb, Reddit, Wikipedia, RecipeNLG,
poemhunter.com, book summaries). RAID's MIT licence does not settle the rights in those texts. Train on
them, but don't republish them. No dataset is committed to this repository.

**Formal human writing** was the biggest gap. eLife and OpenStax give 7,118 passages, all of which are
kept. Both are older than ChatGPT and neither appears in a test suite. They are essays and textbook
prose by professionals, not student essays.

Considered and rejected:
- **BAWE**: part of the Ghostbuster test suite.
- **IvyPanda**: the site that Ghostbuster's human essays were taken from.
- **SEFORA**: its essays cite papers from 2024 and its paper does not rule out AI help.
- **Arab College Corpus**: no licence stated.

## How it is built

1. **One spelling of everything.** Lowercase (the original essays exist only in lowercase), plain quotes
   and dashes, no accents. Otherwise a curly quote would mean "journal article".
2. **Collection traces removed.** Markdown, "Ingredients:" headings, "Sure! Here's..." openings, and name
   tags such as `student_name`. RAID's human Reddit posts lost `!` and brackets before release, so AI
   Reddit texts that contain them are left out.
3. **Altered copies dropped.** 9,826 essays with over 10% unknown words. The original dataset holds copies
   with letters swapped inside words ("ahe presidena").
4. **Near-copies dropped.** 392,577 texts that share 30% or more of their 3-word sequences with a kept one.
   The least altered copy is kept. A further 2,278 are dropped because the same text appears as both human
   and AI.
5. **Test texts kept out.** The 7,126 held-out rows, plus 4,371 texts sharing 20% or more of their 3-word
   sequences with any of 50,863 test texts (all of Ghostbuster, the MAGE out-of-distribution sets, the
   in-domain suites). In-domain test texts are also compared by the words they use, to catch altered copies.
6. **Balanced.** Equal human and AI counts in each of 11 length ranges within each kind of writing, at most
   15,000 per label. Length alone separates the labels no better than chance (AUC 0.48 to 0.51 per domain).
7. **Checked a second way.** No training text shares 20% or more of its 8-word sequences with a test text.
   The highest is 13.6%. In the 5 of 60 matches above 10% that were read in an earlier build, the shared
   part was a quote from the essay prompt or source article.

**Labels.** `data_pipeline/labels.py` is the only place that maps labels. MAGE uses 0 for machine and 1 for
human, the opposite of this repo. A test checks the flip against MAGE's own `src` column.

## Known limits

- **Topic still separates some essays.** Formal human essays are about science, history and society. The
  AI essays answer school prompts. A model can learn the topic instead of the style. AI texts written on the
  same subjects as the formal essays would fix this.
- **Old AI models.** The newest known generator is GPT-4. The essay generators are not recorded.
- **IMDb and news are not unseen.** RAID's reviews are IMDb and its news is BBC. MAGE's IMDb test set does not
  measure an unseen domain for a model trained on this data, and its CNN set is close to a seen one.
- **arXiv abstracts are from 2023 or later**, so some "human" ones may have had AI help.
- **Few non-native writers.** Some ASAP writers are English learners, but no source targets them.
- **Placeholders remain.** AI essays contain "[your name]" far more often than human ones. This is real AI
  behaviour, but an easy clue.
- **Serving must match.** Use `data_pipeline.text.normalise` at prediction time too. That changes
  `preprocess_utils.py`, so `worker/src/model.js` needs the same change and new parity tests.
