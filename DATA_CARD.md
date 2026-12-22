# Data card: training datasets v3 and v4

This first part describes v3. [v4](#v4-v3-plus-texts-by-newer-ai-models) adds texts by newer AI models.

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
| [AI Vs Human Text](https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text) (original course dataset) | 3,948 human, 14,994 AI | School essays; AI model unknown | **None stated.** Kaggle says "Other (specified in description)", and the description gives no terms |
| [ASAP 2.0](https://github.com/scrosseye/ASAP_2.0) | 3,928 human | US state test essays, grades 6 to 10 | CC BY 4.0 |
| [eLife](https://github.com/elifesciences/elife-article-xml) | 2,360 human | Insights, feature articles and editorials, 2021 or earlier | CC BY or CC0, checked per article |
| [OpenStax](https://github.com/openstax) | 4,758 human | Ten humanities, social science and business textbooks, as of June 2022 | CC BY 4.0 |
| [RAID](https://huggingface.co/datasets/liamdugan/raid) | 11,617 human, 11,617 AI | Train split without attacks, no code; 11 AI models | MIT for the collection |

The original dataset was identified on 22 December 2026: the Kaggle file has 487,235 rows, and all 3,000 raw
rows sampled from this project's copy are in it with the same labels. Its author gathered it from "multiple
sources" that the page does not name. With no licence stated, don't republish these texts.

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

# v4: v3 plus texts by newer AI models

63,856 texts, half human and half AI. v3 stays as it is, so models trained on it remain comparable.

```bash
python -m data_pipeline.build --version v4    # numbers in data_pipeline/manifest_v4.json
```

SHA-256 of the rows: `84aff2af76ae8022b2df0725926fc4da5f68e4a7f68e81634660b2a30987fbc3`

The inputs, build steps and checks are the same as for v3. 98.8% of v3's rows are also in v4, in the same split.
No training text is a near-copy of a test text (highest 8-word overlap 13.6%).

## What is new

| Source | Used | What it is | Licence |
|---|---|---|---|
| [HAP-E-2](https://huggingface.co/datasets/browndw/human-ai-parallel-corpus-2) | 5,317 human, 5,317 AI | What a person wrote next, and what each model wrote next, after the same 500 words. Academic (1,219 per label), blogs (1,440), fiction (1,359), news articles (1,299) | MIT for the collection |
| [DropSlop student essays](https://huggingface.co/datasets/dropslop/ai-tells-student-essays) | 538 AI | Essays on US school prompts, written in December 2026 | CC BY 4.0 |

Models: GPT-5 mini, GPT-4o, GPT-4o mini, Gemma 2 27B, Llama 3 70B (HAP-E-2, about 1,060 each); GPT-5.4 mini,
Gemini 3.8 Flash, Claude Sonnet 5.5, Claude Haiku 5.5 (DropSlop, 117 to 147 each).

In HAP-E-2 both labels cover the same documents, so topic does not give the label away there.

As with RAID, HAP-E-2's MIT licence does not settle the rights in its human texts (Elsevier open-access
articles, US news sites, Project Gutenberg, blogger.com). Train on them, but don't republish them.

## What was changed or left out

- **HAP-E-2's Claude Haiku 4.5 file is not used.** Its texts are filed under the wrong documents: 0 of 500
  sampled were closest to their own opening, against 79% to 89% for the models used here.
- **HAP-E-2's podcasts and film scripts are not used.** They are not prose.
- **Every HAP-E-2 text is cut at a sentence end**, at a target of 120 to 400 words that is the same for all
  versions of a document. The models were asked for exactly 500 words, so length alone gave them away.
- **Spaces before punctuation and double hyphens** are cleaned in both labels. They were common in the human
  texts and rare in the AI ones.
- **Titles, signatures and notes** ("A Grade 8 Student", "Note: the article wasn't included") are removed from
  the DropSlop essays, because they come from that study's prompt.

## Does it help?

One-off check: the same simple model (word TF-IDF and logistic regression) trained on each version and scored
on v4's validation rows. No test suite was used. The rows come from the same sources as v4's training data, so
this shows that v3 misses newer models, not how v4 does on unseen sources.

| | Trained on v3 | Trained on v4 |
|---|---|---|
| HAP-E-2 accuracy | 75.5% | 91.0% |
| GPT-5 mini texts caught (99) | 14% | 80% |
| GPT-4o texts caught (98) | 78% | 98% |
| HAP-E-2 human texts flagged as AI | 12.6% | 10.5% |
| Human essays flagged as AI | 1.4% | 2.1% |
| Accuracy on v3's validation rows | 91.9% | 91.6% |

## Limits of v4

- **The formal essay gap is only partly closed.** Academic articles now have AI counterparts. The eLife and
  OpenStax essays still have none.
- **Few texts by the newest models:** 538, all on 15 school prompts.
- **More test domains are no longer unseen.** v4 has academic and news articles, so MAGE's PubMed and CNN sets
  are close to seen domains, and Ghostbuster's news set is closer than before.
- **Blog posts can be explicit or personal.** They come from a public blogger.com corpus.
- The other limits of v3 apply too.
