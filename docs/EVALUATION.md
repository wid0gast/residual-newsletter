# Evaluation

Run `residual backtest` and `residual tune` to reproduce the ranking numbers.

## Does it pick the right stories?

**Method.** We replayed four past weeks and compared the ranking with the stories linked by [TLDR AI](https://tldr.tech/ai), a newsletter edited by people. A ranking is good if the editors' picks sit near the top.

Three weeks were used for development. The fourth, the week of December 7, was collected after the ranker was first frozen.

| | Development weeks, nDCG@20 | Held-out week, nDCG@20 | Held-out picks in our top 20 |
|---|---:|---:|---:|
| Random order | 0.33 | 0.26 | 34% |
| Newest first | 0.26 | 0.22 | 33% |
| Most popular first | 0.60 | 0.49 | 56% |
| **Residual** | **0.70** | **0.56** | **67%** |

nDCG@20 runs from 0 to 1 and rewards placing the picks near the top of the first 20.

**What to make of it**

- It beats popularity on both sets. The held-out week has only 9 picks to find, so that margin could be luck.
- The held-out week is no longer untouched. The first frozen version scored 0.68 on it, against 0.41 for popularity. We then fixed two bugs in how Hacker News links are credited. That changed the set of matching picks, raised the development score and lowered this one. The fixes were right on their merits, so they stayed. A new week should be collected before the next claim.
- These weeks used only the 24 sources with copies on GitHub. The live list is larger.
- Editors are not the truth. A story they skipped may still be good. The numbers compare versions of our ranker with each other. They are not a grade.
- Papers are left out, because TLDR links very few.

**Which signals matter?** Each row removes one signal.

| Without | Development | Held-out |
|---|---:|---:|
| (nothing removed) | 0.70 | 0.56 |
| Corroboration | 0.59 | 0.42 |
| Popularity | 0.65 | 0.53 |
| Audience fit | 0.68 | 0.37 |
| Source trust | 0.71 | 0.54 |
| Evidence | 0.72 | 0.61 |
| Novelty | 0.70 | 0.56 |

Corroboration helps most consistently. **Evidence lowers agreement with these editors.** We keep it because our readers want claims they can check, which is a choice about the product and not a finding. Novelty shows no effect because the replay has no earlier issues to compare with.

**Can tuning improve it?** Not yet. Weights chosen on two weeks and tested on the third did slightly worse than the hand-set ones (−0.01), so the tuner recommends no change.

### Ten more weeks, from live sources

The four weeks above use mirrored data and few picks. So on December 29, 2026 we collected ten past weeks, October 19 to December 21, from the full live list, with every link that TLDR AI, Import AI and Last Week in AI made in each. The weights were already set and were not changed afterwards. The weeks are stored, and `residual backtest` replays them.

| Ten live weeks | nDCG@20 | Picks in our top 20 | AUC |
|---|---:|---:|---:|
| Random order | 0.14 | 14% | 0.50 |
| Newest first | 0.07 | 9% | 0.44 |
| Most popular first | 0.36 | 32% | 0.66 |
| **Residual** | **0.57** | **49%** | **0.78** |

- **It beat popularity in eight weeks of ten.** It lost the weeks of December 7 (0.29 against 0.35) and December 14 (0.53 against 0.56).
- **Seven of the ten weeks were new to us.** The other three cover the same dates as weeks in the first set, with more sources.
- **Corroboration again matters most.** Without it the score falls to 0.47. Without trust it falls to 0.51, and without popularity to 0.54. Removing audience fit costs 0.01, and removing evidence raises the score by 0.01.
- **The changes made after the first live run did not improve this number** (0.57 before and after). They fixed what readers see: thin entries, duplicates and repeated topics.
- **These weeks are no longer unseen.** We read the issues they would have produced and found one launch printed twice in two of the ten, and makers whose own second web address counted as independent coverage. Both are fixed. The weights did not change, and neither did the score to two decimals.
- **Limits.** Popularity was read weeks later, so it includes votes that came after the issue date. Feeds that keep only their last ten or twenty entries are missing from the older weeks, and trending models are missing from all of them. Only 173 of about 913 editor links were in our pool at all, so what we collect limits us more than how we rank. (The stored lists also hold 102 scripts and advertisements, which the collector took for picks until December 29. None matched a story, so the scores are not affected.)

**Would more sources help?** We listed the sites those editors linked and we never read, and tried the five best that have a feed. Together they would have added 8 editor picks in ten weeks. We kept three: Ian Barber (3 picks), Meta Engineering (1), and Vals AI, which had none but publishes independent evaluations. Cognition's feed brought the other four, but also filled entries with "now available in Devin" notices, so we left it out. The PyTorch blog brought none. The 740 links we missed come from 350 sites, and 237 of those appear only once, so no short list of feeds would close the gap.

**Does learning from editors help?** Barely. The Thursday review moves each source's trust toward what editors picked. We replayed that over the ten live weeks, scoring each week with only what the earlier weeks had taught. The average for the last nine weeks went from 0.580 to 0.584, which is noise. The loop does no harm, and its limits keep it from doing much at all. Its main use is the list of sites worth adding.

## Does it merge the right stories?

On December 29 we grouped eleven weeks of live items, October 19 to December 28, and read every merge, leaving out those with an identical address.

| Similarity threshold | Merges | Finding |
|---:|---:|---|
| 0.60 | 37 | Misses 16 of the merges made at 0.42 |
| 0.50 | 48 | Misses 7 of them |
| **0.42** | **53** | **51 correct, 1 wrong, 1 debatable** |
| 0.35 | 69 | Adds 17. Of the 14 we read, about 6 were wrong |

The wrong one joins two unrelated open-source alternatives to OpenAI Skydive. The debatable one files a bug report about Anthropic's Rattle language under the language itself. We stay at 0.42 because a wrong merge hides a story, while a missed one only prints a related link twice.

Reading the merges also showed what was missing. A launch was printed twice when a host's "day-0 support" post arrived before the maker's own upload, and one launch was filed under another company's comment on it. Both are fixed and tested.

## Does it write the truth?

Each entry must pass these checks, or the source's own words are used:

1. Every number appears in the source, with the same unit and size. "$1.5 billion" fails if the source says million, or euros. "3 years" fails if the source says 3 months, and "five times" or "tripled" fails if the source gives no such multiple.
2. Every name and technical term appears in the source, and a version number must belong to its name. "Opus 5.2" fails if the source has only Opus 5.5 and 5.6.
3. Supporting passages are quoted, and more of them are found in the source than not.
4. No run of 12 or more words is copied into the summary, not counting figures.
5. "Why it matters" adds no percentage or multiple that the summary does not state.
6. Nothing is stated that the source states only with a "not".
7. A caveat may not say that the source leaves something out when the source mentions it. If the retry repeats this, only the caveat is dropped.
8. No links, markup, contact details, requests for keys or passwords, promotional words or overlong fields.

**How did the published issue go?** Nemotron 3 Ultra, a free model, wrote it on the evening of December 29, 2026. No model call failed.

| | Of 15 entries |
|---|---|
| Passed every check on the first draft | 13 |
| Rejected once for copying the source's wording, passed when rewritten | 2 |
| Fell back to an excerpt | 0 |

Claude then compared each statement with the closest passages in its source. That reading found two errors that the checks had passed:

- The opening said that Moonshot AI, Tencent and Z.ai had each released "long-context multimodal models". Z.ai's page says neither thing about GLM-5.4.
- The entry on OpenAI's agents listed a game among the things they made spontaneously. The source says that the employee asked them to build it.

Both passages went back to the model with the reason, through `--send-back`. The new versions passed the checks and a second reading. Nobody wrote or edited the text, and the issue says that two passages were sent back. So the checks alone would have let through two errors in 16 passages. The scheduled run has no such reader. "Why it matters" is the model's opinion and was not scored. Some of it is stronger than the evidence.

This was the second attempt that evening. In the first, Hacker News did not answer. We stopped it, because votes from there feed the ranking, and used a complete collection made at 18:45. The code now tries failed sources a second time. If Hacker News is still down, the first scheduled run is held.

The rule about units of time was added after a review in which we fed the checker deliberately wrong drafts. Run over our saved drafts, it found a real error the older checks had passed: "15,000 messages over two days". The source says "over the course of the session", which ran from one afternoon into that night. That draft is not in the published issue.

Rule 7 comes from reading the eight written entries of an earlier version of this issue next to their sources. Every statement in their summaries was supported. One caveat was not: it said Mistral gave no detail on contamination checks, but Mistral does mention "measures to exclude training-data contamination". Of the five such claims in 41 saved drafts, this was the only wrong one. The caveat has been dropped.

**How much does it catch?** We took the 26 different drafts that pass the checker and put one error at a time into the summary.

| Error put in | Caught |
|---|---:|
| A name replaced by another | 166 of 172 (97%) |
| One digit changed | 170 of 193 (88%) |
| A unit changed, such as million to billion | 27 of 34 (79%) |
| Two numbers swapped | 8 of 13 (62%) |

The first measurement gave 95%, 84%, 65% and 62%. Its misses led to the version rule and to a check on "per million". The two rules were written with these errors in view, so expect somewhat less on new ones. What still passes is mostly a changed digit that happens to match another number in a long source. On 1,534 sentences taken straight from our sources, the rules for versions, units and lost negations raised no false alarm.

**What this cannot catch:** a real number attached to the wrong thing, a misleading omission, or a poor inference. In the same review, a draft that swapped the scores of two models passed. Measuring those needs people to grade a sample of entries. That is the first thing to add with more time.

**Rules for these errors.** That review tried three. Each was measured on our own material before a decision.

| Rule | False alarms | Errors caught | Decision |
|---|---|---|---|
| A lost "not", found by overall similarity | 15 in 41 drafts, all wrong | not measured | Dropped |
| A lost "not", found by the two words after it | 0 in 41 drafts, 0 in 1,534 source sentences | 65 of 84 sentences with the "not" removed | Kept (rule 6) |
| Swapped scores, found by the name next to each score | 0 in 41 drafts | 0 of 15 swapped pairs | Dropped |

The 84 test sentences keep the source's wording. A rephrased claim is harder to catch, so expect less than 65 in 84 in practice.

## What did the first issue miss?

[The review of December 28](REVIEW-2026-12-28.md) compares it with 75 links from human editors for the same week. We printed 11, saw 14 more and never collected 50. Most of those are personal blogs and company sites outside our list. The largest single gap was lesswrong.com, with 5.

## Do the parts work?

The tests run on Python 3.10, 3.12 and 3.13. The code also passes `ruff` and `mypy`. On December 29, 2026 `actionlint` found nothing in the workflows, `pip-audit` found no known vulnerability in the packages, and `bandit` reported two harmless uses of a random generator, in the backtest and in the pause between retries. `zizmor` reports that three jobs keep their git credentials. They need them to commit the issue record.

None of the tests needs the network. Several cover mistakes made while building this: unknown popularity counted as zero, three Gemini launches merged into one, and links broken by dropping "www." Others cover hostile input: script in a headline, a source that tries to close its own tag, redirects to private addresses, forged votes and a voting campaign.

`tests/test_live_lessons.py` holds the tests for mistakes that the first live run and later reviews exposed.

**Do the tests notice a bug?** We planted 155 small ones in copies of the code, one at a time, such as `<` turned into `>=`. The tests caught 111 (72%). We added tests for the misses that matter most: trust learning, the opening, failed model replies and the address check. Most of the others change a log line or a default value.
 The published issue is rebuilt from its saved inputs and answers, and must come out word for word the same.

`data/replay/2026-12-28-*` is an older fixed input for the tests only. Claude Opus 5.6 wrote its answers before OpenRouter could be reached. It is not the published issue.
