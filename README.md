# Residual

**A weekly AI newsletter that finds, ranks, writes, checks and delivers itself, on free infrastructure.**

It is written for AI engineers, researchers and students. In statistics, a residual is what is left once the predictable part is removed. Here the predictable part is popularity. Every issue features one strong story that few people noticed, chosen by an actual regression.

**Start here:** open [`example/2026-12-28/index.html`](example/2026-12-28/index.html) to read the first issue, which covers December 21 to 27, 2026. The email version sits next to it.

**Read it online:** [wid0gast.github.io/residual-newsletter](https://wid0gast.github.io/residual-newsletter/)

**On GitHub:** [github.com/wid0gast/residual-newsletter](https://github.com/wid0gast/residual-newsletter). Work done after the deadline will appear there.

| Read this | To find out |
|---|---|
| [docs/DECISIONS.md](docs/DECISIONS.md) | Why each choice was made, and what it was chosen over |
| [docs/EVALUATION.md](docs/EVALUATION.md) | How well it works, and how we know |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | How to deploy it, and what to do when it breaks |

## How it works

```mermaid
flowchart LR
  A[47 sources] --> B[Collect<br/>last Monday to Sunday]
  B --> C[Group items<br/>into stories]
  C --> D[Score and select]
  D --> E[Fetch source text]
  E --> F[Write with a<br/>free model]
  F --> G{Every number, name<br/>and quote in the source?}
  G -- no, first time --> F
  G -- no, twice --> H[Use the source's<br/>own words]
  G -- yes --> I{Issue passes<br/>the gate?}
  H --> I
  I -- yes --> J[Web, RSS, email]
  I -- no --> K[Hold it and<br/>raise an alert]
  J --> L[Thursday review:<br/>what did editors pick<br/>that we missed?]
  L --> D
```

The language model only writes. It does not choose the stories, supply the links or decide what gets sent. Those steps are ordinary code, so they can be tested, replayed and explained.

## What it does that a simple script would not

- **It checks its own facts.** Code compares every number, unit, name and quoted passage with the source. A draft that fails goes back once with the reasons, and then the source's own words are used. [What this caught, and what it got wrong](docs/EVALUATION.md#does-it-write-the-truth).
- **It measures its own taste.** Ranking is scored against stories picked by human editors at other newsletters. Over ten past weeks of live data it scored 0.57, against 0.36 for sorting by popularity and 0.14 for random order. It beat popularity in eight of the ten.
- **It looks for what it missed.** Every Thursday it lists the stories editors chose that it ranked too low or never saw, and names sites worth adding.
- **It keeps working when things fail.** If a source is down, the others carry on. If a free model disappears, the next one is used. If none answers on Monday morning, the issue waits for a second attempt that afternoon, and then uses short excerpts.
- **It shows its work.** Each web issue lists every story considered, with its score.

## Run it

You need Python 3.10 or newer. Nothing here sends email.

```bash
bash run.sh                    # this week, live sources, results in live/site/index.html
```

It works without an API key, using excerpts. For written entries, copy `.env.example` to `.env` and add a free [OpenRouter key](https://openrouter.ai/keys).

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock && pip install --no-deps -e . && pip install pytest
pytest                         # no network needed
residual backtest              # ranking against human editors
residual build --dry-run       # show this week's selection and stop
```

### Your own issue every Monday, written by Claude

If you have [Claude Code](https://claude.com/claude-code) and a Claude plan, it can write your copy. It uses your plan and needs no API key.

```bash
bash my-week.sh                # build the latest week and open it
bash my-week.sh install        # do that every Monday at 8:00 (macOS); "uninstall" stops it
```

Only the writer changes. The sources, ranking and fact checks are the same. The Claude that writes has no tools and sees none of your settings, because it reads web pages that nobody has vetted. Your issues stay in `mine/`, which git ignores. The model is set in `config/settings.yaml`.

To improve it, open this folder in Claude Code and type `/newsletter` with what you thought, such as `/newsletter fewer model launches, more on evaluation`. Claude changes the sources, weights or prompts, runs the tests and builds the issue again.

The issue in `example/` was not made this way. A free OpenRouter model wrote it.

## What is in the box

```
config/        sources and every tunable number
prompts/       the two prompts
residual/      the pipeline, one file per stage
templates/     web, email, Markdown, text and RSS
tests/         tests, including the ranking regression gate
data/issues/   the full record of each issue
data/eval/     fourteen stored weeks and the editors' picks
data/replay/   saved inputs and answers that rebuild the first issue exactly
.github/       schedule, weekly review, tests
```

## Known limits

- **Email has been tested only against simulated services.** Buttondown and SMTP need accounts, so watch the first delivery.
- **The weekly schedule has not fired yet.** The newsletter workflow was started by hand on GitHub on December 29, 2026. It installed, built and published the site above. The issue already existed, so that run did not collect or write one. Collecting and writing have run live on a laptop.
- **Free models are often busy.** On the day of the first run, three of the four models we preferred were refusing requests. The next one down wrote the issue.
- **The checker cannot catch every error.** In a test with planted errors it caught 97% of wrong names and 88% of wrong digits, but only 62% of swapped numbers. It often misses a true number attached to the wrong claim and a "not" lost in rephrasing, and it cannot see a misleading omission or a weak inference. Reading the published issue against its sources found two errors it had passed. The model rewrote both passages, but the scheduled run has nobody to notice. "Why it matters" is therefore labeled as the model's inference.
- **The evaluation is small.** Ten live weeks with 11 to 24 matching stories each, mostly from one peer newsletter.
