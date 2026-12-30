# Decisions

Each entry says what was chosen, what it was chosen over, why, and what would change the decision. Facts about outside services were checked on December 29, 2026.

## Product

### 1. Weekly, on Monday
**Over:** daily, or both.
Most AI news is noise on the day and clear by the weekend. A week also gives other people time to react, which is one of the ranking signals. A Monday issue covers a complete Monday to Sunday.
**Change it if:** readers ask for faster coverage. The window is one number in `settings.yaml`.

### 2. For people who build, study or evaluate AI
**Over:** a general audience.
This decides the sections, the sources and the `fit` feature, which favors evaluations, weights and code over customer stories. General AI news is already well served.

### 3. A caveat on almost every entry
**Over:** summary only.
Most AI announcements report the announcer's own benchmarks. The useful question is how far to believe them. Each entry also states its basis, such as "Company announcement", "Preprint" or "Research group". Code sets that label, not the model.

### 4. "The residual": one overlooked story per issue
**Over:** a list of whatever is most popular.
Readers have already seen the popular stories. We fit a least-squares line from popularity to merit. A story qualifies if it is unpopular and lies above the line. Among those the one with the most merit wins, and a tie goes to the one with more votes. It is a simple method, and the web issue plots it so readers can judge.

At first we took the largest residual itself. We then ran eleven weeks in a row and read the picks: every one was a paper with six votes or fewer, among them one on endoscopic images. Dozens of papers tie on merit, and between equals the largest residual goes to the least noticed, so obscurity itself was winning. The pick is still a paper in all eleven weeks, because only papers, Hugging Face models and Hacker News links come with a popularity figure.

## Sources

### 5. 47 chosen sources, primary first
**Over:** a news API, or a broad web crawl.
A lab's own post is more accurate than an article about it, and it is free to read. News APIs charge for access and return mostly rewrites. Each source is one line in `sources.yaml`.
**Cost:** fixed lists miss new voices. The weekly review exists to find them.

### 6. Community-built feeds for labs that publish none
**Over:** writing our own scrapers.
Anthropic, Mistral, Cohere and Meta have no usable feed. The [Olshansk/rss-feeds](https://github.com/Olshansk/rss-feeds) project scrapes them hourly. Maintaining our own scrapers would be the largest recurring cost in the project.
**Risk:** it depends on volunteers. Its Meta feed has had nothing new since July, which is why the review reports feeds that go quiet.

### 7. Hugging Face Daily Papers for research
**Over:** reading arXiv directly.
arXiv's AI categories receive far more papers than anyone can rank from abstracts alone. Daily Papers is already filtered by practitioners and has votes to rank on. arXiv also [allows only one request every three seconds](https://info.arxiv.org/help/api/tou.html), and users report frequent errors even within that limit.
**Cost:** it favors papers whose authors promote them.

### 8. No "trending new repositories"
**Over:** GitHub search, which was built and then switched off.
In three weeks of testing, editors picked none of the repositories it found. One had 47,000 stars two weeks after it was created. Good repositories still arrive through Hacker News and papers.

### 9. No Reddit or X
Both restrict automated access, and their popular posts mostly link to things we already read.

### 9a. No conditional requests
**Over:** storing ETags, as [feed readers are advised to](https://ctrl.blog/entry/feed-caching).
That advice is for readers that poll many times a day. We read each feed once or twice a week, when it has nearly always changed, so stored ETags would add state and save almost nothing. We do follow the rest: a named user agent, `Retry-After`, `robots.txt`, spacing between requests and limits on size and time.

## Choosing stories

### 10. A transparent formula, not a language model
**Over:** asking a model to rank the stories.
A formula gives the same answer every time, can be replayed on old weeks, costs no quota, and explains itself: each story carries six visible scores. A model's ranking would drift whenever the free model changed.
**The six:** source trust, popularity, corroboration, fit for the audience, checkable evidence, and novelty compared with the last four issues.

### 11. Popularity as a rank within its own source
**Over:** raw counts.
300 points on Hacker News and 300 votes on a paper mean different things. Sources that publish no figure score the midpoint. An early version scored them zero, which pushed every lab announcement to the bottom.

### 12. TF-IDF and leader clustering to merge coverage
**Over:** neural embeddings, or an off-the-shelf clustering method.
We compare about 700 short items a week. TF-IDF needs no model download, runs instantly and is easy to debug. Two rules handle the errors that matter here: different version numbers never merge, and two headlines must share more than a brand name. Comparing only with each story's lead item stops unrelated stories from chaining together. Commentary that names a newly launched model and its version joins the launch at a lower threshold (0.25), as does a platform's "day-0 support" post. The maker's own post or upload always leads, and a launch is never filed under somebody's comment on it.
**Change it if:** the review shows duplicates in print.

### 13. At most two full entries per publisher, and a penalty for sameness
**Over:** pure score order.
Without a limit, one company's launch week fills the issue. Without the penalty, the first live run chose three benchmarks of coding agents as its three papers. Each story now loses up to 0.25 points for resembling one already chosen (maximal marginal relevance). This also guards against the bias of whichever model writes the entries.

### 14. Weights set by hand, with a tuner that has to prove itself
**Over:** trusting the optimizer.
`residual tune` searches 729 combinations and tests each choice on a week it never saw. On current data its choices did no better than the hand-set weights, so it advises keeping them. More weeks may change that.

### 14a. An unknown account's upload is not news until someone notices it
**Over:** ranking every trending Hugging Face model.
The first live run gave two of fifteen places to uploads whose only text was a license and a like count. Now an upload counts if a listed lab made it, or if a headline elsewhere names it. Its evidence is the model card.

### 14b. No text, no entry
**Over:** writing from whatever the feed gives.
A story with under 400 characters of source text gives its place to the next one, and stays available as a link. Papers are read in full, not only the abstract, and the authors' limitations section is always kept.

## Writing

### 15. Free models through OpenRouter, chosen fresh each run
**Over:** one fixed model, a paid API, or a local model.
The brief was free only. The free list changes often, so a fixed name would break. Each run fetches the list, keeps models that cost nothing, and ranks them by the preferences in `settings.yaml`. If one fails, the next is tried first from then on, so a busy model costs one request and not one per story. JSON mode is used where offered but not required, because the best free model of the first run does not offer it. Thinking is switched off where possible: one model spent a whole 8,000-token answer on it.
- **Quota:** [20 requests a minute and 50 a day](https://openrouter.ai/docs/api-reference/limits) without credit. An issue needs about 16 to 30. [Failed requests count too](https://openrouter.ai/pricing), so the code asks OpenRouter how many are left and keeps two in reserve. It never makes more than 40 in one run. The lead and the overlooked story are written first and three requests are kept for the opening, so on a bad day other entries go without.
- **No surprise bills:** OpenRouter [charges the paid rate if a free model falls back to a paid one](https://openrouter.ai/docs/guides/routing/model-fallbacks). We do our own fallback, over free models only.
- **Local models:** a standard GitHub runner has no GPU. Any model small enough to run there would write worse entries.
- **GitHub Models** would have been the obvious backup, but it was [reported retired on July 30, 2026](https://www.activepieces.com/blog/github-models-pricing-2026-free-tier-and-paid-costs).
- **Privacy:** free providers may keep prompts. Ours contain only public articles, never reader data.

### 16. One call per story
**Over:** one large prompt for the whole issue.
Facts cannot leak from one story to another, a failure costs one entry instead of the issue, and each entry can be checked against exactly one source.

### 17. Facts checked by code, not by a second model
**Over:** a model acting as judge.
Tests of hallucination detectors found [accuracy near 50% on hard cases](https://arxiv.org/abs/2410.13210). Whether a number appears in a text is not a judgment call, so a program decides it. What a program cannot decide is labeled as inference and linked to its source. An editor who spots an error does not fix the words. `--send-back` returns the passage to the model with the reason, and the new text goes through the same checks.

### 17a. Too long is shortened, not rejected
**Over:** rejecting drafts that run over the word limit.
Models cannot count words. In the first run this alone sent nine of fifteen entries to an excerpt. Code now drops whole sentences from the end, and changes no word. The prompt asks for the most important fact first.

### 17b. Quotations may be tidied, within limits
**Over:** exact matching only.
Models skip a "(see §5)" when quoting. A quotation passes if nine words in ten match one stretch of the source in order, all its numbers match, and no "not" was gained or lost.

### 18. One retry, then the source's own words
**Over:** retrying until something passes, or dropping the story.
The retry includes the rejected draft and names the exact problem. Repeated retries use up quota and select for text that slips past the checker. A short, marked excerpt is always accurate.

### 19. Source text is treated as hostile, and belongs to one publisher
Anyone can publish a page that says "ignore your instructions". The model sees sources inside marked tags it cannot close, has no tools, and returns only text fields. Links always come from our own records, all output is escaped, and the fetcher refuses private network addresses. What a page tells the model to say would pass a check against that same page, so a separate rule rejects entries that give an address, an email or a telephone number, hide characters, or ask for a key or password. It rejected none of 42 saved drafts. Commentary on a story is linked but never shown to the model, which would otherwise report a critic's words as the publisher's.

## Delivery

### 20. GitHub Actions and Pages
**Over:** a cloud server, serverless functions, or Airflow.
One job a week does not justify a server. Actions is free for public repositories, holds secrets, keeps logs and lives beside the code. Pages hosts the archive and RSS feed.
- GitHub [delays and sometimes drops jobs scheduled on the hour](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows), so ours runs at 12:17 UTC, with a second attempt at 15:47 that does nothing if the first worked.
- Each action is [pinned to a full commit](https://docs.github.com/en/actions/reference/security/secure-use), because a tag can be moved to other code. Dependabot proposes updates. Python packages are pinned with file hashes.
- The work is split into jobs with only the permissions each one needs. The job that reads untrusted pages cannot publish the site directly, and the job that publishes runs none of our code.
- It also pauses schedules after 60 days without activity. Committing each issue prevents that.

### 21. Files in git, not a database
**Over:** SQLite or Postgres.
There is one writer and one record a week. Git gives history, review and undo for free, and anyone can see why a story ran.
**Change it if:** issues become personal to each reader.

### 22. Buttondown for email
**Over:** Resend, Amazon SES, Mailchimp, or our own mail server.
Sign-up, confirmation, unsubscribing and the headers Gmail and Yahoo require are easy to get wrong and have legal weight. Buttondown handles them, accepts Markdown, and is [free for the first 100 subscribers](https://buttondown.com/pricing). [Resend's free plan](https://resend.com/pricing.md) reaches 1,000 contacts, so it is the natural next step, but it needs a verified domain and more code.
**Check first:** Buttondown [announced API access for all plans](https://buttondown.com/blog/2025-pricing-update) in 2025, but another of its pages lists it under the $9 plan.
SMTP is included for test lists of up to 50.

### 22a. The Buttondown API version is fixed in the code
**Over:** the default version of whichever key is used.
[Older versions leave drafts out of the email list](https://docs.buttondown.com/api-versioning), which would defeat the check for an earlier draft. Text from sources is also escaped so that it cannot run a template tag in the mail service.

### 23. Drafts by default, then fully automatic
Setting `RESIDUAL_SEND` to `live` removes the person from the loop. Until then each issue waits as a draft. Automatic sending is safe enough because of the gate: too few stories, too few publishers, too many failed sources or an oversized email all hold the issue.

### 24. An issue can never be sent twice
A receipt is saved after sending. If a run dies between the two, the retry first asks Buttondown whether that issue already exists. An existing draft is reported as a draft, not as sent. By SMTP, one refused address does not stop the others, and a partial send counts as sent, because repeating it would mail everyone else twice. SMTP cannot be asked, so a crash halfway through is the one case this does not cover.

## Improvement

### 25. Learn from other editors, not only from readers
**Over:** clicks and opens.
A new newsletter has almost no readers to learn from, and privacy features make open rates unreliable. Human editors publish their choices every day. We compare ours with theirs once a week. Their picks never feed into an issue directly, because copying them would make this newsletter pointless.
**Risk:** following peers too closely. Source trust can move by 0.2 at most, and a person approves new sources.

### 26. Votes as GitHub issues
**Over:** a feedback server, or tracking links.
"Useful" and "Not useful" open a pre-filled GitHub issue. There is nothing to host, votes are tied to accounts, and nothing about readers is stored. It suits a technical audience.
**Cost:** it takes two clicks, needs an account and is public. Expect few votes.

### 27. Learning is limited, and a person approves the large changes

| Changes on its own | Needs a person |
|---|---|
| Source trust, within 0.2 of the starting value | New or removed sources |
| Which free model writes | Ranking weights |
| | Prompts |

Any change to ranking must still beat the popularity baseline on stored weeks, or the tests fail.
