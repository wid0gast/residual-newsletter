# Operations

## Deploy

This takes about 15 minutes and costs nothing.

1. **Create a public GitHub repository** and push this folder to its `main` branch.
2. **Turn on Pages.** Settings, Pages, Source: GitHub Actions.
3. **Leave the default workflow permission on read-only.** Settings, Actions, General. Each job asks for what it needs.
4. **Add the model key.** Settings, Secrets and variables, Actions, New repository secret: `OPENROUTER_API_KEY`.
5. **Run it once.** Actions, Newsletter, Run workflow. The site appears at `https://<owner>.github.io/<repo>/`.

The repository already holds the issue of December 28, 2026. If that is still the latest Monday, the run will publish it and not build a new one. Delete `data/issues/2026-12-28.json` first if you want a fresh build.

### Turn on email

1. Create a [Buttondown](https://buttondown.com) newsletter and confirm your address.
2. Add the secret `BUTTONDOWN_API_KEY`.
3. Add two **variables** (the tab beside Secrets): `RESIDUAL_CHANNEL` = `buttondown`, and `RESIDUAL_SUBSCRIBE_URL` = your sign-up page.
4. Run the workflow with "Deliver by email" ticked. A draft appears in Buttondown. Read it.
5. When you are happy with a few drafts, add the variable `RESIDUAL_SEND` = `live`. From then on it sends by itself.

For a small test list instead, set `RESIDUAL_CHANNEL` to `smtp` and add the secrets `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD` and `RESIDUAL_TO`. SMTP has no draft mode, so it sends as soon as it runs.

## The week

| When (UTC) | What happens |
|---|---|
| Monday 12:17 | Build, publish, send |
| Monday 15:47 | Second attempt. Does nothing if the first worked. If no model answered the first time, or Hacker News was down, that issue was held, and this run writes it or publishes excerpts |
| Thursday 09:23 | Review: compare with human editors, read votes, adjust source trust, open a report |

The Thursday report is the only thing a person needs to read. Allow ten minutes: add sources it suggests, and remove feeds that have gone quiet.

## When something breaks

A failed run opens a GitHub issue with a link to the log.

| You see | It means | Do this |
|---|---|---|
| "issue is held" | The gate stopped it, and the log says why | Fix the cause and run again. A held issue is rebuilt automatically |
| All entries are excerpts | No free model answered in either Monday run, or the quota ran out | Check the key. Look at `prefer` and `avoid` in `settings.yaml` |
| "too little text to write from" in the log | A page blocked us or is drawn by JavaScript | Nothing. The next story took its place |
| "only N of M sources answered" | Usually a network fault | Run it again later |
| One source keeps failing | Its address changed | Update or remove it in `sources.yaml` |
| The same story appears twice | Clustering missed it | Add the pair as a test, then adjust the rules |
| A draft says something wrong | The checker cannot see it | `bash run.sh --send-back "ID=what is wrong"`, or `"intro=what is wrong"`. The model rewrites that passage and the page says so. IDs are in the issue file |
| A wrong fact was published | The checker has a gap | Correct the entry in the issue file, and add a line `"correction": "An earlier version said ..."` beside `"date"`. Rerun the workflow. The notice appears at the top of the web page. An email that has gone out is not sent again. Add the case to `test_verify_and_write.py` |

Nothing is sent when a build fails.

## Costs and limits

| | Free limit | We use |
|---|---|---|
| OpenRouter | 50 requests a day | About 16 to 30 a week, never more than 40 a run |
| GitHub Actions | Free for public repositories | Two short jobs a week |
| Buttondown | 100 subscribers | One email a week |

**Growing past 100 readers:** pay for Buttondown, or add a Resend channel in `deliver.py`. It is one function.

## Good conduct

- Entries are summaries in our own words with a link. Excerpts stay under 50 words.
- The fetcher identifies itself, obeys `robots.txt` and spaces out its requests.
- No reader data is stored in this repository. Addresses stay with the email provider.
- Every issue says that a program wrote it.
