# Ask my portfolio

An AI assistant that answers questions about my work. Ask it what I have built, which technologies I
have used or how a project works, and it answers **only from my CV, READMEs and source code**, citing
every claim with a link to the document or the exact lines of code on GitHub.

> 🚧 Work in progress. The project is being built in stages, one pull request per stage; see the roadmap.

## How it works

Retrieval-augmented generation (RAG):

1. **Indexing:** my CV, project READMEs and code are split into chunks (markdown by headings, code by
   functions and classes), turned into embeddings and stored in PostgreSQL with pgvector.
2. **Answering:** a question is embedded, the most relevant chunks are retrieved, and Claude answers
   from them with citations. The answer is streamed to the browser.
3. **Measuring:** an evaluation set of questions checks retrieval and answer quality, so every change
   (model, search, prompt) is compared with numbers, not impressions.

## Tech stack

| Layer      | Technology                                                                 |
| ---------- | -------------------------------------------------------------------------- |
| API        | Python 3.13, FastAPI, Pydantic v2, SQLAlchemy 2 (async), Alembic            |
| Data       | PostgreSQL 17 + pgvector                                                    |
| Embeddings | fastembed, local multilingual `embeddinggemma-300m` (768 dims) |
| LLM        | Claude (Anthropic SDK) with native citations: Haiku 5.5 by default, Sonnet 5.5 / Opus 5.5 selectable in runtime settings |
| Web        | Next.js 16, React 19, TanStack Query, client generated from OpenAPI (orval) |
| Quality    | ruff, pyright (strict), pytest + testcontainers, Vitest, GitHub Actions     |

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/), Node.js 24 with pnpm (via Corepack), Docker.

Once, after cloning:

```bash
cp .env.example .env
cp -r content.example content   # sample content; replace it with your own CV (see below)
cd web && pnpm install
```

Then, in two terminals:

```bash
cd api && uv run poe dev    # PostgreSQL + pgvector (Docker), migrations, API on http://localhost:8000
cd web && pnpm dev          # web on http://localhost:3001
```

`uv run` installs Python 3.13 and the dependencies on first use. API docs: http://localhost:8000/api/docs.

To index the content (re-run it after editing `content/`; only changed chunks are embedded again):

```bash
cd api && uv run poe index  # downloads the embedding model (~1 GB) on first run
```

To see what a question retrieves (development only, with the API running):
http://localhost:8000/api/debug/search?q=Which%20backend%20technologies%20does%20she%20know

To ask the assistant from the terminal, set `OWNER_NAME` and `ANTHROPIC_API_KEY` in `.env` (a key from
platform.claude.com; set a monthly spend limit there and keep auto-reload off), then:

```bash
cd api && uv run poe ask "Did she build a billing service?"   # real model, a fraction of a cent
```

The answer streams with its cited sources, tokens and cost. Every call goes through the guardrails
(kill switch, 500-character questions, a daily budget, $1 by default) and is logged in `llm_requests`.

Other API tasks (`check`, `test`, `format`, `openapi`, `eval-retrieval`, ...): `cd api && uv run poe`.

## Your own content

The assistant answers from the markdown files in `content/`. That folder is **git-ignored**: the
code is public, but my real CV and about-me are deployed to the server only, so they can't be bulk
downloaded from the repository and can be changed without leaving a trace in git history.

Everything indexed is public in practice: answers quote the cited passages word for word, so
keep out of `content/` anything you don't want shown (the assistant's rules only steer what it
writes).

`content.example/` holds fictional sample content (Jane Doe) used by tests and CI. To run the
assistant about yourself, put your own `cv.md` and `about.md` in `content/` (the sample folder's
README explains how to structure them).

A file can have a translation next to it: `cv.pl.md` is the Polish version of `cv.md`. A question in
Polish then searches `cv.pl.md` instead of `cv.md` (files without a translation are always searched),
so answers don't mix languages. Small models tend to copy cited passages word for word, and an
English passage in a Polish answer reads badly.

## Evaluation

Two evals measure every change, on questions with known answers:

```bash
cd api && uv run poe eval-retrieval   # free: do the right chunks come up? hit@k and MRR, per model
cd api && uv run poe eval-answers     # paid: real answers graded by a stronger model (asks first)
```

- **Retrieval:** each question is labelled with the chunks that answer it. Runs locally, no API calls,
  so it can compare embedding models in a minute.
- **Answers:** each case has a category (fact, broad, unknown, off-topic, injection), the facts a correct
  answer must contain and what it must never say. Free code checks run first (length, citations,
  contact data, verbatim copies), then Claude Sonnet 5.5 judges recall of facts, unsupported claims,
  language and refusals through the Batch API (half price, verdicts cached). The run prints its
  worst-case cost up front and stops at a cap. `--reps 3` repeats each case to find flaky ones,
  `--answer-model` compares models.

Public sample sets for the Jane Doe content: `evals/retrieval.example.yaml`, `evals/answers.example.yaml`
(set `CONTENT_DIR` to `content.example/`, index it, then pass `--dataset`). The sets about my real
CV are private, like the CV.

Results on my real CV (33 cases, private set, December 2026):

| Change | Retrieval hit@5 | Answers passed | Notes |
|---|---|---|---|
| Baseline (`paraphrase-multilingual-mpnet`) | 14/22 | 21/33 (64%) | facts recall 0.66 |
| `embeddinggemma-300m` (trained for retrieval, half the RAM) | 17/22 | — | |
| One topic per CV section | 20/22 | 22/33 | facts recall 0.83 |
| Prompt and profile fixes (longer overviews, career summary in the profile) | 20/22 | 25/33 | facts recall 0.91 |
| Polish translation of the content, searched for Polish questions | 20/22 | 27/33 (82%) | 100% answered in the question's language (was 62% on Polish questions) |
| Embedding prompts the model was trained with (`task: search result \| query: ...`) | 21/22 (MRR 0.83, was 0.73) | **29/33 (88%)** | facts recall 0.95 |

Model comparison on the same set (before the last two rows): Claude Sonnet 5.5 passed 27/33 where
Haiku passed 25/33, but costs about 18× more per answer ($0.0054 vs $0.0003) and is slower (2.1 s vs
1.4 s median), so Claude Haiku 5.5 stays the default; better retrieval closed the gap instead.

## Admin panel

`/admin` shows how the assistant is used and lets me run it without touching the server:

- **Dashboard:** today's chat spending against the daily budget, visitors' conversations and
  questions, 👎 ratings and median answer time, and spending per day split into chat and eval runs.
- **Conversations:** each visitor's chat question by question, with the answer, its status, rating,
  cost and trace (the chunks the search found, which ones were cited, tokens and timings).
- **Settings:** the model that answers visitors, the daily budget (at most $20) and a kill switch.
  Changes apply to the next question and are logged with the admin who made them.

Sign-in is GitHub OAuth, done on the server: an allowlist of numeric GitHub user ids, a session
cookie (HttpOnly, SameSite=Lax) whose token is stored only as a hash. To set it up, create an OAuth
App at github.com/settings/developers with the callback URL
`http://localhost:3001/api/auth/github/callback`, then fill in `GITHUB_CLIENT_ID`,
`GITHUB_CLIENT_SECRET` and `ADMIN_GITHUB_IDS` in `.env` (see `.env.example`).

## Project structure

```
api/                 FastAPI modular monolith (app/modules/<feature>/), Alembic migrations, tests
  openapi.json       API contract, exported from FastAPI and committed
web/                 Next.js app
  src/lib/api/generated/   typed client + TanStack Query hooks generated from openapi.json
content/             real content (private, git-ignored)
content.example/     public sample content for tests and local runs
docker-compose.yml   local PostgreSQL + pgvector
```

## Roadmap

- [x] Setup: FastAPI, Next.js, PostgreSQL + pgvector, OpenAPI client generation, CI
- [x] Indexing: CV and about-me markdown, local multilingual embeddings
- [x] Vector search (top 5 chunks by cosine similarity, HNSW index)
- [x] Answers with citations, model registry, cost tracking, daily budget
- [x] Streaming chat UI: Server-Sent Events, readable sources with the cited quotes, 👍/👎 feedback,
      pinned profile section, contact data masked in the logs
- [x] Evaluation: retrieval (hit@k, MRR) and answer quality (code checks + LLM-as-judge), model
      comparison, translated content searched in the question's language
- [ ] Admin panel (GitHub OAuth): dashboard with costs and the daily budget, conversations with
      traces and feedback, runtime settings — done; eval runs view still to come
- [ ] Indexing GitHub repositories, code chunked by functions with permalinks to lines
- [ ] Hybrid search (full-text + vectors, reciprocal rank fusion)
- [ ] Abuse protection: rate limiting, Turnstile, answer cache, budget alerts
- [ ] Follow-up questions (multi-turn)
- [ ] Automatic re-indexing on push (GitHub webhooks, Postgres job queue)
- [ ] Live demo, and a chat bubble to embed on my website (`widget.js` + an `/embed` page)
