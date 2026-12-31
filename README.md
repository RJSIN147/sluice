# Sluice

A queue in front of an LLM provider. It shares one rate limit between urgent and batch work, and between
tenants.

Say your provider allows 40 requests in 20 seconds. A report job sends 400 at once, and a customer asks
your support bot a question. Without a queue, the report job uses up the limit and the customer waits.
Retrying doesn't help, because the report job retries too.

Sluice always keeps part of the limit free for urgent work, and lets tenants take turns.

## Does it work?

**Live, over HTTP.** An urgent request every 2 seconds, next to 400 batch jobs. An answer within 10
seconds is on time. Each way ran four times for a minute, against a pretend provider that enforces its
limits:

| | Urgent on time | Batch jobs done | Refused by the provider |
|---|---|---|---|
| Every client retries | 56% | 107 | 445 |
| LiteLLM 1.116, `priority` | 41% | 110 | 1,304 |
| LiteLLM 1.116, `dynamic_queue` | 59% | 95 | 28 |
| Sluice without guaranteed shares | 72% | 100 | 0 |
| **Sluice** | **94%** | 94 | 0 |

Priority alone isn't enough. A running request can't be taken back, so by the time an urgent one comes,
the limit is used up. What helps is the 20% that Sluice keeps free. It costs some batch work.

**On a real trace.** [BurstGPT](https://github.com/HPMLL/BurstGPT) is a log of real requests to GPT
models. These are 24 busy hours of it, simulated with 1.3 times the quota that the hour needs on average.
One more tenant submits 1,500 batch jobs at once:

| | Urgent on time | In the worst hour | Batch work of the others done |
|---|---|---|---|
| Every client retries | 38% | 9% | 54% |
| First come, first served | 13% | 0% | 19% |
| Separate quotas, half each | 94% | 62% | 13% |
| Separate quotas, 70% for urgent | 98% | 80% | 11% |
| Priority only | 86% | 67% | 18% |
| **Sluice** | 95% | 85% | 56% |

**When you don't need it.** If urgent work is all you care about, give it a key or a project with a
quota of its own. In this flood that was slightly better for urgent work, but it left far more of the quota
unused. And with three times the quota you need and no sudden floods, plain priority does just as well.

**When servers die.** In 20 trials with 100 jobs each, 60 servers were killed with `kill -9` while they
worked. All 2,000 jobs were answered exactly once. 262 of them had to be sent to the provider again.

**On a real provider.** One small run on Groq's free tier, which allows 10 requests a minute: 15 batch jobs
at once and 4 urgent requests. All 19 were answered, in two minutes. Two urgent ones started at once, and two
waited 49 seconds. Groq refused one call, and Sluice sent it again. The waits were probably longer than they
had to be: [why](docs/design.md#what-a-real-provider-showed).

The trace doesn't say who sent a request or when it was needed, so
[that part is made up](bench/trace.py). [docs/design.md](docs/design.md) explains how Sluice decides,
what breaks first, and what didn't work.

## Try it

You need [uv](https://docs.astral.sh/uv/) and Docker. This uses the pretend provider, so no API key:

```sh
git clone https://github.com/RJSIN147/sluice && cd sluice
docker compose up -d --wait
uv sync
export DATABASE_URL=postgresql://sluice:sluice@127.0.0.1:54329/sluice
export SUPPORT_KEY=support-secret REPORTS_KEY=reports-secret
uv run sluice fake --config examples/fake.yaml &
uv run sluice serve --config examples/fake.yaml &
```

It speaks OpenAI's chat completions API, so any client of it works. Change the base URL and use a
tenant's key:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer support-secret" -H "Content-Type: application/json" \
  -d '{"model": "fake-model", "messages": [{"role": "user", "content": "Hello"}]}'
```

For Groq's free tier, set `GROQ_API_KEY` and use [examples/groq.yaml](examples/groq.yaml).

## Use it

`POST /v1/chat/completions` waits for the answer. It counts as urgent unless you say otherwise.
`POST /v1/jobs` takes the same request, counts as batch work, and returns an id at once. Ask for the
answer with `GET /v1/jobs/{id}`. `GET /v1/usage` shows how full each limit is.

| Header | Meaning |
|---|---|
| `X-Sluice-Lane` | `urgent` or `batch` |
| `X-Sluice-Deadline` | Give up if the job hasn't started after this many seconds |
| `Idempotency-Key` | Sending the same key again gives the same job, not a second one |

The settings that matter most:

```yaml
tenants:
  - {name: support, key_env: SUPPORT_KEY, weight: 2}   # gets twice as much as the others
models:
  - name: openai/gpt-oss-20b
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    limits:
      - {name: minute, seconds: 60, requests: 10, tokens: 8000}
      - {name: day, seconds: 86400, requests: 100, tokens: 200000}
    guaranteed: {urgent: 0.2, batch: 0.1}
```

More for urgent work means more of it on time and less batch work done. With the flood above:

| Kept for urgent work | Urgent on time | Batch work of the others done |
|---|---|---|
| 0% | 85% | 61% |
| 10% | 91% | 60% |
| 20% | 95% | 56% |
| 30% | 97% | 51% |
| 50% | 99% | 40% |

Mind small limits: 20% of 10 requests a minute is two. A third urgent request in the same minute may
have to wait.

To run several servers, start `sluice serve` more than once with the same database.

## Limits worth knowing

- No streaming yet.
- Text only: the size of images would be far overestimated.
- One Postgres row lock decides for each model, at about 140 jobs a second.
- Prompts and answers stay in Postgres for 48 hours.
- The comparisons use a pretend provider. The only run on a real one is the small one above.

## Development

```sh
uv sync --group bench
uv run pytest -n 4
uv run ruff check . && uv run mypy
uv run python -m bench.compare            # the trace; add --sweep or --headroom 3
uv run python -m bench.crash $DATABASE_URL
uv run python -m bench.speed $DATABASE_URL
```

[bench/live.py](bench/live.py) says how to run the comparison with LiteLLM.

MIT licensed.
