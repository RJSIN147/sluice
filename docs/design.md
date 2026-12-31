# Sluice design

## The problem

An LLM provider limits an account to so many requests and tokens a minute, and often a day. Everything
that uses the account shares that limit. A report job that sends 1,500 requests at once uses it up, and
then a customer's chat request is refused.

Retrying doesn't solve this. Every caller retries for itself, so the one with the most requests wins.

Sluice puts a queue in front of the provider and decides who goes next.

## Goals

- Urgent work is answered in time, whatever else is going on.
- No tenant can crowd out another by sending more.
- Batch work still gets as much of the quota as possible.
- No job is lost when a server dies.
- The provider never has to refuse a request.

Not goals: streaming, routing between providers, caching, or limits on spending. LiteLLM and Bifrost do
those.

## How a job runs

```mermaid
flowchart LR
    C[Client] -->|request| Q[(Queue in Postgres)]
    Q --> D{Whose turn is it,<br/>and is there room?}
    D -- not yet --> Q
    D -- yes --> R[Set quota aside]
    R --> P[Call the provider]
    P -->|answer| S[Replace what was set aside<br/>by what was used]
    P -->|429| H[Hold every server back]
    P -->|server dies| L[Lease lapses]
    H --> Q
    L --> Q
    S --> C
```

Any number of servers share one database. Any of them can run any job, and the server that took the
request sends the answer back.

## Who goes next

`choose` in [policy.py](../src/sluice/policy.py) decides. It is a pure function: it gets the first job of
every tenant, the recent use and the time, and returns a job or how long to wait.

**1. Urgent before batch, with a guaranteed share for each.** A running request can't be stopped to make
room. So priority alone comes too late: when an urgent request arrives, batch work has used up the
minute. By default, 20% of every limit is kept free for urgent work even when there is none. Batch work
is guaranteed 10%, which is kept free only while some is waiting.

**2. Between tenants, the one furthest behind.** This is start-time fair queueing. Each job moves its
tenant's finish time forward by the job's cost, and the tenant with the earliest start time goes next.
A tenant that was idle starts at the present, so it can't save up turns.

**3. For one tenant, the earliest deadline.**

**Cost** is measured in seconds of quota. If 10 requests a minute are allowed, a request costs 6 seconds.
If 8,000 tokens a minute are allowed, 2,000 tokens cost 15. The larger one counts, because that is what
the job takes away from others. This is the idea of dominant resource fairness.

**Nothing overtakes a job that has to wait for room**, within a lane. Some quota stays unused for a
moment, but otherwise small jobs could hold up a large one forever.

## How much to set aside

The length of an answer isn't known in advance. If too little is set aside, the provider refuses
requests. If too much is, quota stays unused.

Sluice sets aside the input plus what 9 in 10 of the tenant's last 50 answers needed. Until there are 10
answers to learn from, it uses the request's own maximum. When the answer is there, the real cost
replaces the guess, both in the quota and in the tenant's turn.

A guess can be too low. Then the next requests wait a little longer. If the provider does answer 429,
all servers stop for as long as it asks. A provider that counts the maximum in advance needs
`reserve: max_tokens`.

If the provider says that less is left than Sluice thinks, someone else is using the same key. The
difference is added as outside use.

## When something breaks

| What happens | What Sluice does |
|---|---|
| A server dies | Its lease lapses after 15 seconds, and the job goes back in the queue. What was set aside counts as used, because the call may have gone through |
| A server was only slow, and answers after its lease | The answer is used if no other try has started. If one has, the answer is dropped, but its cost counts |
| The provider answers 429 | The job goes back in the queue. This is not a failure |
| A timeout or a 5xx | Up to 3 tries, further and further apart |
| A wrong request | No other try. The client gets the provider's error |
| The deadline passes in the queue | The job ends with 504 and uses no quota |

**A job is answered once, but it may be paid for twice.** If a server dies during a call, nobody can tell
whether the provider did the work. An LLM call changes nothing, so asking again is safe and only costs
quota. That wouldn't be true for a payment.

Every try has a number. A server may only save an answer under the number it was given, so a server that
was taken for dead can't overwrite a later try.

## Concurrency

There is one rule: whatever changes a model's jobs, charges or turns first locks that model's row. All
servers together decide on one job at a time, and each sees what the last one decided.

That limits how fast jobs can start. On a MacBook Air (M5):

| Queued | Charges in the last day | Servers | Jobs a second | Median admission |
|---|---|---|---|---|
| 10,000 | 100 | 1 | 144 | 4.6 ms |
| 10,000 | 100 | 4 | 148 | 14.4 ms |
| 100,000 | 100 | 1 | 138 | 4.8 ms |
| 100,000 | 5,000 | 1 | 92 | 8.2 ms |
| 100,000 | 50,000 | 1 | 17 | 55.9 ms |

Each server uses up to 5 connections to Postgres, which allows 100 unless told otherwise.

More servers don't make it faster, and a long queue doesn't make it slower. A long ledger does, because
every decision reads all charges of the longest window. 50,000 requests a day need less than one
decision a second, so 17 is plenty. I expect it to stop being enough somewhere in the hundreds of thousands a day, but haven't measured that.
The first fix would be to add up old charges by the minute.

## What a real provider showed

The pretend provider counts everything from the last minute, and so does Sluice. In a run of 19 jobs on
Groq's free tier, on 1 January 2027, Groq didn't quite behave like that:

- It refused one call when Sluice had counted 9 of 10 requests in the last minute. I don't know why.
- It said to come back after 6 seconds. At 10 requests a minute, that is how long one request takes to come
  back. Its headers fit too: after one request of 100 a day, the reset was 14 minutes and 24 seconds away,
  which is a hundredth of a day.

So Groq seems to give quota back bit by bit, and not a minute after it was used. If that's right, Sluice is
too careful after a burst. Two urgent requests waited 49 seconds for the minute to pass, and may have needed
only a few. Over a longer time both ways allow the same amount.

The next step is a setting for limits that refill gradually, and a pretend provider that does the same.
One refusal is too little to be sure, so it needs a longer run first.

## What didn't work

- **Letting batch work go only after urgent work had used up its part.** When an urgent job was waiting
  for room, batch work lost its guaranteed share. A test found it. Now batch work goes when nothing
  urgent waits, or when it stays within its share.
- **Charging the input when a request starts and the output when it ends.** That is closer to what
  providers do, but it finished only half a point more batch work, so it wasn't worth the extra rows.
- **Ten connections for each server.** A test failed now and then because Postgres had run out of them.
  They didn't make anything faster either, since one lock decides.
- **Renewing every lease that a server holds.** If a server tripped over a job, it kept renewing it
  forever. Now it renews only what it's working on.

## Limits worth knowing

- The guaranteed share for batch work only helps jobs that fit in it. If urgent work never stops, a
  larger batch job waits until it does.
- Input is estimated from the size of the text. Images would be far overestimated.
- A tenant can mark everything as urgent. Tenants share the urgent lane fairly, so this hurts others much
  less than it would without turns, but it does hurt them, and batch work most of all.
- Prompts and answers are kept in Postgres for 48 hours.
- Limits are per model. Some providers also have limits across models, and Sluice doesn't know those.
