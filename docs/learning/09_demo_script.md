# 09 Demo script

A 5-minute live demo. Member 3 drives the screen; Member 1 tells the business story; Member 2 explains what the
search did. Every query below was run on the final system, and the results described are the ones it gives.

## Before the viva (the day before, and again 30 minutes before)

1. Start everything:
   ```
   docker compose -f docker/docker-compose.yml --profile monitoring up --build
   ```
   Wait until `http://localhost:8000/health` says ready (about 20 seconds after the API starts).
   Without Docker, run these two in separate terminals instead:
   ```
   uvicorn app.main:app --port 8000
   streamlit run frontend/streamlit_app.py
   ```
2. Open four browser tabs, in this order:
   - Streamlit: `http://localhost:8501`
   - API docs: `http://localhost:8000/docs`
   - Grafana: `http://localhost:3000`
   - The notebook, already run, as the fallback
3. Send some searches so Grafana has traffic to show: `python -m evaluation.replay_traffic --n 100` (about
   10 seconds). Open the Grafana dashboard "E-Commerce Search: Business & System Health".
4. Zoom the browser to 125% so the back row can read it.
5. Type each demo query once beforehand, so nothing is loading for the first time.

## The 5 minutes

| Time | Who | Screen | Do | Say |
|---|---|---|---|---|
| 0:00 | Member 1 | Overview page | Point at the headline numbers | "1 in 6 searches in our simulated log ended on an empty page. Most were typos and wording, not missing products." |
| 0:40 | Member 2 | Try it | Type `Blak backpak for women under $40` | "The old search finds nothing. The new one fixes both words, turns 'for women under $40' into filters, and shows black backpacks under $40. Every step is listed here." |
| 1:30 | Member 2 | Try it | Type `lgo under 30` | "A typo in a brand name and a price. It reads LEGO, under $30: LEGO sets at $9.99 and $19.95." |
| 1:55 | Member 2 | Try it | Type `jblheadphones` | "Words typed together, including a brand. Split into 'jbl headphones'." |
| 2:15 | Member 2 | Try it | Type `billfold` | "No title says billfold. Meaning-based search finds wallets." |
| 2:35 | Member 2 | Try it | Type `track my order` | "A help question. Sent to the order-tracking page instead of an empty product page." |
| 2:55 | Member 2 | Try it | Type `lawn mower` | "The shop doesn't sell these. The old search would show nothing or random products; we say 'not sold here' honestly and log it. It was searched 229 times: that's a message for the buying team." |
| 3:20 | Member 1 | Money | Move the slider "How much of the simulated gain is real?" down to 10% | "Even if only a tenth of the simulated gain is real, it pays back in under three months. The bar to clear is a 0.056-point rise in conversion." |
| 4:00 | Member 3 | Quality | Point at the before-and-after chart | "On 327 test queries we never tuned on, ranking quality rose from 0.55 to 0.86." |
| 4:25 | Member 3 | Grafana | Point at the panels | "This is what operations would watch: searches, empty pages by reason, recovered searches, and speed against our 30 ms target." |
| 4:50 | Member 1 | | | "Next step: an A/B test with that 0.056-point bar." |

## Extra queries if the examiner asks for more

| Query | What it shows |
|---|---|
| `red lego under 5` | Filters too narrow: price and colour are relaxed, LEGO from $7.99 shown with a note |
| `iphone` against `iphone case` | The shop sells accessories, not phones: "iphone" gets "not sold here", "iphone case" finds cases. The old search shows 491 products for "iphone", mostly screen protectors |
| `where is my refund` | A help question worded unlike any in training: sent to the refunds page |
| `crib` | Spelling correction leaves real words alone; the shop sells no cribs, so "not sold here" |
| An examiner's own query | Type it calmly. If it fails, say which step should have caught it: that's a good answer too |

**If the examiner types something odd** (an empty box, 300 characters, emoji): the API refuses an empty or
over-long query with a clear message. Show it in the API docs tab if asked.

## If something breaks

| Problem | Fix, in under 30 seconds |
|---|---|
| A search in Streamlit shows an error (the API stopped) | In Docker: `docker compose -f docker/docker-compose.yml restart search-api`, wait 20 seconds. Without Docker, Streamlit switches to its own search engine by itself |
| Streamlit doesn't load at all | Switch to the notebook tab: Phase 10 shows "lawn mower" and "track my order", and the `show()` helper runs any query |
| Grafana is empty | Run `python -m evaluation.replay_traffic --n 100`, or skip Grafana and show the "Under the hood" page |
| Docker won't start | Use the two commands without Docker (above) |
| Nothing works | The notebook is already run with all outputs saved. Walk through it; every number is there |

## Things to avoid

- Don't read from the screen. Say the point, then let the screen show it.
- Don't type long queries live; typos you didn't plan are distracting (unless that's the point).
- Don't say the system "increases sales by 25%". Say "the simulation shows +2.36 points of conversion, and it pays
  back if even 1/40 of that is real".
- Don't hide the limitations. If asked, say plainly that shopper behaviour is simulated.
