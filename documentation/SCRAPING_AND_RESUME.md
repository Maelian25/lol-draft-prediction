# Scraping Riot API & Automatic Resume

The scraper collects Ranked SoloQ (`queue=420`) matches across 3 regions in parallel (**EUROPE**, **KOREA**, **AMERICA**) for **Challenger** (300 players), **Grandmaster** (700 players), and **Master** (2000 players), automatically excluding remakes (`< 5 min`).

## Running the Scraper

```bash
# Recommended: target 2 consecutive patches + start date of the oldest patch
scrap --patches 16.23 16.24 --since 2026-11-18

# Single patch
scrap --patches 16.24 --since 2026-12-09

# Ignore cached discovery state to fetch newly played matches
scrap --patches 16.23 16.24 --since 2026-11-18 --fresh
```

### Main Options (`scrap`)

| Option | Default | Description |
|---|---|---|
| `--patches P1 [P2 ...]` | *(all)* | Keep only matches from these patches (e.g. `16.23 16.24`). |
| `--since YYYY-MM-DD` | *(none)* | Filter match IDs server-side via Riot's `startTime` parameter. **Strongly recommended.** |
| `--game-count N` | `100` | Number of recent ranked games fetched per player. |
| `--match-workers N` | `4` | Concurrent match-fetch worker threads per region. |
| `--max-workers N` | auto (`3`) | Maximum regions scraped concurrently. |
| `--fresh` | `False` | Reset `.scrape_state.json` to re-discover recent match IDs (matches already saved on disk are still deduplicated). |

---

## How Automatic Resume Works (`Ctrl+C` Safe)

Scraping is designed to be interrupted and resumed safely at any point:

1. **Incremental 100-match batch saves** (`SAVE_AFTER_ITERATION = 100`):
   - Each batch is saved to `data/datasets/<REGION>/<REGION>_<elo>_picks_bans_<timestamp>_<uuid>.json` using **atomic writes** (`.tmp` + `fsync` + `os.replace`) with collision-free filenames.
2. **Graceful `Ctrl+C` (`SIGINT` / `SIGTERM`) shutdown**:
   - In-flight rate-limiter waits, retry backoffs, and API-key waits abort immediately.
   - Any matches held in memory (`pending_batch`) and newly filtered match IDs are flushed to disk before exiting.
3. **Per-region checkpoint state (`data/datasets/<REGION>/.scrape_state.json`)**:
   - Caches discovered `match_id`s per ELO so restarting skips repeating hundreds of `/matches/by-puuid/.../ids` calls.
   - Persists `filtered_match_ids` (wrong patch, remake, non-SoloQ, 404) incrementally so rejected matches are never re-fetched.
   - Tracks `completed_elos` to jump directly to the in-progress ELO on restart.
   - Stores a fingerprint of `(patches, since, game_count)` and automatically invalidates cached discovery state whenever those parameters change.
4. **Newest-first ordering**:
   - Match IDs are processed in descending order (`reverse=True`) so the most recent patch matches are downloaded first.
5. **Multi-batch loading**:
   - `load_scrapped_data()` concatenates **all** valid JSON batch files for each `(region, elo)` and deduplicates by `match_id`.

---

## Best Practices

- **Never run two scrapers simultaneously** with the same `RIOT_API_KEY`: the per-host sliding-window rate limiter (`18 req/1s`, `95 req/120s`) is calibrated for a single process. Running two processes in parallel triggers `429` penalties (`Sleeping for 115s`).
- **Always pass `--since`** set to the release date of the oldest target patch so older matches are skipped before downloading match details.
- **Expired Riot Dev Key (24h)**: if your key expires mid-run, update `RIOT_API_KEY` in `.env` — the scraper detects and reloads it automatically.
- **Logs**: inspect `logs/data_scraping.log`, `logs/data_scrapping_europe.log`, `logs/data_scrapping_korea.log`, `logs/data_scrapping_america.log`, and `logs/data_helper.log`.
