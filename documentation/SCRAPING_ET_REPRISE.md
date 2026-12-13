# Scraping Riot API & reprise automatique

Le scraper récupère les matchs Ranked SoloQ (`queue=420`) sur 3 régions en parallèle (**EUROPE**, **KOREA**, **AMERICA**) pour les paliers **Challenger** (300 joueurs), **Grandmaster** (700 joueurs) et **Master** (2000 joueurs), en ignorant les remakes (`< 5 min`).

## Lancer un scraping

```bash
# Recommandé : cibler 2 patchs consécutifs + date de début du plus ancien patch
scrap --patches 16.23 16.24 --since 2026-11-18

# Scraper un seul patch
scrap --patches 16.24 --since 2026-12-09

# Repartir sur une nouvelle découverte de joueurs/matchs (ignore le cache d'état)
scrap --patches 16.23 16.24 --since 2026-11-18 --fresh
```

### Options principales de `scrap`

| Option | Défaut | Description |
|---|---|---|
| `--patches P1 [P2 ...]` | *(tous)* | Ne garde que les matchs des patchs indiqués (ex. `16.23 16.24`). |
| `--since YYYY-MM-DD` | *(aucune)* | Filtre directement côté API Riot (`startTime`) pour éviter de télécharger de vieux matchs. **Fortement recommandé.** |
| `--game-count N` | `100` | Nombre de parties récentes demandées par joueur. |
| `--match-workers N` | `4` | Nombre de threads concurrents par région pour télécharger les matchs. |
| `--max-workers N` | auto (`3`) | Nombre de régions traitées en parallèle. |
| `--fresh` | `False` | Réinitialise `.scrape_state.json` pour redécouvrir de nouveaux matchs récents (les matchs déjà sauvegardés sur disque restent dédupliqués). |

---

## Comment fonctionne la reprise après arrêt (`Ctrl+C`)

Le scraping est conçu pour pouvoir être interrompu et repris à tout moment sans perdre de temps ni de données :

1. **Sauvegarde par lots de 100 matchs** (`SAVE_AFTER_ITERATION = 100`) :
   - Chaque lot est écrit dans `data/datasets/<REGION>/<REGION>_<elo>_picks_bans_<timestamp>_<uuid>.json` via une écriture **atomique** (fichier `.tmp` + `fsync` + `os.replace`) pour éviter toute corruption.
2. **Arrêt propre sur `Ctrl+C` (`SIGINT` / `SIGTERM`)** :
   - Les attentes réseau, rate-limiter et renouvellement de clé API s'interrompent immédiatement.
   - Le lot en mémoire (`pending_batch`) et les IDs filtrés sont immédiatement sauvegardés sur disque avant de quitter.
3. **Fichier d'état par région (`data/datasets/<REGION>/.scrape_state.json`)** :
   - Mémorise les `match_id` déjà découverts par ELO (évite de refaire les 300–2000 appels `/matches/by-puuid/.../ids` au redémarrage).
   - Mémorise les `match_id` déjà inspectés et écartés (mauvais patch, remake, 404) pour ne pas les retélécharger.
   - Mémorise les ELOs déjà terminés pour sauter directement à l'ELO en cours.
   - Stocke une empreinte des paramètres (`patches`, `since`, `game_count`) : si tu changes un de ces paramètres, l'état est invalidé automatiquement.
4. **Ordre du plus récent au plus ancien** :
   - Les `match_id` sont triés en ordre décroissant (`reverse=True`) pour télécharger en priorité les matchs les plus récents.
5. **Fusion multi-lots automatique** :
   - Lors de `analyze` ou `train`, `load_scrapped_data()` recharge et fusionne **tous** les fichiers JSON d'une région/ELO en dédupliquant sur `match_id`.

---

## Bonnes pratiques

- **Ne lance jamais deux scrapers en même temps** avec la même `RIOT_API_KEY` : le rate-limiter interne (`18 req/1s`, `95 req/120s` par région) est prévu pour un seul processus. Deux processus en parallèle déclenchent des erreurs `429` (`Sleeping for 115s`).
- **Passe toujours `--since`** correspondant à la date de sortie du plus ancien patch voulu : ça évite des heures d'appels API inutiles.
- **Clé Riot Dev expirée (24h)** : si la clé expire pendant le scraping, mets simplement à jour `RIOT_API_KEY` dans `.env` — le scraper la recharge automatiquement.
- **Suivi des logs** : `logs/data_scraping.log`, `logs/data_scrapping_europe.log`, `logs/data_scrapping_korea.log`, `logs/data_scrapping_america.log` et `logs/data_helper.log`.
