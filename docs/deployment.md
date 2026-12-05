<div align="center">
  <img src="../web/assets/logo128.png" width="80" alt="TurkishSign">
  <h1>Deployment</h1>
</div>

Two topologies: localhost for development, and the Cloudflare Tunnel setup the
public site runs on.

---

## Localhost

```mermaid
flowchart LR
    B["browser<br/>localhost:8080"] --> A["FastAPI<br/>serves web/ and /api"]
    A --> P[("PostgreSQL<br/>localhost:5432")]
    AD["Adminer :8081<br/>(optional)"] --> P

    style A fill:#ede9fe,stroke:#7c3aed
    style AD fill:#f1f5f9,stroke:#94a3b8
```

No nginx: FastAPI serves the front-end itself, so there is one less moving part
while developing.

```bash
make up          # build and start API + PostgreSQL
make seed        # load data/field-study/ so /stats has data
make logs        # follow API logs
make tools       # add Adminer at :8081
make down        # stop, keeping the database volume
```

| | |
|---|---|
| Front-end | <http://localhost:8080> |
| Statistics | <http://localhost:8080/stats> |
| Swagger | <http://localhost:8080/api/docs> |
| Health | <http://localhost:8080/api/health> |

### Without Docker for the API

```bash
make venv        # .venv with CPU torch and dev dependencies
make dev         # PostgreSQL in Docker, uvicorn with --reload on the host
```

### Changing ports

```bash
cp deploy/.env.example deploy/.env    # API_PORT, POSTGRES_PORT, ADMINER_PORT
make up
```

Compose reads `deploy/.env` automatically.

### Sample videos

```bash
make samples     # 226 reference clips (~36 MB) from the latest release
```

They are mounted rather than baked into the image, so adding them needs no
rebuild.

---

## Production: Cloudflare Tunnel

```mermaid
flowchart LR
    U["🌍 visitor"] -->|HTTPS| CF["Cloudflare edge<br/>TLS · WAF · caching"]
    CF -.->|"outbound tunnel<br/>no inbound port"| CD["cloudflared"]
    CD -->|HTTP| N["nginx :80<br/>static + /api proxy"]
    N --> A["FastAPI :8080"]
    A --> P[("PostgreSQL")]

    style CF fill:#fff7ed,stroke:#f59e0b
    style CD fill:#fff7ed,stroke:#f59e0b
    style N fill:#eef2ff,stroke:#6366f1
    style A fill:#ede9fe,stroke:#7c3aed
```

`cloudflared` dials **out** to Cloudflare and holds the connection open, so the
host publishes no port, needs no inbound firewall rule, no public IP and no
certificate of its own. TLS terminates at the edge.

### 1 · Create the tunnel

In the Cloudflare dashboard: **Zero Trust → Networks → Tunnels → Create a
tunnel**, pick *Cloudflared*, and copy the token.

Add a public hostname route pointing at the nginx container:

| Field | Value |
|---|---|
| Subdomain | *(blank)* or `www` |
| Domain | your own domain |
| Service type | `HTTP` |
| URL | `nginx:80` |

### 2 · Configure the host

```bash
cp deploy/.env.example deploy/.env
```

```ini
POSTGRES_PASSWORD=<a real password>
DOMAIN=your-domain.example
CORS_ORIGINS=https://your-domain.example
TUNNEL_TOKEN=<the token from step 1>
```

`deploy/.env` is gitignored. Keep it that way: the token grants anyone who has
it the ability to serve traffic on your hostname.

### 3 · Start

```bash
make image       # docker build -f serve/Dockerfile -t turkishsign/api:latest .
make prod-up
```

Verify:

```bash
docker compose --project-directory deploy -f deploy/docker-compose.prod.yml ps
curl -s "https://$DOMAIN/api/health" | jq '{status, models_loaded}'
```

### 4 · Finish at the edge

In the Cloudflare dashboard:

- **SSL/TLS → Overview** → *Full*
- **SSL/TLS → Edge Certificates** → *Always Use HTTPS* **on**

nginx listens on port 80 and deliberately never redirects to HTTPS: behind the
tunnel it receives plain HTTP, so a redirect there would loop. Forcing HTTPS is
the edge's job.

---

## What nginx does

[`deploy/nginx/default.conf`](../deploy/nginx/default.conf):

| Concern | Setting |
|---|---|
| Front-end | `/`, `/assets/`, `/samples/` straight from disk |
| API | `/api/` → `api:8080`, 120 s read timeout for four CPU models |
| Rate limit | 30 predictions/min per IP, burst 10; `/api/health` exempt |
| Body size | 8 MB — a landmark sequence is ~500 KB |
| Real IP | from `CF-Connecting-IP` |
| Caching | `/samples/` immutable for a year, `/assets/` 30 days |
| Headers | `nosniff`, `SAMEORIGIN`, `Referrer-Policy`, `Permissions-Policy: camera=(self)` |

The camera permission is the one the front-end actually needs; microphone and
geolocation are switched off explicitly.

---

## Configuration

Read by [`serve/app/core/config.py`](../serve/app/core/config.py). Every value
has a working default.

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://autsl_user:autsl_password@postgres:5432/autsl_db` | Async DSN |
| `MODEL_DIR` | `serve/models` | Where checkpoints are discovered |
| `WEB_DIR` | `web/` | Front-end directory |
| `LABELS_CSV` | `serve/app/data/labels.csv` | The 226-sign table |
| `FORCE_CPU` | `false` | Stay on CPU even with CUDA present |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `DEBUG` | `false` | Debug-level logging |

---

## Operations

### Upgrading

```bash
git pull
make image
docker compose --project-directory deploy -f deploy/docker-compose.prod.yml up -d api
```

Only the API container restarts; PostgreSQL and the tunnel stay up. Expect a
few seconds of downtime while the four models load.

### Backing up the database

```bash
docker exec turkishsign-postgres \
    pg_dump -U autsl_user autsl_db | gzip > backup-$(date +%F).sql.gz

gunzip -c backup-2026-07-01.sql.gz | \
    docker exec -i turkishsign-postgres psql -U autsl_user -d autsl_db
```

Also export the analysis CSVs, which are far easier to read later than a dump:

```bash
make export-data
```

### Health and troubleshooting

```bash
curl -s localhost:8080/api/health | jq
docker compose --project-directory deploy -f deploy/docker-compose.prod.yml logs -f api
```

| Symptom | Cause | Fix |
|---|---|---|
| `status: degraded`, `models_loaded: 0` | `MODEL_DIR` empty or unreadable | Check `serve/models/*/` holds a `.pt`; read `failed[]` in the health response |
| `status: degraded`, `database: down` | PostgreSQL not up, or wrong DSN | `docker compose ps`, check `DATABASE_URL` |
| `503` from `/api/predict` | No model loaded | As above |
| `400 expected landmarks shaped` | Client sent the wrong array shape | Must be `(T, 75, 3)` |
| `409` on feedback | That prediction was already rated | By design: one verdict per prediction |
| Camera blocked in the browser | Not a secure context | `localhost` or HTTPS only |
| Reference videos missing | Release asset not fetched | `make samples` |
| Tunnel connected, site 502 | nginx cannot reach the API | `docker logs turkishsign-nginx` |

### Resource use

The production API is capped at 2 CPUs / 4 GB. Four models on CPU cost roughly
100–300 ms per request, dominated by inference. Memory sits near 1.5 GB: the
checkpoints are small, torch itself is not.

---

## Other topologies

The repository is not tied to Cloudflare.

- **Direct with your own TLS.** Drop the `cloudflared` service, publish
  `443:443` on nginx, mount certificates and add an `ssl_certificate` pair plus
  an HTTP→HTTPS redirect.
- **Behind an existing proxy.** Run only `api` and `postgres`, and point your
  proxy at `api:8080`. The service already handles `X-Forwarded-*`
  (`--proxy-headers`).
- **Single container, no nginx.** The API serves `web/` itself. Publish 8080
  and you are done; this is what the development stack does.
