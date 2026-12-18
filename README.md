# CICD RAG Azure Docker GitHub Actions

A CI/CD pipeline that deploys a **secure wine recommendation RAG** (Retrieval Augmented Generation) API to Azure Container Apps with GitHub Actions and Docker. Retrieval runs on **Azure AI Search** and supports **lexical, vector and hybrid** search with validated filters.

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   GitHub Repo   │───▶│  GitHub Actions  │───▶│ Azure Container │
│                 │    │ test → build →   │    │      Apps       │
│                 │    │      deploy      │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         │                       ▼                       │
         │              ┌──────────────────┐             │
         │              │ GitHub Container │             │
         │              │ Registry (ghcr)  │             │
         │              └──────────────────┘             │
         ▼                                               ▼
┌─────────────────┐   query text + vector   ┌─────────────────────┐
│  Wine RAG API   │────────────────────────▶│   Azure AI Search   │
│    FastAPI      │◀──── RRF-fused hits ────│ BM25 + HNSW vectors │
│  🔒 SSL/HTTPS   │                         └─────────────────────┘
│                 │   embeddings + chat     ┌─────────────────────┐
│                 │────────────────────────▶│    Azure OpenAI     │
└─────────────────┘                         └─────────────────────┘
```

## 🚀 Features

- **🔍 Three retrieval modes**: `lexical` (BM25), `vector` (dense embeddings, HNSW) and `hybrid`. Hybrid sends the text query and the vector query in **one** Azure AI Search request, and the service fuses them with Reciprocal Rank Fusion (RRF).
- **🎯 Validated filters**: minimum rating (a numeric `ge` filter), grape and region, applied to every mode.
- **📎 Grounded answers**: the model gets structured context with stable wine IDs. Answers return the retrieved `sources` and the `cited_source_ids`. When nothing matches your constraints, the API says so instead of guessing.
- **🧪 Offline tests**: Azure AI Search and OpenAI are mocked. These tests run in CI before every build.
- **📏 Evaluation**: compares the three modes on graded relevance (nDCG@10 over 244 judgements) and latency; see [Results](#results).
- **🔒 Security**: HSTS, CSP and other security headers, API-key authentication, and secrets taken only from environment variables.

## 🛠️ Tech Stack

| Component      | Technology                                         |
| -------------- | -------------------------------------------------- |
| **Backend**    | FastAPI (Python 3.10+)                             |
| **Generation** | Azure OpenAI chat deployment (`gpt-5.4-mini`)      |
| **Embeddings** | Azure OpenAI `text-embedding-3-small` (1536 dims)  |
| **Search**     | Azure AI Search (`azure-search-documents` 12.0.0)  |
| **Data**       | `wine-ratings.csv`: 32,780 wines                   |
| **Container**  | Docker                                             |
| **Registry**   | GitHub Container Registry (ghcr.io)                |
| **Hosting**    | Azure Container Apps                               |
| **CI/CD**      | GitHub Actions                                     |

## 📊 Dataset

`wine-ratings.csv` has 32,780 rows with the columns `,name,grape,region,variety,rating,notes`:

| Column | What it actually contains |
| --- | --- |
| *(unnamed first column)* | Row number 0–32779, unique. Used as the **stable wine ID** (the same IDs the original notebook index used). |
| `name` | Wine name including producer and vintage |
| `grape` | **Empty in every row** |
| `region` | Hierarchical, e.g. `Russian River, Sonoma County, California` (411 distinct parts) |
| `variety` | Wine *type*: Red Wine, White Wine, Sparkling & Champagne, Pink and Rosé, … |
| `rating` | Numeric, 85–99 |
| `notes` | Tasting notes (empty for 184 wines) |

Because `grape` is empty, the ingestion script **derives** grapes ([wine_rag/grapes.py](wine_rag/grapes.py)), in this order:

1. grape names and synonyms in the wine name (`Shiraz` → Syrah);
2. `Blend: 60% Merlot, 30% Cabernet Franc…` lines in the notes;
3. a few single-variety appellations (Barolo → Nebbiolo, Brunello → Sangiovese, red Burgundy → Pinot Noir, …).

This tags 21,300 of the 32,780 wines (65%). The rest are mostly Bordeaux and Rhône blends with no grape in the name, and a grape filter excludes them. The context sent to the model marks these grape values as *derived*.

## 🔍 Retrieval

The code lives in [wine_rag/](wine_rag/), shared by the API, the ingestion script and the evaluation script.

| Mode | Request sent to Azure AI Search |
| --- | --- |
| `lexical` | `search_text` only (BM25 over name, grape, region, variety, notes, content) |
| `vector`  | `vector_queries` only, `k = top` |
| `hybrid`  | `search_text` **and** `vector_queries` in the same request, `k = 50`, `top = 10`. Azure fuses both result lists with RRF. |

The query is embedded with the same deployment and dimensions as the documents (`EMBEDDING_DEPLOYMENT`, `EMBEDDING_DIMENSIONS`). The ingestion script records both in the index description and refuses to write to an index built with different settings.

Every document embeds the same text:

```
Wine: <name>
Grape: <derived grapes or "unknown">
Region: <region>
Tasting notes: <notes>
```

### Hybrid index schema

The hybrid index keeps all fields of the original index (`id, name, grape, region, variety, rating, notes, content`) and adds:

| Field | Type | Purpose |
| --- | --- | --- |
| `grape_tags` | `Collection(Edm.String)`, filterable | normalised grapes for `grape` filters |
| `region_tags` | `Collection(Edm.String)`, filterable | every region part, plus the full region |
| `grape_source` | `Edm.String`, filterable | `name`, `notes_blend`, `appellation_rule` or `unknown` |
| `content_vector` | `Collection(Edm.Single)`, 1536 dims, HNSW (cosine) | dense vector; not retrievable or stored |

`rating` is `Edm.Double` and filterable, so `min_rating` becomes `rating ge 95` and is never matched as text.

## 🔧 API

| Method | Endpoint         | Authentication       | Description                            |
| ------ | ---------------- | -------------------- | -------------------------------------- |
| `GET`  | `/`              | None                 | API status with security info          |
| `GET`  | `/health`        | None                 | Health, security and retrieval config  |
| `GET`  | `/security-test` | None                 | Security configuration details         |
| `POST` | `/ask`           | **API key required** | RAG endpoint for wine questions        |
| `POST` | `/chat`          | **API key required** | Alias for `/ask`                       |
| `POST` | `/ask-public`    | None                 | Public RAG endpoint for demos          |

### Request

`message` alone is still a valid request. `filters` and `retrieval_mode` are optional.

```json
{
  "message": "What is the best Cabernet Sauvignon in Napa Valley?",
  "filters": { "min_rating": 95, "grape": "Cabernet Sauvignon", "region": "Napa Valley" },
  "retrieval_mode": "hybrid"
}
```

| Field | Validation |
| --- | --- |
| `filters.min_rating` | number 0–100 (inclusive minimum) |
| `filters.grape` | a known grape or synonym (`Shiraz`, `Pinot Grigio`, …); unknown grapes return **422** |
| `filters.region` | any region part, case- and accent-insensitive (`napa valley`, `Burgundy`, `Côtes du Rhône`); letters, digits, spaces and `. , ' ( ) -` only |
| `retrieval_mode` | `lexical`, `vector` or `hybrid`; defaults to `RETRIEVAL_MODE` |

Unknown fields inside `filters` are rejected. Grape and region filters, and the `vector` and `hybrid` modes, need the hybrid index. Against the original index they return a 400 that explains this.

### Response

Existing clients can keep reading `response`. The other fields are new.

```json
{
  "response": "The Alejandro Bulgheroni Lithology … [wine:772] …",
  "sources": [
    { "id": "772", "name": "Alejandro Bulgheroni Lithology Beckstoffer To Kalon Vineyard Cabernet Sauvignon 2016",
      "grape": "Cabernet Sauvignon", "region": "Napa Valley, California", "variety": "Red Wine",
      "rating": 97.0, "score": 0.033 }
  ],
  "cited_source_ids": ["772"],
  "retrieval": { "mode": "hybrid", "filter": "rating ge 95 and grape_tags/any(g: g eq 'cabernet sauvignon') and region_tags/any(r: r eq 'napa valley')", "result_count": 2 }
}
```

*(Illustrative example: the names come from the dataset, but the response text and score are not real output.)*

`sources` lists every retrieved wine in rank order. `cited_source_ids` lists the retrieved wines the answer actually cites, in the `[wine:<id>]` format. If no wine meets the filters, the model is not called. The response then explains which constraints could not be met, and `sources` is empty.

## ☁️ Required Azure resources

| Resource | Used for | Notes |
| --- | --- | --- |
| **Azure AI Search** service (e.g. `demo-bogdan-search`) | the original index and the new hybrid index | Creating an index and uploading documents need an **admin key**. A new index needs a free index slot (the Free tier allows 3). Vectors at 1536 dims take ~6 KB per wine: ~6 MB for 1,000 wines, ~200 MB for all 32,780. Check the vector index quota under *Search service → Usage* before a full load. |
| **Azure OpenAI** resource (e.g. `bogdan-wine-openai`) | chat **and** embeddings, through the `/openai/v1/` endpoint and one key | needs two deployments: below |
| Chat deployment `gpt-5.4-mini` | answer generation | already in use |
| **Embedding deployment** `text-embedding-3-small` | document and query vectors | new: see below |
| Azure Container Apps (`rg1`) + GHCR | hosting | unchanged |

### Create the embedding deployment (PowerShell)

Either in the Azure AI Foundry portal (*Deployments → Deploy base model → text-embedding-3-small*), or with the Azure CLI:

```powershell
az cognitiveservices account deployment create `
  --resource-group <openai-resource-group> `
  --name <openai-resource-name> `
  --deployment-name text-embedding-3-small `
  --model-name text-embedding-3-small `
  --model-version 1 `
  --model-format OpenAI `
  --sku-name Standard `
  --sku-capacity 120
```

Model versions, SKUs and capacity depend on the region and your quota. If the CLI rejects the values, use the portal. The deployment **name** goes into `EMBEDDING_DEPLOYMENT`.

## ⚙️ Configuration

Copy [.env.example](.env.example) to `.env` in the repository root. `.env` is git-ignored. Settings already set in the process environment override `.env`.

| Variable | Required | Default | Meaning |
| --- | --- | --- | --- |
| `OPENAI_API_KEY` | yes | – | Azure OpenAI key |
| `OPENAI_BASE_URL` | no | the current resource's `/openai/v1/` URL | Azure OpenAI v1 endpoint |
| `CHAT_DEPLOYMENT` | no | `gpt-5.4-mini` | chat deployment name |
| `EMBEDDING_DEPLOYMENT` | for vector/hybrid/ingestion | – | embedding deployment name |
| `EMBEDDING_DIMENSIONS` | no | `1536` | must match the index |
| `SEARCH_SERVICE_NAME` | yes | `https://demo-bogdan-search.search.windows.net` | Azure AI Search endpoint |
| `SEARCH_API_KEY` | yes | – | admin key (ingestion), or admin/query key (app) |
| `SEARCH_INDEX_NAME` | no | `demo-index` | index **the app** queries |
| `HYBRID_SEARCH_INDEX_NAME` | no | `wine-ratings-hybrid` | index **ingestion and evaluation** use |
| `RETRIEVAL_MODE` | no | `lexical` | default mode for requests |
| `RETRIEVAL_TOP_K` | no | `10` | results passed to the model |
| `RETRIEVAL_VECTOR_K` | no | `50` | vector candidates for hybrid RRF |
| `API_KEY` | production | – | value for the `X-API-Key` header |
| `ENVIRONMENT` | no | – | `production` disables `/docs` and requires `API_KEY` |

The defaults reproduce the previous behaviour (lexical search on `demo-index`), so an unchanged deployment keeps working. The original index is never modified: ingestion writes only to `HYBRID_SEARCH_INDEX_NAME`, and refuses any existing index whose schema or embedding settings differ.

## 🏃 Quick start (Windows PowerShell)

Run all commands from the repository root.

```powershell
# 1. Environment (Python 3.10+). PYTHONUTF8 avoids console encoding errors with emoji and accented names.
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:PYTHONUTF8 = "1"
Copy-Item .env.example .env   # then edit .env

# 2. Offline tests (no Azure calls, network blocked)
.\.venv\Scripts\python.exe -m pytest -q

# 3. Preview what would be indexed (offline, no cost)
.\.venv\Scripts\python.exe scripts\ingest_hybrid_index.py --limit 1000 --dry-run

# 4. Create the hybrid index (an empty index, no embeddings yet)
.\.venv\Scripts\python.exe scripts\ingest_hybrid_index.py --create-only

# 5. Embed and upload the first 1,000 wines (paid: ~0.4M characters of embedding input)
.\.venv\Scripts\python.exe scripts\ingest_hybrid_index.py --limit 1000

# 6. Run the API against the hybrid index
$env:SEARCH_INDEX_NAME = "wine-ratings-hybrid"
$env:RETRIEVAL_MODE = "hybrid"
.\.venv\Scripts\python.exe -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window:

```powershell
$body = @{
  message = "What is the best Cabernet Sauvignon in Napa Valley?"
  filters = @{ min_rating = 95; grape = "Cabernet Sauvignon"; region = "Napa Valley" }
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask-public -ContentType "application/json" -Body $body |
  ConvertTo-Json -Depth 5
```

`--limit 1000` takes the first 1,000 rows in CSV order. The CSV is sorted by name, so this covers producers from "1000 Stories" to "Alpha Estate". The query above finds 2 wines in that subset.

### Ingestion details

[scripts/ingest_hybrid_index.py](scripts/ingest_hybrid_index.py):

- `--batch-size` (default 100): wines per embedding call and per upload.
- **Retries**: exponential backoff for 408/409/429/5xx and connection errors, on both the whole request and individual documents in an upload.
- **Resumable**: finished IDs are saved after every batch to `.ingest_checkpoints/<index>.json`, which is git-ignored. Re-run the same command to continue. Running without `--limit` afterwards indexes only the remaining wines. The checkpoint stores the embedding deployment, dimensions, embedding-text version and CSV hash, and refuses to resume if any of them changed (`--reset-checkpoint` starts over).
- Uploads use `merge_or_upload`, so re-running is idempotent.
- Exits with code 1 if any document failed. The summary lists the failed IDs.

## 📏 Evaluation

[scripts/evaluate_retrieval.py](scripts/evaluate_retrieval.py) runs the queries in [evaluation/queries.jsonl](evaluation/queries.jsonl) against the hybrid index in each mode. It reports nDCG@10 (only for queries with manual labels), the share of judged results, and p50/p95/mean latency, split into embedding and search time. [evaluation/relevance_labels.csv](evaluation/relevance_labels.csv) holds 244 graded judgements (see [Results](#results) for how they were made). See [evaluation/README.md](evaluation/README.md) for the 0–3 scale and the labelling workflow.

```powershell
# Latency for all three modes and a pool of results to label (paid: one embedding per vector/hybrid query)
.\.venv\Scripts\python.exe scripts\evaluate_retrieval.py --repeats 3 --export-pool evaluation\labeling_pool.csv --output evaluation\results\run1.json

# After labelling: nDCG@10 per mode
.\.venv\Scripts\python.exe scripts\evaluate_retrieval.py --labels evaluation\relevance_labels.csv --repeats 3 --output evaluation\results\run2.json
```

### Results

Run on 2026-12-18 against the deployed setup: Azure AI Search Free tier, index `wine-ratings-hybrid` with the **first 1,000 of 32,780 wines**, `text-embedding-3-small` at 1536 dimensions, top 10, RRF over 50 vector candidates. Latency is the median (p50) and p95 of 3 timed runs per query from a client in Europe to Azure East US, so compare modes with each other rather than reading the numbers as absolute.

| Mode | nDCG@10 | judged@10 | p50 | p95 | of which embedding |
| --- | --- | --- | --- | --- | --- |
| **Hybrid (BM25 + vector, RRF)** | **0.699** | 100% | 395 ms | 515 ms | 258 ms |
| Lexical (BM25) | 0.676 | 100% | 117 ms | 123 ms | – |
| Vector | 0.653 | 100% | 388 ms | 496 ms | 262 ms |

Per query, the modes fail in different places, which is the case for hybrid:

| Query type | Example | Lexical | Vector | Hybrid |
| --- | --- | --- | --- | --- |
| Exact name | q05 "Barolo" | 1.000 | 0.883 | 1.000 |
| Grape + region filters | q06 Oregon Pinot Noir | 0.901 | 0.593 | 0.843 |
| Descriptive, no keywords | q10 "light, fruity red wine to serve slightly chilled" | 0.023 | 0.674 | 0.255 |
| Occasion | q14 "dry rosé for a summer picnic" | 0.755 | 0.974 | 0.953 |
| Style | q12 "earthy Old World red with leather and tobacco" | 0.131 | 0.323 | 0.390 |
| Rating in the text | q01 "... above 94 points" | 0.342 | 0.243 | 0.118 |

- Lexical wins on names and appellations, vector on descriptive and occasion queries. Hybrid is close to the better of the two on most queries and is the best on average, but the margin over BM25 (+0.023) is small for 13 queries: treat it as a direction, not a proven gain.
- No mode understands a rating written in the question (q01); the same request with an explicit `min_rating` filter (q02) scores 1.0 in every mode. Extracting filters from the question is the obvious next step.
- Vector and hybrid pay about 260 ms per query for embedding the question.

**How the labels were made.** The 244 judgements cover the union of the top 10 from all three modes for the 14 queries (pooling), so judged@10 is 100%. They were drafted by an LLM (Claude) from each wine's name, grape, region, rating and full tasting notes, blind to which mode retrieved it and at what rank, using the scale in [evaluation/README.md](evaluation/README.md), with a one-line reason per judgement in the `comment` column. The repository author reviewed all of them and changed none. They are a single labeller's judgement, not a multi-annotator gold set.

**Limits.** 1,000 wines, 14 queries (13 scored: the subset contains no Brunello di Montalcino, so q08 has no relevant wine and is excluded), one labeller. Re-run on the full dataset and more queries before drawing firm conclusions.

## 🔒 Security Features

### SSL/HTTPS

- **Managed SSL certificates**: Azure Container Apps provisions and renews certificates
- **HTTPS enforcement**: HTTP traffic is redirected to HTTPS by the platform
- **SSL termination**: handled by Azure Container Apps

### Security headers

- **HSTS**, **CSP**, **X-Frame-Options**, **X-Content-Type-Options**, Referrer and Permissions policies

### API security

- **API key authentication**: `/ask` and `/chat` require the `X-API-Key` header
- **CORS** limited to the app's origin
- **Input validation**: request size limits, filter allow-lists and OData string escaping
- **Secrets** only from environment variables. Settings objects never include keys in their `repr()`, and the scripts never print keys.

## 🔄 CI/CD Pipeline

[.github/workflows/main.yml](.github/workflows/main.yml) runs on every push to `main`:

1. **Tests**: the offline pytest suite on Python 3.10; the build stops if it fails
2. **Builds** the Docker image and pushes it to GHCR
3. **Deploys** to Azure Container Apps with environment variables from secrets and repository variables

The retrieval settings come from optional **repository variables**. If they are unset, the deployment behaves as before:

| Variable | Default |
| --- | --- |
| `SEARCH_INDEX_NAME` | `demo-index` |
| `RETRIEVAL_MODE` | `lexical` |
| `EMBEDDING_DEPLOYMENT` | `text-embedding-3-small` |
| `EMBEDDING_DIMENSIONS` | `1536` |

Switch production to hybrid only after the hybrid index is filled:

```powershell
gh variable set SEARCH_INDEX_NAME --body "wine-ratings-hybrid"
gh variable set RETRIEVAL_MODE --body "hybrid"
```

Secrets:

```powershell
gh secret set OPENAI_API_KEY          # prompts for the value
gh secret set SEARCH_SERVICE_API_KEY
gh secret set API_KEY
gh secret set ENVIRONMENT --body "production"
Get-Content azure_credentials.json -Raw | gh secret set AZURE_CREDENTIALS
gh secret set PAT
```

## 🐳 Docker

```powershell
docker build -t wine-rag-app .
# The container listens on port 80
docker run -p 8000:80 --env-file .env wine-rag-app
```

## 🧪 Testing the deployed application

```powershell
$url = "https://rg1.jollysea-f7b1fbf9.eastus.azurecontainerapps.io"
Invoke-RestMethod "$url/health"

# Public endpoint
Invoke-RestMethod -Method Post -Uri "$url/ask-public" -ContentType "application/json" `
  -Body '{"message": "Recommend a wine for dinner with steak"}'

# Protected endpoint: read the key from your environment, never hard-code it
Invoke-RestMethod -Method Post -Uri "$url/ask" -ContentType "application/json" `
  -Headers @{ "X-API-Key" = $env:API_KEY } -Body '{"message": "Recommend a wine for dinner with steak"}'
```

`test_secure_webapp_complete.py` is a manual smoke test against the deployed app. It is not part of the pytest suite.

## 📁 Project Structure

```
CICD-RAG-Azure-Docker-GitHubActions/
├── .github/workflows/main.yml       # test → build → deploy
├── webapp/main.py                   # FastAPI app (security, endpoints)
├── wine_rag/                        # shared retrieval package
│   ├── config.py                    # settings from environment variables
│   ├── grapes.py                    # grape derivation and synonyms
│   ├── wine_data.py                 # CSV → documents, embedding text
│   ├── index_schema.py              # hybrid index definition and compatibility checks
│   ├── embeddings.py                # one embedder for documents and queries
│   ├── filters.py                   # validated filters → OData
│   ├── retrieval.py                 # lexical / vector / hybrid
│   ├── rag.py                       # structured context, citations, no-result answers
│   ├── evaluation.py                # nDCG@k, labels, percentiles
│   └── retry.py                     # backoff for transient errors
├── scripts/
│   ├── ingest_hybrid_index.py       # create and fill the hybrid index
│   └── evaluate_retrieval.py        # compare retrieval modes
├── evaluation/                      # queries, label file, labelling guide
├── tests/                           # offline pytest suite
├── examples/1-setup-application/acs.ipynb  # original exploration notebook
├── requirements.txt / requirements-dev.txt
├── Dockerfile
├── wine-ratings.csv                 # 32,780 wines
└── .env.example
```

## 🚨 Troubleshooting

1. **400 "Azure AI Search rejected the query"**: grape/region filters or vector/hybrid mode used against `demo-index`. Point `SEARCH_INDEX_NAME` at the hybrid index.
2. **400 "requires EMBEDDING_DEPLOYMENT"**: set `EMBEDDING_DEPLOYMENT` for vector or hybrid mode.
3. **Ingestion: "incompatible schema … will not be modified"**: the target index exists with other fields or embedding settings. Choose a new `HYBRID_SEARCH_INDEX_NAME`.
4. **"embedding has N dimensions but EMBEDDING_DIMENSIONS is M"**: the deployment does not match the configured dimensions.
5. **401 Unauthorized**: missing or wrong `X-API-Key` on `/ask` or `/chat`.
6. **`UnicodeEncodeError` on Windows**: run `$env:PYTHONUTF8 = "1"`.
7. **500 errors after deployment**: check the container logs with `az containerapp logs show --name rg1 --resource-group rg1 --follow`.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Run `python -m pytest -q`
4. Commit your changes and open a Pull Request

## 📝 License

This project is licensed under the MIT License.

## 📧 Contact

**Bogdan Pogorelc** - [GitHub](https://github.com/bpogorelc)

Project Link: [https://github.com/bpogorelc/CICD-RAG-Azure-Docker-GitHubActions](https://github.com/bpogorelc/CICD-RAG-Azure-Docker-GitHubActions)
