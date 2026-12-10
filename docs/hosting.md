# Hosting a public server

The Chrome extension and the web page need an appraiser server. Locally that is `pubmed-appraiser serve`
on your own computer. To let people use the extension without installing Python, run one server for
everyone. Google Cloud Run's free tier is enough for a small audience, and it costs nothing while idle.

## What a public server does differently

The [Dockerfile](../Dockerfile) sets `PUBMED_APPRAISER_PUBLIC=1`, which turns on limits that keep one
visitor from using up the server or its NCBI quota:

| Setting | Public default | Local default | What it limits |
|---|---|---|---|
| `PUBMED_APPRAISER_MAX_PAPERS` | 20 | 50 | Papers per request (searches and pasted links) |
| `PUBMED_APPRAISER_RATE_LIMIT` | 20 | off | Requests per minute from one IP address |
| `PUBMED_APPRAISER_CONCURRENCY` | 4 | off | Appraisals running at the same time (more wait, then get "busy") |
| `PUBMED_APPRAISER_MAX_CITED` | 100 (Dockerfile) | 400 | Cited papers fetched for each narrative review |
| `PUBMED_APPRAISER_CACHE_MAX` | 3000 (Dockerfile) | 50,000 | Cached responses (Cloud Run's disk is memory) |

Always on, locally too:

- **Other websites can't use the API.** Browser requests from any site except the server's own page and the
  extension are refused, so a page you visit can't spend your NCBI quota.
- **One shared NCBI rate limit.** NCBI allows 3 requests per second per IP without a key and 10 with one.
  The limit is shared by every request the server handles.
- **Readable errors.** When PubMed is slow or down, users see "PubMed did not answer in time. Please try
  again in a minute." instead of a blank error page.

The hosted server has no risk-of-bias models, because those are trained on non-commercial data and are
never published. It judges those domains with its rules, as described in the README.

## Secrets

| Variable | Why |
|---|---|
| `NCBI_API_KEY` | Raises NCBI's limit from 3 to 10 requests per second. Free from your NCBI account settings. |
| `NCBI_EMAIL` | NCBI asks tools to give a contact address, so they can get in touch before blocking heavy use. |

Never put them in the image or the repository. On Cloud Run, keep them in Secret Manager (below).

## Try the image locally

```bash
docker build -t pubmed-appraiser .
docker run --rm -p 8080:8080 pubmed-appraiser
```

Open <http://localhost:8080>. To point the extension at it, set `http://localhost:8080` in its options.

## Deploy to Google Cloud Run

You need a Google Cloud project with billing turned on (the free tier still requires a billing account)
and the [gcloud CLI](https://cloud.google.com/sdk/docs/install).

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
printf '%s' 'YOUR_NCBI_KEY' | gcloud secrets create ncbi-api-key --data-file=-
printf '%s' 'you@example.org' | gcloud secrets create ncbi-email --data-file=-
```

Give the Cloud Run service account access to the two secrets (one-off). Then deploy from the repository folder:

```bash
gcloud run deploy pubmed-appraiser --source . --region europe-west1 \
  --allow-unauthenticated --memory 1Gi --cpu 1 --max-instances 1 --concurrency 8 --timeout 300 \
  --set-secrets NCBI_API_KEY=ncbi-api-key:latest,NCBI_EMAIL=ncbi-email:latest
```

- `--max-instances 1` keeps every request behind one NCBI rate limit, and caps what you could ever be billed.
- After a quiet spell the first request waits a few seconds while the server starts ("cold start").
- Set a [budget alert](https://cloud.google.com/billing/docs/how-to/budgets) on the project, so you hear
  about it before the free tier runs out.

Then set the service URL (`https://pubmed-appraiser-….run.app`) in the extension's options. To make it the
default for everyone, change `DEFAULT_SERVER` in `extension/background.js` and add the URL to
`host_permissions` in `extension/manifest.json`.

## Why not Hugging Face Spaces?

Spaces that run code (Docker or Gradio) now need a paid PRO plan on personal accounts. Only static Spaces
are free. The same Dockerfile works on a paid Space if you ever want one: set the Space's port to 8080.
