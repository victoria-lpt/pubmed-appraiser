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

The shared server runs in the Google Cloud project `pubmed-appraiser-vl`, region `us-central1`, at
<https://pubmed-appraiser-909463295457.us-central1.run.app>. You need the
[gcloud CLI](https://cloud.google.com/sdk/docs/install) and a project with billing linked (the free tier
still requires a billing account). A new project's build account also needs the Cloud Run Builder role
(`roles/run.builder`). Deploy from the repository folder:

```bash
gcloud run deploy pubmed-appraiser --source . --project pubmed-appraiser-vl --region us-central1 \
  --allow-unauthenticated --memory 1Gi --cpu 1 --min-instances 0 --max-instances 1 --concurrency 8 \
  --timeout 300 --cpu-throttling --no-cpu-boost
```

What keeps it inside the free tier:

| Setting | Why |
|---|---|
| `--min-instances 0 --max-instances 1` | Nothing runs while idle; one instance at most, behind one NCBI rate limit |
| `--cpu-throttling --no-cpu-boost` | CPU is billed only while a request is being handled |
| `us-central1` | Inside the free tiers for Cloud Run, Cloud Storage and Artifact Registry |
| Artifact Registry cleanup: keep the newest image | Images stay under the free 0.5 GB (one app image is about 330 MB) |
| Budget of €1 with alerts at 1%, 50% and 100% | Emails at the first cent, and it drives the billing guard below |

Right after a redeploy, the previous image stays in the registry until the cleanup runs (it deletes
images older than an hour). To free the space at once, delete the older image in the Cloud Console
(Artifact Registry → `cloud-run-source-deploy`).

**NCBI key (optional).** Without one the server stays within NCBI's 3 requests per second. To add one, keep
it in Secret Manager (six secret versions are free), give the service's account access, and redeploy with
`--set-secrets NCBI_API_KEY=ncbi-api-key:latest`.

## Billing guard: stop the service at the first cent

A budget alert only sends emails. To make sure the shared server can never cost money, the budget also
publishes to the Pub/Sub topic `billing-guard`, which runs the function in
[deploy/billing-guard](../deploy/billing-guard/main.py). As soon as the project's cost reaches €0.01 it:

1. **removes public access from the service** (within seconds of the function running): everyone gets
   403, so no instance runs and nothing more is billed;
2. **unlinks the billing account from the project**: nothing in it can be charged any more, and Google
   shuts the remaining resources down over the next few minutes.

Budget updates are based on billing data, which Google reports with a delay of a few hours, so the guard
acts on spend as soon as Google knows about it, not to the second.

The function runs as the service account `billing-guard@pubmed-appraiser-vl.iam.gserviceaccount.com`,
which can only change the project's billing link (Project Billing Manager), administer this one Cloud
Run service, and receive the Pub/Sub events.

Redeploy it from the repository folder:

```bash
gcloud functions deploy billing-guard --gen2 --project pubmed-appraiser-vl --region us-central1 \
  --runtime python312 --source deploy/billing-guard --entry-point guard --trigger-topic billing-guard \
  --service-account billing-guard@pubmed-appraiser-vl.iam.gserviceaccount.com \
  --trigger-service-account billing-guard@pubmed-appraiser-vl.iam.gserviceaccount.com \
  --memory 256Mi --max-instances 1 --no-allow-unauthenticated \
  --set-env-vars PROJECT_ID=pubmed-appraiser-vl,SERVICE=projects/pubmed-appraiser-vl/locations/us-central1/services/pubmed-appraiser,STOP_AT=0.01
```

Add `SIMULATE=true` to the variables to test it without consequences: it then only logs what it would do.

### Turning the service back on after the guard fired

Find out what cost money first (Billing → Reports), fix it, then:

```bash
gcloud billing projects link pubmed-appraiser-vl --billing-account=YOUR_BILLING_ACCOUNT_ID
gcloud run services add-iam-policy-binding pubmed-appraiser --project pubmed-appraiser-vl \
  --region us-central1 --member=allUsers --role=roles/run.invoker
```

The guard was tested for real on 10 December 2026: a test budget message took the service offline
(403) and unlinked billing, and the two commands above brought it back.

## Why not Hugging Face Spaces?

Spaces that run code (Docker or Gradio) now need a paid PRO plan on personal accounts. Only static Spaces
are free. The same Dockerfile works on a paid Space if you ever want one: set the Space's port to 8080.
