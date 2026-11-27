# Deployment

SkyWarden has two independently deployable parts:

1. **Web demo** — a static site that runs the detector in the browser (no server).
2. **API** — a Dockerized FastAPI service for programmatic detection and the LLM assistant.

---

## 1. Web demo → GitHub Pages (live, no backend)

In-browser inference means the public demo needs no server. Deployment is
automated by `.github/workflows/pages.yml`, which builds `web/` and publishes it.

**One-time setup:** in the repository, go to **Settings → Pages → Build and
deployment → Source** and choose **GitHub Actions**.

After that, every push to `main` that touches `web/**` or the model artifact
builds and deploys automatically. Live URL:

```
https://mustafa-elsherif.github.io/skywarden/
```

Local preview:
```bash
cd web
npm install
npm run dev      # http://localhost:5173
npm run build    # production build in web/dist
```

The ONNX model is loaded as a static asset and its WASM runtime from a pinned
CDN, so the site is fully self-contained.

---

## 2. API → Docker (any container host)

Build the image from the repository root (the model artifact is baked in):

```bash
docker build -f api/Dockerfile -t skywarden-api .
docker run --rm -p 8000:8000 \
  -e ALLOWED_ORIGINS="https://mustafa-elsherif.github.io" \
  -e GEMINI_API_KEY="$GEMINI_API_KEY" \
  skywarden-api
```

Verify:
```bash
curl http://localhost:8000/health
```
Interactive docs at `http://localhost:8000/docs`.

### Deploy to a managed host
The image listens on `$PORT` (default 8000), so it runs as-is on most container
platforms. One representative path (Google Cloud Run):

```bash
gcloud run deploy skywarden-api \
  --source . --dockerfile api/Dockerfile \
  --region europe-west1 --allow-unauthenticated \
  --set-env-vars ALLOWED_ORIGINS=https://mustafa-elsherif.github.io
```
Set `GEMINI_API_KEY` as a secret/env var on the host to enable the Gemini
assistant; omit it to use the local explainer. Equivalent steps apply to Fly.io,
Render, Railway or any Kubernetes cluster.

### Connect the web demo to the API (optional)
The site works fully without the API. To route the assistant through the API's
Gemini backend, build the web app with the API base URL:
```bash
cd web
VITE_API_BASE="https://<your-api-host>" npm run build
```

---

## Secrets
No secret is ever committed. Keys are read from environment variables only;
`.env` is git-ignored and `.env.example` documents the variables.
