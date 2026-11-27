# External requirements

The project runs end to end with no manual steps and no private credentials.
This file records the few optional items and the single data source, for
transparency.

## Dataset (no action needed)
Training data is pulled automatically from a **public, no-login** source on the
Hugging Face Hub (`kc34251/Drone-Detection`) by `ml/download_data.py`. No API
key or account is required. No login-gated dataset is used.

## Optional: LLM assistant key
The analyst assistant works out of the box with a local, offline explainer. To
enable the richer multilingual Gemini-backed answers, set one environment
variable (free tier is sufficient):

1. Create a Gemini API key at <https://aistudio.google.com/app/apikey>.
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY=...`.

Without the key, `/explain` automatically uses the local explainer — the feature
is never broken, only upgraded.

## Pretrained base weights (no action needed)
`ml/train.py` downloads COCO-pretrained `yolov8n.pt` automatically on first run
(public, ~6 MB). No account required.
