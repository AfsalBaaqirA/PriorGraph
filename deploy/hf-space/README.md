---
title: PriorGraph API
emoji: 🔎
colorFrom: gray
colorTo: black
sdk: docker
app_port: 7860
pinned: false
---

# PriorGraph backend Space

This folder is a template for the Hugging Face **Docker Space** that runs the
FastAPI backend. The Space repo mirrors the main PriorGraph repo (it only needs
this `README.md` metadata, the root `Dockerfile`, `.dockerignore`, `src/`,
`requirements.txt` and `frontend/`).

## Create the Space

1. Create a new Space → SDK: **Docker** → hardware: **CPU Basic** (free).
2. Push the repo to the Space:

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space-name>
   git push space main
   ```

   Make sure the Space's `README.md` starts with the YAML block above (copy it
   over the mirrored README if needed).

3. **Settings → Variables and secrets** (all server-side, never in Vercel):

   | Name | Value |
   | --- | --- |
   | `HF_DATA_BUCKET` | `<user>/priorgraph-data` (leave unset if mounting the bucket as a volume) |
   | `HF_TOKEN` | read token (needs write only for API-mode slice uploads) |
   | `DATABASE_URL` | Neon/Supabase Postgres connection string |
   | `ALLOWED_ORIGINS` | `https://<your-app>.vercel.app` |
   | `ALLOWED_ORIGIN_REGEX` | `https://.*\\.vercel\\.app` (optional, preview deploys) |
   | `OPENROUTER_API_KEY` | existing LLM key |
   | `FAST_CHAIN`, `STRONG_CHAIN` | existing model chains |

4. **Persistent storage** — attach the storage bucket `priorgraph-data` as a
   volume mounted at `/home/user/app/data`. With the volume mounted, the app
   reads/writes base files and slices directly on the bucket (leave
   `HF_DATA_BUCKET` unset to avoid uploading a slice onto itself). Without a
   volume mount, keep `HF_DATA_BUCKET` set and the backend syncs via the bucket
   API instead.

5. Point the Vercel frontend at the Space with `VITE_API_BASE=https://<user>-<space-name>.hf.space`.

The free CPU Basic tier sleeps after inactivity; the first request afterwards
wakes it. Because data, slices and DB are remote, nothing is lost on restart —
only the on-demand HUPD year tarballs are re-downloaded when a new slice needs
them.
