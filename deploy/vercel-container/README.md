# PriorGraph on Vercel (Container runtime)

One Vercel project runs the whole app from `Dockerfile.vercel`: the FastAPI
backend plus the built React frontend (served from `frontend/dist`, same
origin — no CORS or `VITE_API_BASE` needed).

Persistent state stays external (container disk is ephemeral):

- **Database:** Supabase Postgres via `DATABASE_URL`
- **Files:** Vercel Blob (or HF bucket) — base parquet/indexes, HUPD
  feather/tarballs, generated slices. Pulled into `DATA_DIR` at runtime.

## Deploy

1. Publish the data once from your machine (needs a private Blob store
   connected to the project, or set `BLOB_READ_WRITE_TOKEN`):

   ```powershell
   python scripts/publish_base.py --storage blob --all-tarballs
   ```

2. Vercel → New Project → import this repo → Framework Preset: **Container**
   (selected automatically by `Dockerfile.vercel`). Root Directory: repo root.

3. Connect the Blob store to this project (Storage tab) so OIDC env vars are
   injected, and set:

   | Name | Value |
   | --- | --- |
   | `DATABASE_URL` | Supabase pooler connection string |
   | `STORAGE_BACKEND` | `vercel-blob` |
   | `OPENROUTER_API_KEY`, `FAST_CHAIN`, `STRONG_CHAIN` | existing LLM keys |

4. Deploy. Verify `https://<project>.vercel.app/health` → `{"ok": true}` and
   `/api/status` → `{"ready": true}` (first call pulls the base corpus from
   Blob). The frontend is served at `/`.

## Notes

- Hobby limits apply (2 GB RAM, 300 s/request, scale-to-zero after ~5 min
  idle, monthly CPU/memory quotas). The slim fastembed/ONNX image keeps cold
  starts and memory low; both models are pre-cached in the image.
- New slice *building* (multi-GB tarballs) exceeds those limits — pre-built
  slices load from Blob; run builds on a disk-backed container host.
