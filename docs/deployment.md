# Deployment

The public demo runs on one Google Cloud VM with an NVIDIA T4 GPU.

**Live site:** http://104.196.9.231 (the VM is only running during the demo and grading windows;
see [Running it](#running-it)). Sign in with any demo account; the login page fills the password.

## What runs where

| Part | Where | Port |
|---|---|---|
| Next.js site (`web/`) | Container `web` | 80, public |
| JSON API (`resumematch.api.app`) | Container `api`, CPU only | 8000, private |
| Ollama with `llama3.2:3b` | Container `ollama`, on the T4 | 11434, private |
| Index (`chroma_db/`) and its files (`data/processed/`) | VM disk, mounted into `api` | |

The browser only talks to the site; the site forwards `/api/*` to the API on the VM's internal
Docker network. The API and Ollama ports are not reachable from outside (checked from a laptop on
2026-12-05: no answer on either). Only the language model uses the GPU. Parsing, embedding, search and
the claim checks run on the CPU in the `api` container.

## The VM

| Item | Value |
|---|---|
| Instance | `resumematch-demo`, zone `us-east1-d` |
| Machine | n1-standard-4 (4 vCPUs, 14.6 GB RAM as reported), 1 x Tesla T4 15 GB, driver 580.178.04 |
| Disk | 100 GB standard persistent disk; 43 GB free with the full index in place |
| Image | Deep Learning VM, family `common-cu129-ubuntu-2204-nvidia-580` (Ubuntu 22.04) |
| Public address | Static IP `104.196.9.231` (`resumematch-ip`, region us-east1) |
| Firewall | The project's `default-allow-http` rule (tcp:80 from anywhere) applies through the VM tag `http-server` |
| Maintenance | `onHostMaintenance: TERMINATE`, `automaticRestart: true`: a GPU VM stops for host maintenance and Google starts it again |
| Software | Docker 29.10.1, Docker Compose v5.8.1, NVIDIA Container Toolkit 1.20.2, Ollama 0.40.15 (container image) |
| App | `/opt/resumematch`, a clone of `main` (commit `241ad87` on 2026-12-05) |
| Index | Full: 107,528 postings, 237,902 chunks (3.7 GB), built on a laptop and copied up |

The VM was created from a machine image of the T4 VM used for the latency benchmark, so the GPU
driver and an Ollama install came with it. The native Ollama service from that image is disabled on
this VM; the `ollama` container is the one in use.

## How it was set up

These are the steps that produced the running VM on 2026-12-05.

1. **VM and address.** Reserve the static IP in us-east1, then create the VM from the machine
   image with that IP and the `http-server` tag. us-east1-b and us-east1-c had no T4 free at the
   time; us-east1-d did. `gcp/start.sh` creates a VM from the image family instead, with the same
   tag.

   ```bash
   gcloud compute addresses create resumematch-ip --region=us-east1
   gcloud compute instances create resumematch-demo --zone=us-east1-d \
     --source-machine-image=projects/<project>/global/machineImages/resumematch-image \
     --address=104.196.9.231 --tags=http-server
   ```

2. **Docker with GPU access.** Docker Engine and the Compose plugin from Docker's apt repository,
   the NVIDIA Container Toolkit from NVIDIA's apt repository, then
   `sudo nvidia-ctk runtime configure --runtime=docker`. Check:
   `docker run --rm --gpus all ubuntu:22.04 nvidia-smi` lists the T4.

3. **Code and settings.** Clone the repository into `/opt/resumematch` and write `.env` there:

   ```
   SESSION_SECRET=<openssl rand -hex 32>
   DEMO_PASSWORD=resumematch-demo
   DEMO_PASSWORD_PUBLIC=1
   COOKIE_SECURE=0
   ```

   `COOKIE_SECURE=0` because the site is plain HTTP; set it to 1 only behind HTTPS.

4. **Full index.** Build it on a laptop (`scripts/build_index.py`, 70 minutes on an Apple M4),
   then copy it up instead of building on paid GPU time. The packed index was 1.9 GB and took 111 s
   to upload:

   ```bash
   tar -czf full-index.tgz chroma_db -C data processed
   gcloud compute scp full-index.tgz resumematch-demo:/tmp/ --zone=us-east1-d
   ```

   On the VM, unpack into `/opt/resumematch/chroma_db` and `/opt/resumematch/data/processed`. If an
   older index was there before, delete `data/processed/posting_titles.json` and
   `data/processed/background_terms.json`; the API rebuilds them from the new index when it starts.

5. **Start.** Build one image at a time (building both at once failed once on this 4-CPU VM and
   passed on a retry), then start:

   ```bash
   cd /opt/resumematch
   docker compose -f docker-compose.gcp.yml -f docker-compose.demo.yml build web
   docker compose -f docker-compose.gcp.yml -f docker-compose.demo.yml build api
   docker compose -f docker-compose.gcp.yml -f docker-compose.demo.yml up -d
   ```

   `docker-compose.demo.yml` publishes the site on port 80 and sets `OLLAMA_NUM_PARALLEL=5`. On
   first start the API pulls `llama3.2:3b` into the Ollama container. `curl http://localhost/api/health`
   reports `"postings": 107528` when it is ready.

## Running it

| Task | Command |
|---|---|
| Start the VM | `GCP_PROJECT_ID=<project> ./gcp/start.sh` |
| Stop the VM | `GCP_PROJECT_ID=<project> ./gcp/stop.sh` |
| Health | `curl http://104.196.9.231/api/health` |
| Check every feature and role | `python scripts/smoke_test.py --base http://104.196.9.231` |
| Logs | `docker compose -f docker-compose.gcp.yml -f docker-compose.demo.yml logs api` (on the VM) |

**After a start.** The containers start on their own (`restart: unless-stopped`). The first
analysis loads the model into GPU memory: 61.0 s after an Ollama restart, against 13.7 s for the
next one. In the smoke test that followed the Ollama restart, a filtered search took 113.1 s and a
role report 23.5 s; repeated, they took 10.7 s and 1.8 s. Reading the index from the standard disk
into memory is the likely cause; it was not measured. Before a demo or the grading window, run one plain
analysis, one filtered analysis and one role report.

**Updating the code.** On the VM: `cd /opt/resumematch && git pull`, then the build and `up -d`
commands from step 5. The site is down for about a minute while the containers restart.

**One analysis at a time.** The API serves one resume check at a time. A second user at the same
moment gets HTTP 429 with "Another resume is being checked right now. Try again in a minute."
(seen on 2026-12-05: the second request was answered in 0.4 s, the first finished in 11.6 s).

**GPU capacity.** A stopped VM does not hold its GPU. A start can fail with "does not have enough
resources" when the zone has no T4 free; failed attempts cost nothing. Retry, or create a new VM
from the machine image in another us-east1 zone and move the static IP to it.

**Quota.** The project allows one GPU at a time across all regions, so no other GPU VM in the
project can run while the demo VM is up.

## Measured on the deployed VM

Details, commands and sources are in the Results table in [design.md](design.md#results).

| What | Result |
|---|---|
| Time per resume, full index, one batched model call | Median 13.0 s (min 9.5, max 25.3) |
| Time per resume, full index, 5 parallel calls | Median 10.0 s (min 8.1, max 24.2) |
| Retrieval stages on 237,902 chunks | About 0.78 s (embedding 0.40 s, search 0.29 s) |
| Model calls that failed | 0 of 90 |
| GPU during the benchmark | Peak 96% utilization, 6.9 of 15.4 GB, 65 W; mean utilization 66% over 47 readings |
| First analysis after an Ollama restart | 61.0 s |
| Smoke test against the public address | 54 of 54 checks passed |

## Cost

A T4 VM costs about $0.50 an hour while running (`gcp/start.sh`). While stopped, the project pays
only for storage: the 100 GB disk, the machine image and the reserved static IP. Once grading is
over, stop the VM, then delete the static IP and, when nobody needs it, the VM.
