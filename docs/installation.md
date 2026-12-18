# Installation

Setting up Glydentify-Web on your own machine. For what the tool does, see
[Usage](usage.md).

## Requirements


- Linux with an NVIDIA GPU for prediction (about 3.3 GB of GPU memory per loaded model).
- Python 3.10 (model and backend) and Python 3.12 (agent).
- Node.js 20.19 or newer for the frontend.
- About 3 GB of disk for the agent's reference databases, plus model weight caches.
- For evidence reports: an Ollama server or an OpenAI API key.

## Setup


### 1. Get this repository and the model

```bash
git clone https://github.com/RuiliF/Glydentify-Web_public.git
git clone https://github.com/RuiliF/Glydentify.git
```

### 2. Model and backend environment (Python 3.10)

Follow the [Glydentify README](https://github.com/RuiliF/Glydentify#readme):
install the PyTorch build it specifies, its `requirements.txt`, and the
`foldseek` binary into `Glydentify/bin/`. Prediction scores depend on the
PyTorch version, so use the one it names. Then add the backend's packages to
that same environment:

```bash
pip install -r Glydentify-Web_public/backend/requirements.txt
```

### 3. Agent environment (Python 3.12)

```bash
cd Glydentify-Web_public
python3.12 -m venv agent/.venv
agent/.venv/bin/pip install -r agent/requirements.txt
```

### 4. Command-line tools

The agent calls DIAMOND, HMMER, BLAST+, MMseqs2 and Foldseek. On Ubuntu 24.04:

```bash
sudo apt install diamond-aligner hmmer ncbi-blast+ mmseqs2
```

For Foldseek, use the binary installed in step 2 or the
[upstream release](https://github.com/steineggerlab/foldseek#installation), and
make sure `foldseek` is on the `PATH` of the shell that starts the backend.
Versions are listed under [Third-party dependencies](#third-party-dependencies).

### 5. Configuration

```bash
cp .env.example .env
```

Set `GLYDENTIFY_MODEL_ROOT`, `NCBI_EMAIL` and `UNPAYWALL_EMAIL`, and choose an
LLM. For Ollama, pull the model(s) you expose, for example
`ollama pull qwen3.5:9b`, and set `OLLAMA_MODEL`/`OLLAMA_MODELS` to match. The
selectable models are listed in `agent/src/utils/llm_factory.py`. Every other
setting is optional and documented in `.env.example`.

### 6. Reference databases

```bash
scripts/setup_db.sh
```

This downloads and builds everything the agent reads into `agent/db/` (about
2.7 GB; set `RAG_DB_DIR` to place it elsewhere). It then runs
`scripts/check_setup.py` to confirm the tools, databases and LLM settings.
Re-running it resumes an interrupted setup.

### 7. Run

```bash
scripts/start_backend.sh                 # checks the configuration, then serves on 127.0.0.1:8000
cd frontend && npm ci && npm run dev     # http://127.0.0.1:5173
```

The backend needs the agent environment (step 3) to start. Without the
databases or an LLM, predictions still work, but the training-set identity and
evidence verification are unavailable. To reach a remote server, forward both ports:
`ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 user@server`.

## Third-party dependencies


None of these are distributed with this repository. Each is obtained from its
original source and used under that source's terms.

Tools (tested versions):

- [DIAMOND](https://github.com/bbuchfink/diamond) 2.1.9: CAZy homolog search.
  DIAMOND databases are format-versioned, so keep a compatible release.
- [HMMER](http://hmmer.org/) 3.4 (`hmmscan`, `hmmpress`): dbCAN family assignment.
- [BLAST+](https://www.ncbi.nlm.nih.gov/books/NBK279690/) 2.12.0 (`blastp`, `makeblastdb`): Swiss-Prot homolog search.
- [MMseqs2](https://github.com/soedinglab/MMseqs2) 15-6f452: training-set similarity.
- [Foldseek](https://github.com/steineggerlab/foldseek) commit `ef4e960`: SaProt structure tokens and fold templates.

Data, fetched by `scripts/setup_db.sh`:

- [dbCAN](https://bcb.unl.edu/dbCAN2/) release `db_v5-2-9_5-5-2026`
  (`CAZy.dmnd`, `dbCAN.hmm`), built by the dbCAN team from [CAZy](https://www.cazy.org/).
  Downloaded from the same location the dbCAN team's
  [run_dbcan](https://github.com/bcb-unl/run_dbcan) uses; set `DBCAN_RELEASE` for another release.
- [UniProtKB/Swiss-Prot](https://www.uniprot.org/), current release.
- [RCSB PDB](https://www.rcsb.org/) entries 1KWS, 1JG7 and 3RCE as GT-A, GT-B and GT-C fold templates.
- Glydentify's own training sequences, from `GLYDENTIFY_MODEL_ROOT/data`.

Models and services:

- ESM2, ESMC, SaProt and UniMol weights are downloaded automatically on first
  use (cache locations: `HF_HOME`, `TORCH_HOME`, `UNIMOL_WEIGHT_DIR`).
- An LLM through [Ollama](https://ollama.com/) or the OpenAI API writes the evidence reports.
- Literature comes from NCBI E-utilities, Europe PMC and Unpaywall, using the
  contact address in `NCBI_EMAIL`/`UNPAYWALL_EMAIL`. Only openly available full
  texts are read; otherwise the abstract is used.
- The structure viewer loads [3Dmol.js](https://3dmol.org/) from its CDN.

## Serving it publicly

- Build the frontend with `npm run build` and serve `frontend/dist/` from your web
  server. Proxy `/api/` to the backend on the same origin. To serve under a
  sub-path, build with `VITE_BASE_PATH=/your-path/` and proxy `/your-path/api/*`
  to the backend's `/api/*`.
- Keep the backend bound to `127.0.0.1` behind the proxy and set
  `GLYDENTIFY_PUBLIC_LIMITS=1`. This turns on per-client rate limits; upload
  size and storage limits are in `.env.example`.

---

[Documentation index](README.md) · [Repository root](../README.md)
