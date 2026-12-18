# Glydentify-Web

Web application for [Glydentify](https://github.com/RuiliF/Glydentify): predict a
glycosyltransferase's nucleotide-sugar donor from its sequence or structure, see
which residues the model attends to on the 3D structure, and optionally build an
evidence report (CAZy family, homologs, fold, training-set similarity and
literature) for the prediction.

## Features

- GT-A and GT-B models: `ESM2-UniMol`, `ESMC-UniMol` and `SaProt-UniMol`.
- Input as a pasted sequence, a UniProt/NCBI accession, an AlphaFold DB
  structure, or an uploaded PDB/CIF/mmCIF file (chains are parsed automatically).
- Donor probabilities and per-residue attention, with the structure coloured by
  attention for a chosen donor; download `attention.csv` and
  `attention_annotated.cif`.
- An out-of-distribution warning: the input's highest identity to the selected
  fold's training set (MMseqs2).
- Evidence verification: an LLM-driven agent that gathers and reports
  supporting evidence, retrievable later by its key.

## Repository layout

```
backend/    FastAPI service (Python 3.10, runs in the model's environment)
frontend/   React + Vite user interface
agent/      Evidence agent (Python 3.12, run by the backend as a subprocess)
scripts/    start_backend.sh, setup_db.sh, check_setup.py, build_training_db.py
```

The prediction model is the separate [Glydentify](https://github.com/RuiliF/Glydentify)
repository, located through `GLYDENTIFY_MODEL_ROOT`. The backend imports it
in-process so checkpoints stay loaded on the GPU. The agent needs a different
Python version and library stack, so it runs in its own environment.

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

## Using the application

**Out-of-distribution warning.** As soon as a sequence is entered, the input
panel shows its highest identity to the selected fold's training set. It is a
caution, not a gate: a prediction is still produced.

- ≥ 95%: near-identical to a training example; closer to recall than generalisation.
- ≥ 70%: a close relative is in the training set.
- ≥ 40%: a moderate homolog.
- Lower, or no hit: out of distribution, and possibly not a glycosyltransferase.

**Evidence keys.** Each evidence verification has a key, shown in the panel.
Runs are queued (one at a time by default), and a key can be used before the run
finishes: paste it into the panel, open the page with `?evidence=<key>`, or call
`GET /api/evidence/<key>` and `GET /api/evidence/<key>/download/<artifact>`.

**GPU memory.** No CUDA context is created until the first prediction. A loaded
model is released after `GLYDENTIFY_MODEL_IDLE_TIMEOUT` seconds unused (default
900); reloading takes a few seconds. An idle server keeps about 0.5 GB for the
CUDA context.

**Stored data.** Jobs and evidence results are written to `data/` (or
`GLYDENTIFY_DATA_DIR`). Everything there is a cache and safe to delete. Evidence
results are reused for the same query unless `force_refresh` is requested.

## Serving it publicly

- Build the frontend with `npm run build` and serve `frontend/dist/` from your web
  server. Proxy `/api/` to the backend on the same origin. To serve under a
  sub-path, build with `VITE_BASE_PATH=/your-path/` and proxy `/your-path/api/*`
  to the backend's `/api/*`.
- Keep the backend bound to `127.0.0.1` behind the proxy and set
  `GLYDENTIFY_PUBLIC_LIMITS=1`. This turns on per-client rate limits; upload
  size and storage limits are in `.env.example`.

## Development

```bash
cd backend && python -m pytest tests                    # model environment; heavy ML packages are stubbed
cd agent && .venv/bin/python -m pytest tests            # needs pytest; some tests use the network
cd frontend && npm run build                            # type-checks, then builds
```

## Planned

- When a relevant paper has no openly available full text, list it in the
  report so the user can obtain the PDFs themselves and upload them as a zip;
  the evidence analysis then re-runs on those full texts.

## License

MIT; see [LICENSE](LICENSE). Third-party tools and data keep their own terms (see above).
