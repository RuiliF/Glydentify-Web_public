# Glydentify-Web

Web application for [Glydentify](https://github.com/RuiliF/Glydentify): predict a
glycosyltransferase's nucleotide-sugar donor from its sequence or structure, see
which residues the model attends to on the 3D structure, and optionally build an
evidence report (CAZy family, homologs, fold, training-set similarity and
literature) for the prediction.

A public instance runs at <https://esbg.bmb.uga.edu/glydentify/>.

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

## Documentation

Full documentation is in [`docs/`](docs/README.md):

| | |
|---|---|
| [Installation](docs/installation.md) | Requirements, setup, external tools and databases, serving publicly |
| [Usage](docs/usage.md) | Running predictions and evidence verification; reading the results |
| [Outputs](docs/outputs.md) | Donor scores, attention normalisation, `attention.csv` and `attention_annotated.cif` |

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

## Quick start

Install the prerequisites first ([Installation](docs/installation.md)), then:

```bash
cp .env.example .env                     # set GLYDENTIFY_MODEL_ROOT and contact emails
scripts/setup_db.sh                      # reference databases for evidence verification
scripts/start_backend.sh                 # API on 127.0.0.1:8000
cd frontend && npm ci && npm run dev     # UI on http://127.0.0.1:5173
```

Prediction needs only the model repository; evidence verification also needs
the agent environment, the databases and an LLM.

## Development

```bash
cd backend && python -m pytest tests     # model environment; heavy ML packages are stubbed
cd agent && .venv/bin/python -m pytest tests
cd frontend && npm run build             # type-checks, then builds
```

## Citation

If you use Glydentify-Web, please cite the Glydentify model paper
(Fang et al., *Communications Biology*, 2026) alongside this tool.

## License


MIT; see [LICENSE](LICENSE). Third-party tools and data keep their own terms (see above).
