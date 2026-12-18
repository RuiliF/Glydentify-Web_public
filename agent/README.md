# Glydentify evidence agent

The evidence agent behind Glydentify-Web's "evidence verification". Given a
protein and Glydentify's donor prediction, it collects family, homology, fold,
training-set and literature evidence and writes a report. The web backend runs
it as a subprocess under its own Python 3.12 environment; setup is covered in
the [repository README](../README.md).

## Approach
**Goal:** A decision-support pipeline for Glycosyltransferase (GT) function prediction that prioritizes **provenance over probability**.

Unlike traditional classifiers that output a label ("UDP-Gal"), this system builds an **Evidence Chain**. It explicitly distinguishes between *direct experimental assays* (Gold standard), *homology to characterized enzymes* (Silver standard), and *computational inference* (Bronze standard).

---

## Pipeline
The system follows a strict workflow with an **Active Reasoning Core**.

```mermaid
flowchart TD
    Norm[Normalization] --> Tax[Taxonomy]
    Tax --> Hom[Homology]
    Hom --> LitSearch[Literature Retrieval]
    LitSearch --> Supervisor{Supervisor: Decision Matrix}
    
    Supervisor -- "Action: Search Literature" --> LitTriage[Literature Triage]
    LitTriage --> Supervisor

    Supervisor -- "Action: Genomic Context" --> GenomicTool[Genomic Analysis]
    GenomicTool --> Supervisor

    Supervisor -- "Action: Finalize" --> Report[Report Generation]

    subgraph "The Reasoning Core"
    Supervisor
    LitTriage
    GenomicTool
    end
```

### 1. Normalization (`src/nodes/normalization.py`)

Downstream steps must operate on a Sequence Object, not an ID string.

**Input**: UniProt ID, NCBI Accession, or Raw Sequence.

**Output**:

 - Canonical Sequence (FASTA).

 - Organism (or "Unknown").

 - Primary Identifier (UniProt > NCBI > Hash).

### 2. Taxonomy (`src/nodes/taxonomy.py`)

**Goal**: Route retrieval strategies based on structural family.

**Tool**: HMMER `hmmscan` vs local GT-A and CAZy profiles.

**Output**:

 - Best CAZy Family (e.g., GT6).

 - Confidence (High/Medium/Low).

 - *Fallback*: Pfam/InterPro if CAZy fails.

### 3. Homology (`src/nodes/homology.py`)

**Goal**: Anchor evidence on a curated "Verified Dataset" of characterized GTs.

**Tool**: BLAST/DIAMOND vs `verified_gt_db`.

**The Tiers (Hard Rules)**:

 - **Tier A (Near-Identical)**: ≥95% Identity AND ≥90% Coverage.

 - **Tier B (Strong Homolog)**: 70–95% Identity AND ≥80% Coverage.

 - **Tier C (Remote)**: 40–70% Identity AND ≥70% Coverage (Flag as "Weak").

**Action**: For every Tier A/B hit, inherit its verified function as Indirect Evidence (E1).

### 4. Literature Retrieval (`src/nodes/literature.py`)

**Goal**: Initial broad search for the Primary ID and top Homologs.

**Action**: Fetches candidate PMIDs for the Supervisor to evaluate.

### 5. Supervisor (The Decision Matrix)

**Goal**: Evaluate current findings and decide the next best action.

**Scenarios**:
 - **Scenario A (High Homology)**: Triggers *Literature Triage* to find papers for homologs.
 - **Scenario B (Ambivalence)**: Triggers *Genomic Context* to look for "Guilt by Association" markers.
 - **Scenario C (Sufficient Info)**: Triggers *Report Generation*.

### 6. Literature Triage & Extraction (`src/nodes/literature.py`)

**Goal**: Turn PDF/Text into Data using a Two-Stage LLM process.

**Actions**:
 1. **Triage Prompt**: Read Abstract -> PASS/FAIL based on experimental evidence (recombinant, kinetics).
 2. **Extraction Prompt**: Extract Assay Type, Donors, and Kinetics into structured JSON.

### 7. Report Generation (`src/nodes/report.py`)

**Output**: A decision matrix, not a single label.

 - **Protein Context**: (Family GT6, Organism H. sapiens).

 - **Direct Evidence**: None / Papers [X, Y].

 - **Indirect Evidence**: "Supported by Tier A homolog Q9H221 (UDP-Gal)."
 
 - **Genomic Context**: "Adjacent to UDP-glucose 4-epimerase."

## Running it directly

`runner.py` is the entry point the web backend uses. It reads an initial agent
state as JSON, writes `progress.json` as each step completes, and writes its
artifacts into the output directory:

```bash
cd agent
set -a; source ../.env; set +a        # the agent reads its settings from the environment
.venv/bin/python runner.py --input state.json --output-dir results/my_run
```

`state.json` needs at least `{"input_query": "<UniProt/NCBI accession or sequence>"}`.
Optional keys:

- `glydentify_predictions`: donor predictions from the caller (the web backend always supplies these).
- `web_annotated_cif`: an attention-annotated CIF to embed in the report.
- `literature_search_mode`: `fast` or `deep`.
- `llm_model`: one of the configured models (see `src/utils/llm_factory.py`).

Outputs are `artifacts.json`, `report_<id>.md` and `.html`,
`conversation_history.json` and `progress.json`, plus intermediate
BLAST/DIAMOND/Foldseek files.

The runner's arguments, these state keys, the `progress.json` shape and the
artifact names are what `backend/app/evidence_service.py` relies on; change
both sides together.

## Literature access

Full texts are read only from openly available copies: Europe PMC, PubMed
Central, open-access locations reported by Unpaywall, and publicly readable
article pages. When none exists, the agent uses the abstract.

## Tests

```bash
cd agent
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest tests -q
```

No GPU inference or paid LLM calls are made. Some tests query public NCBI and
Europe PMC services, so they need network access.
