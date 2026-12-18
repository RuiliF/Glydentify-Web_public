#!/usr/bin/env bash
# Download and build the reference databases the evidence agent reads (~2.7 GB).
#
#   scripts/setup_db.sh [DB_DIR]
#
# DB_DIR defaults to $RAG_DB_DIR, then agent/db. Finished components are
# skipped, so re-running after an interruption resumes where it stopped.
#
#   CAZy.dmnd          dbCAN release, prebuilt DIAMOND database   https://bcb.unl.edu/dbCAN2/
#   dbCAN.hmm (+.h3*)  dbCAN release, HMMER profiles, pressed     https://bcb.unl.edu/dbCAN2/
#   swissprot_db.*     UniProtKB/Swiss-Prot, BLAST+ database      https://www.uniprot.org/
#   templates/*.pdb    PDB 1KWS (GT-A), 1JG7 (GT-B), 3RCE (GT-C)  https://www.rcsb.org/
#   training/          Glydentify training sequences, MMseqs2     from GLYDENTIFY_MODEL_ROOT
#
# Needs curl, gzip, hmmpress (HMMER), makeblastdb (BLAST+) and mmseqs (MMseqs2).
# The dbCAN release is pinned to the one the evidence agent was validated with;
# set DBCAN_RELEASE to use another (see the run_dbcan documentation).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.env"
    set +a
fi

DB_DIR="${1:-${RAG_DB_DIR:-$REPO_ROOT/agent/db}}"
DBCAN_RELEASE="${DBCAN_RELEASE:-db_v5-2-9_5-5-2026}"
DBCAN_URL="https://dbcan.s3.us-west-2.amazonaws.com/$DBCAN_RELEASE"
SPROT_URL="https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz"
RCSB_URL="https://files.rcsb.org/download"

log()  { printf '==> %s\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "$1 is required but not on PATH (see README, Third-party dependencies)"; }

# Download to a .part file first so an interrupted transfer is never mistaken
# for a finished one on the next run.
fetch() {
    curl -fL --retry 3 -o "$2.part" "$1" || die "download failed: $1"
    mv "$2.part" "$2"
}

for tool in curl gzip hmmpress makeblastdb mmseqs; do need "$tool"; done
[[ -n "${GLYDENTIFY_MODEL_ROOT:-}" ]] \
    || die "GLYDENTIFY_MODEL_ROOT is not set; the training-set database is built from its data/."

mkdir -p "$DB_DIR/templates"
DB_DIR="$(cd "$DB_DIR" && pwd)"
cd "$DB_DIR"
log "database directory: $DB_DIR"

log "CAZy DIAMOND database (dbCAN $DBCAN_RELEASE, about 2.2 GB)"
[[ -s CAZy.dmnd ]] || fetch "$DBCAN_URL/CAZy.dmnd" CAZy.dmnd

log "dbCAN HMM profiles (dbCAN $DBCAN_RELEASE)"
[[ -s dbCAN.hmm ]] || fetch "$DBCAN_URL/dbCAN.hmm" dbCAN.hmm
[[ -s dbCAN.hmm.h3f ]] || hmmpress -f dbCAN.hmm >/dev/null

log "UniProtKB/Swiss-Prot BLAST database (current release)"
if [[ ! -s swissprot_db.pin ]]; then
    fetch "$SPROT_URL" uniprot_sprot.fasta.gz
    gzip -dc uniprot_sprot.fasta.gz > uniprot_sprot.fasta
    makeblastdb -in uniprot_sprot.fasta -dbtype prot -out swissprot_db >/dev/null
    rm -f uniprot_sprot.fasta.gz uniprot_sprot.fasta
fi

log "fold templates from the PDB"
for id in 1KWS 1JG7 3RCE; do
    [[ -s "templates/$id.pdb" ]] || fetch "$RCSB_URL/$id.pdb" "templates/$id.pdb"
done

log "Glydentify training-set database"
if [[ ! -s training/trainingDB ]]; then
    python3 "$REPO_ROOT/scripts/build_training_db.py" \
        --data-dir "$GLYDENTIFY_MODEL_ROOT/data" --out "$DB_DIR/training"
fi

AGENT_PYTHON="${RAG_GLYDENTIFY_PYTHON:-$REPO_ROOT/agent/.venv/bin/python}"
if [[ -x "$AGENT_PYTHON" ]]; then
    log "checking the agent setup"
    RAG_DB_DIR="$DB_DIR" "$AGENT_PYTHON" "$REPO_ROOT/scripts/check_setup.py"
else
    log "done. Create agent/.venv (see README), then run scripts/check_setup.py with it."
fi
