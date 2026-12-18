import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  AlertTriangle,
  Download,
  HelpCircle,
  Loader2,
  Play,
  Quote,
  RefreshCw,
  Search,
  Trash2,
  Upload,
} from "lucide-react";
import "./styles.css";

// A production build calls the API on its own origin under the same base path
// (VITE_BASE_PATH); the dev server talks to a local backend.
const API_BASE = import.meta.env.VITE_API_BASE ??
  (import.meta.env.PROD ? import.meta.env.BASE_URL.replace(/\/$/, "") : "http://127.0.0.1:8000");

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type Chain = { chain_id: string; residue_count: number; sequence: string; sequence_preview: string };

type Probability = { donor: string; probability: number; predicted: boolean };

type AttentionRow = {
  position: number;
  raw_attention: number;
  normalized_attention: number;
  chain_id?: string;
  residue_number?: number;
  insertion_code?: string | null;
  residue_name?: string;
};

type SortMode = "attention" | "sequence";
type LabelMode = "top5" | "high" | "top10" | "top20" | "none";
type LiteratureSearchMode = "fast" | "balanced" | "deep";

type Prediction = {
  job_id: string;
  chain_id?: string | null;
  donor_source?: "auto" | "requested";
  model_type: string;
  fold: string;
  donor: string;
  selected_probability: number;
  predicted_donors: string[];
  probabilities: Probability[];
  attention: AttentionRow[];
  annotated_structure: string | null;
  sequence_length: number;
  structure_sequence_length: number | null;
  sequence_match: boolean | null;
};

type ResolvedEntity = {
  input_type: string;
  primary_id: string | null;
  organism: string | null;
  protein_name: string | null;
  gene_name: string | null;
  sequence: string;
  sequence_length: number;
  structure_source: string | null;
  structure_available: boolean;
};

type LookupResult = {
  status: "resolved" | "candidates" | "not_found" | "error";
  resolved_entity: ResolvedEntity | null;
  candidates: ResolvedEntity[];
  warnings: string[];
};

type SequenceAudit = {
  classification: "direct" | "homolog" | "none";
  top_hit_accession: string | null;
  top_hit_name: string | null;
  identity: number | null;
  query_coverage: number | null;
  subject_coverage: number | null;
  query_length: number | null;
  subject_length: number | null;
  length_delta: number | null;
  evalue: number | null;
  alignment_file: string | null;
};

type EvidenceClaim = {
  kind: "donor" | "acceptor";
  scope: "direct" | "homolog";
  value: string;
  raw?: string;
  entity_assayed?: string;
  pmid?: string;
  title?: string;
  year?: string;
  via_homolog?: string;
  identity?: string;
  source_paper?: string;
  // Sentences the model quoted, verified verbatim against the text it read.
  quotes?: string[];
  source_text?: string;
  source_text_chars?: number;
  source_text_truncated?: boolean;
  has_full_text?: boolean;
};

type TrainingSimilarity = {
  available: boolean;
  detected?: boolean;
  fold?: string | null;
  search?: { sensitivity?: string; evalue?: number; max_seqs?: number };
  other_fold_best?: {
    fold?: string | null;
    max_identity?: number;
    closest?: { accession: string } | null;
  } | null;
  reason?: string;
  max_identity?: number;
  band?: string;
  interpretation?: string;
  hits_considered?: number;
  closest?: {
    accession: string;
    identity: number;
    query_coverage: number;
    fold?: string;
    donor?: string;
  } | null;
};

type HomologLiteratureScope = {
  mode?: string;
  homolog_max?: number;
  min_identity?: number;
  tier_a_available?: number;
  searched?: { id: string; identity: number }[];
  skipped_below_identity?: number;
  best_skipped_identity?: number;
  stopped_at_limit?: boolean;
  stopped_candidate_budget?: boolean;
  skipped_no_gene_name?: number;
  order?: string;
  disabled?: boolean;
};

type Provenance = {
  agent_version?: string;
  llm_model?: string | null;
  literature_search_mode?: string | null;
  generated_at?: string | null;
  started_at?: string | null;
  served_from_cache?: boolean;
  cache_key?: string;
};

type EvidenceSummary = {
  predicted_donor: string | null;
  predicted_donor_score: number | null;
  selected_attention_donor?: string | null;
  selected_attention_score?: number | null;
  donor_scores: Record<string, number> | null;
  cazy_family: string | null;
  predicted_fold: string | null;
  display_fold: string | null;
  fold_source: string | null;
  family_confidence: string | null;
  evidence_level: string | null;
  unresolved_extractions_count?: number;
  legacy_attribution?: boolean;
  direct_donors: string[];
  homolog_donors: string[];
  direct_donor_chips?: string[];
  homolog_donor_chips?: string[];
  direct_donor_raw?: string[];
  homolog_donor_raw?: string[];
  direct_donor_claims?: EvidenceClaim[];
  homolog_donor_claims?: EvidenceClaim[];
  unattributed_direct_donors?: string[];
  unattributed_homolog_donors?: string[];
  acceptor_evidence_level?: string | null;
  acceptor_basis?: string | null;
  direct_acceptors?: string[];
  homolog_acceptors?: string[];
  inferred_acceptors?: string[];
  direct_acceptor_chips?: string[];
  homolog_acceptor_chips?: string[];
  inferred_acceptor_chips?: string[];
  direct_acceptor_raw?: string[];
  homolog_acceptor_raw?: string[];
  direct_acceptor_claims?: EvidenceClaim[];
  homolog_acceptor_claims?: EvidenceClaim[];
  unattributed_direct_acceptors?: string[];
  unattributed_homolog_acceptors?: string[];
  llm_model?: string | null;
  primary_id?: string | null;
  input_query?: string | null;
  organism?: string | null;
  canonical_sequence?: string | null;
  homolog_literature?: HomologLiteratureScope | null;
  training_similarity?: TrainingSimilarity | null;
  direct_acceptor_class_chips?: string[];
  homolog_acceptor_class_chips?: string[];
  direct_papers: PaperRef[];
  homolog_papers: HomologPaperRef[];
  direct_papers_total?: number | null;
  homolog_papers_total?: number | null;
  papers_shown_limit?: number | null;
  tier_a_hits: HomologHit[];
  tier_b_hits?: HomologHit[];
  search_scope?: SearchScope | null;
  sequence_audit: SequenceAudit | null;
};

type SearchScope = {
  homology?: {
    cazy_max_target_seqs?: number;
    cazy_evalue?: number;
    cazy_hits_returned?: number;
    swissprot_max_target_seqs?: number;
    swissprot_evalue?: number;
    swissprot_hits_returned?: number;
    tier_a_min_identity?: number;
    tier_definition?: string;
    identical_excluded?: string[];
    same_protein_excluded?: string[];
    same_protein_min_identity?: number;
    cazy_hits_kept?: number;
    strain_copies_collapsed?: number;
    tier_a_count?: number;
    tier_b_count?: number;
  } | null;
  literature_mode?: string;
  literature_candidates_considered?: number;
  homolog_publications_considered?: number;
  papers_shown_limit?: number;
};

type PaperRef = {
  pmid: string;
  title: string;
  year: string;
  authors: string;
  journal: string;
  doi?: string;
};

type HomologPaperRef = PaperRef & { via_homolog?: string; identity?: string };

type HomologHit = {
  id: string;
  identity: number;
  coverage?: number;
  query_cover?: number;
  organism?: string;
  function?: string;
  ec_number?: string;
};

type EvidenceState = {
  verification_id: string;
  status: string;
  current_step: string | null;
  reused: boolean;
  last_verified: string | null;
  summary: EvidenceSummary | null;
  artifacts: Record<string, string>;
  error: string | null;
  provenance?: Provenance | null;
  job_id?: string | null;
  queue_position?: number | null;
  max_concurrent_runs?: number;
};

type HealthStatus = {
  ok: boolean;
  device?: string;
  rag_ready?: boolean;
  missing_tools?: string[];
  active_work?: {
    kind?: string;
    phase?: string;
    model_type?: string;
    fold?: string;
    residue_count?: number;
    elapsed_seconds?: number;
    device?: string;
  } | null;
  gpu_queue?: {
    running: number;
    waiting: number;
    max_waiting: number;
    operation?: string;
    elapsed_seconds?: number;
  };
  evidence_queue?: {
    running: number;
    queued: number;
    max_running: number;
    max_queued: number;
    current?: {
      verification_id?: string;
      status?: string;
      step?: string;
      started_at?: string;
    } | null;
  };
  retention?: string;
};

declare global {
  interface Window {
    $3Dmol?: any;
  }
}

// ---------------------------------------------------------------------------
// Display names
// ---------------------------------------------------------------------------

// Model class labels ("UDP-N-Acetylglucosamine", "UDP-Glucuronic_Acid") are
// shown in the conventional abbreviations the literature and the evidence
// report use ("UDP-GlcNAc", "UDP-GlcA"), so a prediction and the paper that
// confirms it read the same. Display only: the labels sent to the API are
// unchanged.
const SUGAR_ABBREVIATIONS: Record<string, string> = {
  "n-acetylglucosamine": "GlcNAc",
  "n-acetylgalactosamine": "GalNAc",
  "glucuronic acid": "GlcA",
  "galacturonic acid": "GalA",
  "sialic acid": "Neu5Ac",
  "n-acetylneuraminic acid": "Neu5Ac",
  glucose: "Glc",
  galactose: "Gal",
  mannose: "Man",
  xylose: "Xyl",
  fucose: "Fuc",
  rhamnose: "Rha",
  arabinose: "Ara",
};

function donorLabel(name: string | null | undefined): string {
  const text = String(name ?? "").trim();
  const m = text.match(/^(UDP|GDP|ADP|CDP|CMP|dTDP|TDP)-(.+)$/);
  if (!m) return text.replace(/_/g, " ");
  const sugar = m[2].replace(/_/g, " ").toLowerCase();
  return `${m[1]}-${SUGAR_ABBREVIATIONS[sugar] ?? m[2].replace(/_/g, " ")}`;
}

function foldLabel(fold: string | null | undefined): string {
  const f = String(fold ?? "").trim();
  return /^gt[-_ ]?[ab]$/i.test(f) ? `GT-${f.slice(-1).toUpperCase()}` : f.toUpperCase();
}

// ---------------------------------------------------------------------------
// Viewer helpers
// ---------------------------------------------------------------------------

function normalizeSeq(seq: string): string {
  return seq.replace(/\s+/g, "").toUpperCase();
}

// The amino-acid box tracks the loaded structure unless something else was put
// there: it follows while empty or while it still equals the chain it was taken
// from, and is otherwise left alone so a genuine mismatch stays visible.
function followsChain(current: string, previousChainSeq: string | null | undefined): boolean {
  return (
    !current.trim() ||
    (!!previousChainSeq && normalizeSeq(current) === normalizeSeq(previousChainSeq))
  );
}

// SaProt tokens pair each residue (upper case) with its 3Di state.
function aminoAcidsFromSaprot(saprot: string): string {
  return saprot
    .replace(/\s+/g, "")
    .split("")
    .filter((_, i) => i % 2 === 0)
    .join("");
}

const MODEL_LABELS: Record<string, string> = {
  esm2: "ESM2-UniMol",
  esmc: "ESMC-UniMol",
  saprot: "SaProt-UniMol",
};

function makeResSel(row: AttentionRow): object {
  if (row.residue_number != null && row.chain_id) {
    return { resi: row.residue_number, chain: row.chain_id };
  }
  return { resi: row.position };
}

function computeLabeledResidues(attention: AttentionRow[], mode: LabelMode): AttentionRow[] {
  if (mode === "none") return [];
  const sorted = [...attention].sort(
    (a, b) => b.normalized_attention - a.normalized_attention || a.position - b.position
  );
  if (mode === "top5") return sorted.slice(0, 5);
  if (mode === "high") return sorted.filter((r) => r.normalized_attention >= 0.5);
  if (mode === "top10") return sorted.slice(0, 10);
  if (mode === "top20") return sorted.slice(0, 20);
  return [];
}

const WATER_RESIDUES = ["HOH", "WAT", "DOD"];

function applyLigandStyles(viewer: any): void {
  viewer.addStyle(
    { hetflag: true },
    {
      stick: { colorscheme: "greenCarbon", radius: 0.18 },
      sphere: { colorscheme: "greenCarbon", radius: 0.32, scale: 0.32 },
    }
  );
  viewer.setStyle({ resn: WATER_RESIDUES }, {});
}

function applyViewerStyles(
  viewer: any,
  cifData: string,
  prediction: Prediction,
  labeledResidues: AttentionRow[],
  focusedResidue: AttentionRow | null,
  selectedChainId: string | null
): void {
  viewer.clear();
  viewer.addModel(cifData, "cif");

  const attentionCartoon = {
    colorfunc: (atom: { b?: number }) => {
      const v = Math.max(0, Math.min(1, atom.b ?? 0));
      const r = Math.round(147 + v * 108);
      const g = Math.round(197 - v * 142);
      const b = Math.round(253 - v * 207);
      return (r << 16) | (g << 8) | b;
    },
  };

  if (selectedChainId) {
    viewer.setStyle(
      { chain: selectedChainId, invert: true },
      { cartoon: { color: 0xcbd5e1, opacity: 0.18 } }
    );
    viewer.setStyle({ chain: selectedChainId }, { cartoon: attentionCartoon });
  } else {
    viewer.setStyle({}, { cartoon: attentionCartoon });
  }
  applyLigandStyles(viewer);

  const top5 = [...prediction.attention]
    .sort((a, b) => b.normalized_attention - a.normalized_attention)
    .slice(0, 5);
  const highlightRows = labeledResidues.length > 0 ? labeledResidues : top5;

  for (const row of highlightRows) {
    viewer.addStyle(makeResSel(row), { stick: { radius: 0.15 }, sphere: { radius: 0.25 } });
  }

  for (const row of labeledResidues) {
    const tag = row.residue_name
      ? `${row.residue_name}${row.residue_number ?? row.position}`
      : String(row.position);
    viewer.addLabel(
      `${tag} (${row.normalized_attention.toFixed(2)})`,
      { fontSize: 10, backgroundOpacity: 0.6, backgroundColor: 0xffffff, fontColor: 0x222222 },
      makeResSel(row)
    );
  }

  if (focusedResidue) {
    viewer.addStyle(makeResSel(focusedResidue), {
      stick: { radius: 0.35, color: 0xffd700 },
      sphere: { radius: 0.55, color: 0xffd700 },
    });
    viewer.zoomTo(makeResSel(focusedResidue));
  } else {
    viewer.zoomTo();
  }

  viewer.render();
}

function applyRawStyles(
  viewer: any,
  data: string,
  format: "cif" | "pdb",
  selectedChainId: string | null
): void {
  viewer.clear();
  viewer.addModel(data, format);
  if (selectedChainId) {
    viewer.setStyle(
      { chain: selectedChainId, invert: true },
      { cartoon: { color: 0xcbd5e1, opacity: 0.18 } }
    );
    viewer.setStyle({ chain: selectedChainId }, { cartoon: { color: 0x8fb8d8 } });
  } else {
    viewer.setStyle({}, { cartoon: { color: 0x8fb8d8 } });
  }
  applyLigandStyles(viewer);
  viewer.zoomTo();
  viewer.render();
}

// ---------------------------------------------------------------------------
// StructureViewer
// ---------------------------------------------------------------------------

function StructureViewer({
  prediction,
  jobId,
  structureFile,
  focusedResidue,
  labelMode,
  selectedChainId,
  donors,
  donor,
  onDonorChange,
  busy,
}: {
  prediction: Prediction | null;
  jobId: string;
  structureFile: string | null;
  focusedResidue: AttentionRow | null;
  labelMode: LabelMode;
  selectedChainId: string | null;
  donors?: string[];
  donor?: string;
  onDonorChange?: (donor: string) => void;
  busy?: boolean;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<any>(null);
  const cifDataRef = useRef<string | null>(null);
  const modeRef = useRef<"annotated" | "raw" | "empty">("empty");

  // "annotated": prediction with attention painting; "raw": structure loaded
  // but not yet predicted; "empty": nothing to show.
  const mode: "annotated" | "raw" | "empty" = prediction?.annotated_structure
    ? "annotated"
    : jobId && structureFile
    ? "raw"
    : "empty";
  modeRef.current = mode;

  const labeledResidues = useMemo(
    () => (prediction ? computeLabeledResidues(prediction.attention, labelMode) : []),
    [prediction, labelMode]
  );
  const labeledResiduesRef = useRef(labeledResidues);
  const focusedResidueRef = useRef(focusedResidue);
  labeledResiduesRef.current = labeledResidues;
  focusedResidueRef.current = focusedResidue;

  useEffect(() => {
    if (mode === "empty" || !containerRef.current || !window.$3Dmol) return;
    const viewer = window.$3Dmol.createViewer(containerRef.current, { backgroundColor: "#f7f8fa" });
    viewerRef.current = viewer;
    cifDataRef.current = null;

    const url =
      mode === "annotated"
        ? `${API_BASE}/api/jobs/${prediction!.job_id}/download/attention_annotated.cif`
        : `${API_BASE}/api/jobs/${jobId}/download/${structureFile}`;
    const format: "cif" | "pdb" =
      mode === "raw" && structureFile?.toLowerCase().endsWith(".pdb") ? "pdb" : "cif";

    let cancelled = false;
    fetch(url)
      .then((res) => res.text())
      .then((data) => {
        if (cancelled) return;
        cifDataRef.current = data;
        if (mode === "annotated") {
          applyViewerStyles(
            viewer,
            data,
            prediction!,
            labeledResiduesRef.current,
            focusedResidueRef.current,
            selectedChainId
          );
        } else {
          applyRawStyles(viewer, data, format, selectedChainId);
        }
      });

    return () => {
      cancelled = true;
      viewer.clear();
      viewerRef.current = null;
      cifDataRef.current = null;
    };
  }, [mode, jobId, structureFile, prediction, selectedChainId]);

  useEffect(() => {
    if (modeRef.current !== "annotated" || !viewerRef.current || !cifDataRef.current || !prediction) return;
    applyViewerStyles(
      viewerRef.current,
      cifDataRef.current,
      prediction,
      labeledResidues,
      focusedResidue,
      selectedChainId
    );
  }, [labeledResidues, focusedResidue, selectedChainId]);

  const subtitle =
    mode === "annotated"
      ? null
      : mode === "raw"
      ? "Structure loaded — run a prediction to paint donor attention"
      : "Upload a structure to enable 3D visualization";

  // Attention is donor-specific, so the heading names the donor it was computed
  // for; "Structure Attention" alone left the map ambiguous once the donor
  // selector changed it.
  const rank =
    mode === "annotated" && prediction
      ? prediction.probabilities.findIndex((p) => p.donor === prediction.donor) + 1
      : 0;
  const isPredicted =
    mode === "annotated" && prediction
      ? prediction.predicted_donors.includes(prediction.donor)
      : false;

  return (
    <div className="viewerShell">
      <div className="viewerTop">
        <div>
          <h2>
            {mode === "annotated" && prediction ? (
              <>
                Attention for{" "}
                {donors?.length && onDonorChange ? (
                  // Attention is donor-specific, so choosing the donor belongs
                  // with the picture it changes. Switching re-runs the
                  // prediction, which is sub-second once the model is warm.
                  <select
                    className="viewerDonorSelect"
                    value={donor ?? prediction.donor}
                    onChange={(e) => onDonorChange(e.target.value)}
                    disabled={busy}
                    aria-label="Attention donor"
                  >
                    {donors.map((d) => (
                      <option key={d} value={d}>
                        {donorLabel(d)}
                      </option>
                    ))}
                  </select>
                ) : (
                  <span className="viewerDonor">{donorLabel(prediction.donor)}</span>
                )}
                {busy && <Loader2 className="spin" size={14} />}
              </>
            ) : (
              "Structure Attention"
            )}
          </h2>
          {mode === "annotated" && prediction && (
            <p className="viewerScoreLine">
              <span className={`viewerScore ${isPredicted ? "is-predicted" : ""}`}>
                p = {prediction.selected_probability.toFixed(3)}
              </span>
              {rank > 0 && (
                <span>
                  · rank {rank} of {prediction.probabilities.length}
                </span>
              )}
              {!isPredicted && <span>· below 0.5 threshold</span>}
              <span>
                · {MODEL_LABELS[prediction.model_type] ?? prediction.model_type} ·{" "}
                {foldLabel(prediction.fold)}
              </span>
            </p>
          )}
          {subtitle ? (
            <p>{subtitle}</p>
          ) : (
            <p className="attnLegend" aria-label="Attention colour scale, low (blue) to high (red)">
              Low
              <span className="attnLegendBar" aria-hidden="true" />
              High attention
            </p>
          )}
        </div>
        {mode === "annotated" && (
          <a
            className="iconLink"
            href={`${API_BASE}/api/jobs/${prediction!.job_id}/download/attention_annotated.cif`}
          >
            <Download size={16} />
            CIF
          </a>
        )}
      </div>
      <div ref={containerRef} className="viewerCanvas">
        {mode === "empty" && <span>No structure loaded yet</span>}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// LookupBar
// ---------------------------------------------------------------------------

function LookupBar({
  onResolved,
  onFailed,
  onUseSequence,
  onUploadStructure,
}: {
  onResolved: (entity: ResolvedEntity, warnings: string[]) => void;
  onFailed?: () => void;
  onUseSequence?: () => void;
  onUploadStructure?: () => void;
}) {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<LookupResult | null>(null);
  // Any lookup that yields nothing usable -- no record, a service failure, or
  // the request itself erroring -- ends in the same place: the user has to
  // supply the protein another way, so they all get one message saying how.
  const [failure, setFailure] = useState<{
    query: string;
    kind: "not_found" | "error";
    detail: string;
  } | null>(null);
  // Called after the network round-trip, by which point the callback from the
  // render that started the lookup would act on stale workspace state.
  const onFailedRef = useRef(onFailed);
  onFailedRef.current = onFailed;

  async function handleLookup() {
    const q = query.trim();
    if (!q) return;
    setLoading(true);
    setFailure(null);
    setResult(null);
    const fail = (kind: "not_found" | "error", detail: string) => {
      setFailure({ query: q, kind, detail });
      onFailedRef.current?.();
    };
    try {
      const res = await fetch(`${API_BASE}/api/protein/resolve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q }),
      });
      const data: LookupResult | null = await res.json().catch(() => null);
      if (!res.ok || !data) {
        fail("error", (data as any)?.detail ?? `HTTP ${res.status}`);
      } else if (data.status === "resolved" && data.resolved_entity) {
        setResult(data);
        onResolved(data.resolved_entity, data.warnings);
      } else if (data.status === "candidates" && data.candidates.length > 0) {
        setResult(data);
      } else {
        fail(data.status === "not_found" ? "not_found" : "error", data.warnings[0] ?? "");
      }
    } catch (err) {
      fail("error", err instanceof Error ? err.message : "");
    } finally {
      setLoading(false);
    }
  }

  function handleCandidate(entity: ResolvedEntity) {
    setResult({ ...result!, status: "resolved", resolved_entity: entity, candidates: [] });
    onResolved(entity, result?.warnings ?? []);
  }

  return (
    <div className="lookupBar">
      <label className="lookupLabel" htmlFor="protein-lookup">Find a protein</label>
      <input
        id="protein-lookup"
        className="lookupInput"
        type="text"
        placeholder="UniProt accession, NCBI accession, gene name, or amino-acid sequence"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && handleLookup()}
      />
      <button className="lookupBtn" onClick={handleLookup} disabled={loading || !query.trim()}>
        {loading ? <Loader2 className="spin" size={15} /> : <Search size={15} />}
        Lookup
      </button>

      {failure && (
        <div className="lookupFail" role="alert">
          <AlertTriangle size={16} className="lookupFailIcon" />
          <div className="lookupFailBody">
            <strong>
              {failure.kind === "not_found"
                ? `No protein record found for “${failure.query}”.`
                : `Lookup for “${failure.query}” failed.`}
            </strong>
            {failure.kind === "error" && failure.detail && (
              <div className="lookupFailDetail">{failure.detail}</div>
            )}
            <div>
              {failure.kind === "not_found"
                ? "Lookup searches UniProt and NCBI, which often do not index gene or locus IDs from genome portals such as Phytozome. "
                : "You can retry, or skip lookup. "}
              To predict this protein, paste its amino-acid sequence or upload a structure.
            </div>
            <div className="lookupFailActions">
              {onUseSequence && (
                <button type="button" onClick={onUseSequence}>
                  Paste protein sequence
                </button>
              )}
              {onUploadStructure && (
                <button type="button" onClick={onUploadStructure}>
                  <Upload size={14} />
                  Upload structure (PDB/CIF)
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {result && result.status === "resolved" && result.resolved_entity && (
        <div className="lookupResult">
          <span className="lookupBadge">{result.resolved_entity.input_type}</span>
          <strong>
            {result.resolved_entity.primary_id ?? "Sequence input"}{" "}
            {result.resolved_entity.protein_name && `— ${result.resolved_entity.protein_name}`}
          </strong>
          <div className="lookupMeta">
            {[
              result.resolved_entity.organism,
              result.resolved_entity.sequence_length
                ? `${result.resolved_entity.sequence_length} aa`
                : null,
              result.resolved_entity.structure_available
                ? `Structure: ${result.resolved_entity.structure_source}`
                : "No structure",
            ]
              .filter(Boolean)
              .join(" · ")}
          </div>
          {result.warnings.map((w, i) => (
            <div key={i} className="warn" style={{ marginTop: 6, fontSize: 12 }}>{w}</div>
          ))}
        </div>
      )}

      {result && result.status === "candidates" && result.candidates.length > 0 && (
        <div className="lookupCandidates">
          <div style={{ fontSize: 13, color: "#5f6f7d", marginBottom: 2 }}>
            Multiple matches — select one:
          </div>
          {result.candidates.map((c) => (
            <button key={c.primary_id} className="candidateBtn" onClick={() => handleCandidate(c)}>
              <span>
                <strong>{c.primary_id}</strong>
                {c.protein_name && ` — ${c.protein_name}`}
              </span>
              <span className="candidateOrg">{c.organism}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// EvidencePanel
// ---------------------------------------------------------------------------

function EvidenceLevelBadge({ level }: { level: string | null }) {
  if (!level) return null;
  const cls =
    level.toLowerCase().includes("direct")
      ? "levelDirect"
      : level.toLowerCase().includes("homolog")
      ? "levelHomolog"
      : level.toLowerCase().includes("conflict")
      ? "levelConflicting"
      : "levelComputational";
  return <span className={`levelBadge ${cls}`}>{level}</span>;
}

function EvidenceChips({
  values,
  empty = "None found",
  muted = false,
}: {
  values: string[];
  empty?: string;
  muted?: boolean;
}) {
  const cleaned = values.filter(Boolean);
  if (cleaned.length === 0) return <span className="evidenceEmptyValue">{empty}</span>;
  return (
    <span className="donorChipList">
      {cleaned.map((value) => (
        <span className={`donorChip ${muted ? "donorChipMuted" : ""}`} key={value}>{value}</span>
      ))}
    </span>
  );
}

function ClaimList({ claims, empty }: { claims: EvidenceClaim[]; empty: string }) {
  if (claims.length === 0) return <span className="evidenceEmptyValue">{empty}</span>;

  // One entry per source paper, with every substance that paper supports
  // beside it. Grouping by substance repeated the same citation under each
  // acceptor a paper tested, which buried the findings in the repetition.
  type SourceGroup = { key: string; claim: EvidenceClaim; values: string[]; quotes: string[] };
  const groups: SourceGroup[] = [];
  const index = new Map<string, SourceGroup>();
  for (const claim of claims) {
    const key = `${claim.pmid ?? claim.source_paper ?? claim.title ?? ""}|${claim.via_homolog ?? ""}`;
    let group = index.get(key);
    if (!group) {
      group = { key, claim, values: [], quotes: [] };
      index.set(key, group);
      groups.push(group);
    }
    const value = (claim.value ?? "").trim();
    if (value && !group.values.some((v) => v.toLowerCase() === value.toLowerCase())) {
      group.values.push(value);
    }
    for (const q of claim.quotes ?? []) {
      if (q && !group.quotes.includes(q)) group.quotes.push(q);
    }
    if (claim.has_full_text === true) group.claim = { ...group.claim, has_full_text: true };
  }

  return (
    <div className="claimGroupList">
      {groups.map(({ key, claim, values, quotes }) => {
        const pmidUrl = claim.pmid ? `https://pubmed.ncbi.nlm.nih.gov/${claim.pmid}/` : null;
        // A direct claim is about the query protein by definition, so only a
        // homolog claim needs to say which protein the paper studied.
        const via =
          claim.scope === "homolog" && claim.via_homolog
            ? `Evidence via homolog: ${claim.via_homolog}${claim.identity ? ` (${claim.identity}% sequence identity)` : ""}`
            : null;
        const label =
          [claim.title || claim.source_paper || null, claim.year || null]
            .filter(Boolean)
            .join(" · ") || (claim.pmid ? `PMID ${claim.pmid}` : "Source-linked report evidence");
        return (
          <div className="claimGroup" key={key}>
            <EvidenceChips values={values} />
            <div className="claimSource">
              <span className="claimSourceTitle">
                {pmidUrl ? (
                  <a className="paperLink" href={pmidUrl} target="_blank" rel="noreferrer">
                    {label}
                  </a>
                ) : (
                  <span>{label}</span>
                )}
                {via && <span className="claimVia">{via}</span>}
              </span>
              {quotes.length > 0 && (
                // Same hover affordance as the search-depth and model help
                // icons, so the passage behind a claim is one hover away
                // rather than a click and a layout shift.
                <span className="helpIcon quoteIcon" tabIndex={0} aria-label="View source excerpt">
                  <Quote size={12} />
                  <span className="helpTooltip quoteTooltip">
                    <span className="quoteTooltipHead">
                      Source excerpt
                      {claim.has_full_text === true
                        ? " · Full text"
                        : claim.has_full_text === false
                        ? " · Abstract"
                        : ""}
                    </span>
                    {quotes.map((q, qi) => (
                      <span className="quoteTooltipLine" key={qi}>
                        “{q}”
                      </span>
                    ))}
                  </span>
                </span>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function UnattributedClaims({ values }: { values?: string[] }) {
  const cleaned = (values ?? []).filter(Boolean);
  if (cleaned.length === 0) return null;
  return (
    <div className="unattributedClaims">
      <EvidenceChips values={cleaned} muted />
      <span>Extracted by the report pipeline but not source-attributed in this summary.</span>
    </div>
  );
}

function AgreementCard({
  summary,
  modelDonor,
  modelScore,
}: {
  summary: EvidenceSummary;
  modelDonor: string | null;
  modelScore: number | null;
}) {
  const directClaims = summary.direct_donor_claims ?? [];
  const homologClaims = summary.homolog_donor_claims ?? [];
  const modelLabel = modelDonor
    ? `${donorLabel(modelDonor)}${modelScore != null ? ` (${(modelScore * 100).toFixed(1)}%)` : ""}`
    : null;

  return (
    <div className="evidenceCard">
      <div className="evidenceCardHeader">
        Donor Evidence Summary
        <EvidenceLevelBadge level={summary.evidence_level} />
      </div>
      <div className="evidenceCardBody">
        {summary.legacy_attribution && (
          <p>This saved report predates protein-attribution checks. Its evidence labels may be incorrect; refresh the report to apply the current checks.</p>
        )}
        <div className="evidenceCardRow">
          <span className="evidenceCardLabel">Glydentify top prediction</span>
          <span className="evidenceCardValue">
            {modelLabel ? <EvidenceChips values={[modelLabel]} empty="—" /> : "—"}
          </span>
        </div>
        <div className="evidenceCardRow evidenceCardRowStacked">
          <span className="evidenceCardLabel">Direct literature evidence</span>
          <span className="evidenceCardValue evidenceCardValueStacked">
            <ClaimList claims={directClaims} empty="No source-backed direct donor evidence found" />
            <UnattributedClaims values={summary.unattributed_direct_donors} />
          </span>
        </div>
        <div className="evidenceCardRow evidenceCardRowStacked">
          <span className="evidenceCardLabel">Homolog literature evidence</span>
          <span className="evidenceCardValue evidenceCardValueStacked">
            <ClaimList claims={homologClaims} empty={homologEvidenceEmpty(summary.homolog_literature, "donor")} />
            <UnattributedClaims values={summary.unattributed_homolog_donors} />
          </span>
        </div>
      </div>
    </div>
  );
}

function AcceptorCard({ summary }: { summary: EvidenceSummary }) {
  const directClaims = summary.direct_acceptor_claims ?? [];
  const homologClaims = summary.homolog_acceptor_claims ?? [];
  const inferredAcceptors = summary.inferred_acceptor_chips?.length
    ? summary.inferred_acceptor_chips
    : summary.inferred_acceptors ?? [];
  const hasAny =
    directClaims.length > 0 ||
    homologClaims.length > 0 ||
    inferredAcceptors.length > 0 ||
    Boolean(summary.unattributed_direct_acceptors?.length) ||
    Boolean(summary.unattributed_homolog_acceptors?.length);

  return (
    <div className="evidenceCard">
      <div className="evidenceCardHeader">
        Acceptor / Substrate Evidence
        <EvidenceLevelBadge level={summary.acceptor_evidence_level ?? null} />
      </div>
      <div className="evidenceCardBody">
        <div className="evidenceCardRow evidenceCardRowStacked">
          <span className="evidenceCardLabel">Direct literature evidence</span>
          <span className="evidenceCardValue evidenceCardValueStacked">
            <ClaimList claims={directClaims} empty="No source-backed direct acceptor/substrate evidence found" />
            <UnattributedClaims values={summary.unattributed_direct_acceptors} />
          </span>
        </div>
        <div className="evidenceCardRow evidenceCardRowStacked">
          <span className="evidenceCardLabel">Homolog literature evidence</span>
          <span className="evidenceCardValue evidenceCardValueStacked">
            <ClaimList claims={homologClaims} empty={homologEvidenceEmpty(summary.homolog_literature, "acceptor")} />
            <UnattributedClaims values={summary.unattributed_homolog_acceptors} />
          </span>
        </div>
        {inferredAcceptors.length > 0 && (
        <div className="evidenceCardRow evidenceCardRowStacked">
          <span className="evidenceCardLabel">Inferred from context</span>
          <span className="evidenceCardValue evidenceCardValueStacked">
            <EvidenceChips values={inferredAcceptors} empty={hasAny ? "None" : "No acceptor/substrate evidence found"} muted />
            {summary.acceptor_basis && inferredAcceptors.length > 0 && (
              <span className="acceptorBasis">{summary.acceptor_basis}</span>
            )}
          </span>
        </div>
        )}
      </div>
    </div>
  );
}

function CAZyCard({ summary, modelFold }: { summary: EvidenceSummary; modelFold?: string | null }) {
  const conf = summary.family_confidence?.toLowerCase();
  const confCls = conf === "high" ? "levelDirect" : conf === "medium" ? "levelHomolog" : "levelComputational";
  const rawFold = summary.display_fold ?? summary.predicted_fold;
  const fold = rawFold ? foldLabel(rawFold) : null;
  // GT-A and GT-B are separate models. If the protein classifies as another
  // fold than the model that made the prediction, the donor comparison below
  // rests on the wrong model, so say so before any evidence is read.
  const usedFold = modelFold ? foldLabel(modelFold) : null;
  const foldMismatch = Boolean(fold && usedFold && /^GT-[A-Z]$/.test(fold) && fold !== usedFold);
  const foldSource =
    summary.fold_source === "foldseek"
      ? "Foldseek 3D alignment"
      : summary.fold_source === "family_mapping"
      ? "Family-to-fold mapping"
      : null;
  return (
    <div className="evidenceCard">
      <div className="evidenceCardHeader">CAZy / Fold Classification</div>
      <div className="evidenceCardBody">
        {foldMismatch && (
          <div className="auditWarning">
            This protein classifies as {fold}, but the prediction used the {usedFold} model.
            Consider predicting again with the {fold} model.
          </div>
        )}
        <div className="evidenceCardRow">
          <span className="evidenceCardLabel">CAZy family</span>
          <span className="evidenceCardValue">{summary.cazy_family ?? "—"}</span>
        </div>
        <div className="evidenceCardRow">
          <span className="evidenceCardLabel">Fold</span>
          <span className="evidenceCardValue">
            {fold ?? "—"}
            {foldSource && <span className="foldSource">{foldSource}</span>}
          </span>
        </div>
        {summary.family_confidence && (
          <div className="evidenceCardRow">
            <span className="evidenceCardLabel">Confidence</span>
            <span className={`levelBadge ${confCls}`}>{summary.family_confidence}</span>
          </div>
        )}
      </div>
    </div>
  );
}

function homologRecordUrl(id: string): string | null {
  if (/^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$/.test(id)) {
    return `https://www.uniprot.org/uniprotkb/${encodeURIComponent(id)}/entry`;
  }
  if (/^([A-Z]{2}_\d+|[A-Z]{3}\d{5,})(\.\d+)?$/.test(id)) {
    return `https://www.ncbi.nlm.nih.gov/protein/${encodeURIComponent(id)}`;
  }
  return null;
}

function homologAnnotation(hit: HomologHit): string {
  // The legacy "function" field contains database names/titles, not curated
  // experimental functions. Remove only a redundant organism suffix.
  let annotation = hit.function?.trim() ?? "";
  const organismSuffix = hit.organism ? ` [${hit.organism}]` : null;
  if (organismSuffix && annotation.endsWith(organismSuffix)) {
    annotation = annotation.slice(0, -organismSuffix.length).trim();
  }
  // Genome-annotation records often carry only a gene-model identifier
  // ("BJ4_G0038660.mRNA.1.CDS.1") or the CAZy family; neither describes the
  // protein, so show nothing rather than an identifier that reads like one.
  const identifierOnly = /^\S+$/.test(annotation) && /\d/.test(annotation) && /[._]/.test(annotation);
  const familyOnly = /^(GT|GH|PL|CE|AA|CBM)\d+$/i.test(annotation);
  return annotation && !identifierOnly && !familyOnly ? annotation : "—";
}

const HOMOLOGS_SHOWN = 5;

function HomologTable({ hits }: { hits: HomologHit[] }) {
  const coverageOf = (h: HomologHit) => h.query_cover ?? h.coverage;
  // SwissProt hits carry no coverage; a column of dashes says nothing.
  const showCoverage = hits.some((h) => coverageOf(h) != null);
  return (
      <div className="evidenceCardBody homologsTableWrap">
        <table className="homologsTable">
          <thead>
            <tr>
              <th>ID</th>
              <th>Organism</th>
              <th>Sequence identity</th>
              {showCoverage && <th>Query coverage</th>}
              <th>Database annotation</th>
            </tr>
          </thead>
          <tbody>
            {hits.map((h) => {
              const recordUrl = homologRecordUrl(h.id);
              const coverage = coverageOf(h);
              return (
                <tr key={h.id}>
                  <td>
                    {recordUrl ? (
                      <a className="paperLink" href={recordUrl} target="_blank" rel="noreferrer">
                        {h.id}
                      </a>
                    ) : h.id}
                  </td>
                  <td>{h.organism ?? "—"}</td>
                  <td>{h.identity}%</td>
                  {showCoverage && <td>{coverage != null ? `${coverage}%` : "—"}</td>}
                  <td className="homologAnnotation" title={h.function}>
                    {homologAnnotation(h)}
                    {h.ec_number && h.ec_number !== "N/A" && (
                      <span className="foldSource">EC {h.ec_number}</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
  );
}

function HomologsCard({
  tierA,
  tierB,
  scope,
}: {
  tierA: HomologHit[];
  tierB: HomologHit[];
  scope?: SearchScope | null;
}) {
  const [showAllClose, setShowAllClose] = useState(false);
  const [showDistant, setShowDistant] = useState(false);
  const h = scope?.homology;
  if ((!tierA || tierA.length === 0) && (!tierB || tierB.length === 0)) return null;

  const minId = h?.tier_a_min_identity ?? 40;
  const closeTotal = Math.max(tierA?.length ?? 0, h?.tier_a_count ?? 0);
  const closeShown = showAllClose ? tierA : tierA.slice(0, HOMOLOGS_SHOWN);
  // Say what was searched, so an absent homolog is not mistaken for evidence
  // that none exists.
  const breadth = h
    ? `Searched CAZy (DIAMOND, top ${h.cazy_max_target_seqs ?? "?"}, e-value ≤ ${h.cazy_evalue ?? "?"}) ` +
      `and SwissProt (BLASTp, top ${h.swissprot_max_target_seqs ?? "?"}); ` +
      `${h.cazy_hits_returned ?? 0} and ${h.swissprot_hits_returned ?? 0} hits returned` +
      (h.cazy_hits_kept ? `; ${h.cazy_hits_kept} distinct CAZy proteins are kept` : "") +
      `. No coverage filter is applied.`
    : null;
  const sameProtein = h?.same_protein_excluded?.length ?? 0;
  const copiesMerged = h?.strain_copies_collapsed ?? 0;

  return (
    <div className="evidenceCard">
      <div className="evidenceCardHeader">
        Close homologs (≥{minId}% identity{closeTotal ? ` · ${closeTotal}` : ""})
      </div>
      {tierA?.length > 0 && <HomologTable hits={closeShown} />}
      {(tierA.length > HOMOLOGS_SHOWN || tierB?.length > 0) && (
        <div className="evidenceCardBody homologToggles">
          {tierA.length > HOMOLOGS_SHOWN && (
            <button type="button" className="tierToggle" onClick={() => setShowAllClose((v) => !v)}>
              {showAllClose ? `Show top ${HOMOLOGS_SHOWN}` : `Show all ${tierA.length} close homologs`}
            </button>
          )}
          {tierB?.length > 0 && (
            <button type="button" className="tierToggle" onClick={() => setShowDistant((v) => !v)}>
              {showDistant ? "Hide" : "Show"} distant homologs ({tierB.length}, &lt;{minId}% identity)
            </button>
          )}
        </div>
      )}
      {showDistant && tierB?.length > 0 && <HomologTable hits={tierB} />}
      {(breadth || h?.identical_excluded?.length || sameProtein > 0) && (
        <details className="evidenceCardBody searchScopeNote">
          <summary>Homolog search details</summary>
          {breadth}
          {h?.identical_excluded?.length ? (
            <>
              {" "}
              Excluded as 100% identical to the query: {h.identical_excluded.join(", ")}.
            </>
          ) : null}
          {sameProtein > 0 && (
            <>
              {" "}
              {sameProtein} near-identical {sameProtein === 1 ? "copy" : "copies"} of the query from
              other strains of the same species (≥{h?.same_protein_min_identity ?? 95}% identity) are
              the same protein, not homologs, and were set aside.
            </>
          )}
          {copiesMerged > 0 && (
            <>
              {" "}
              {copiesMerged} strain {copiesMerged === 1 ? "copy" : "copies"} of listed homologs
              {copiesMerged === 1 ? " is" : " are"} shown once, under one representative.
            </>
          )}
        </details>
      )}
    </div>
  );
}

function PaperCard({ paper, via }: { paper: PaperRef; via?: string }) {
  const pmidUrl = paper.pmid ? `https://pubmed.ncbi.nlm.nih.gov/${paper.pmid}/` : null;
  return (
    <div className="paperCard">
      <div className="paperTitle">
        {pmidUrl ? (
          <a className="paperLink" href={pmidUrl} target="_blank" rel="noreferrer">
            {paper.title || "Untitled"}
          </a>
        ) : (
          paper.title || "Untitled"
        )}
      </div>
      <div className="paperMeta">
        {/* Rendered as a citation: Authors. Journal. Year. with the identifiers
            after it. Journal is italicised as in a reference list. */}
        {paper.authors && <span>{paper.authors.replace(/\.$/, "")}. </span>}
        {paper.journal && <em>{paper.journal.replace(/\.$/, "")}</em>}
        {paper.journal && paper.year && ". "}
        {paper.year && <span>{paper.year}. </span>}
        {via && <span className="paperVia">Evidence via homolog: {via}. </span>}
      </div>
      <div className="paperIds">
        {paper.pmid && (
          <a href={`https://pubmed.ncbi.nlm.nih.gov/${paper.pmid}/`} target="_blank" rel="noreferrer">
            PMID {paper.pmid}
          </a>
        )}
        {paper.doi && (
          <a href={`https://doi.org/${paper.doi}`} target="_blank" rel="noreferrer">
            doi:{paper.doi}
          </a>
        )}
      </div>
    </div>
  );
}

// "3 of 12" when more were considered than are shown, so the display cap is
// visible rather than implied.
function paperCount(shown: number, total?: number | null): string {
  return total != null && total > shown ? `${shown} of ${total}` : `${shown}`;
}

function LiteratureCard({ summary }: { summary: EvidenceSummary }) {
  const hasDirect = summary.direct_papers.length > 0;
  const hasHomolog = summary.homolog_papers.length > 0;
  if (!hasDirect && !hasHomolog) return null;
  return (
    <div className="evidenceCard">
      <div className="evidenceCardHeader">Literature Evidence</div>
      <div className="evidenceCardBody">
        {hasDirect && (
          <>
            <div style={{ fontSize: 12, fontWeight: 700, color: "#166534", marginBottom: 6 }}>
              Direct ({paperCount(summary.direct_papers.length, summary.direct_papers_total)})
            </div>
            {summary.direct_papers.map((p) => (
              <PaperCard key={p.pmid} paper={p} />
            ))}
          </>
        )}
        {hasHomolog && (
          <>
            <div
              style={{
                fontSize: 12,
                fontWeight: 700,
                color: "#854d0e",
                marginTop: hasDirect ? 10 : 0,
                marginBottom: 6,
              }}
            >
              Homolog-based ({paperCount(summary.homolog_papers.length, summary.homolog_papers_total)})
            </div>
            {(summary.homolog_papers as HomologPaperRef[]).map((p) => (
              <PaperCard
                key={p.pmid}
                paper={p}
                via={
                  p.via_homolog
                    ? `${p.via_homolog}${p.identity ? ` (${p.identity}% sequence identity)` : ""}`
                    : undefined
                }
              />
            ))}
          </>
        )}
      </div>
    </div>
  );
}

function SequenceAuditCard({
  audit,
  verificationId,
}: {
  audit: SequenceAudit;
  verificationId: string;
}) {
  const cls =
    audit.classification === "direct"
      ? "levelDirect"
      : audit.classification === "homolog"
      ? "levelHomolog"
      : "levelComputational";
  const label =
    audit.classification === "direct"
      ? "Direct sequence match"
      : audit.classification === "homolog"
      ? "Homolog match"
      : "No reliable match";

  const alignUrl =
    audit.alignment_file && verificationId
      ? `${API_BASE}/api/evidence/${verificationId}/download/sequence_alignment.txt`
      : null;
  const checkText =
    audit.classification === "direct"
      ? "The input sequence maps directly to a known protein entry, so literature evidence can be interpreted as target-level evidence when the cited protein matches."
      : audit.classification === "homolog"
      ? "The input sequence maps to a homolog rather than an exact protein entry, so evidence should be interpreted as homolog-based unless a direct source is shown."
      : "No strong SwissProt match was found for the input sequence, so literature context may be limited.";

  return (
    <div className="evidenceCard">
      <div className="evidenceCardHeader">
        Input Sequence Check
        <span className={`levelBadge ${cls}`}>{label}</span>
      </div>
      <div className="evidenceCardBody">
        <div className={audit.classification === "direct" ? "auditNote" : "auditWarning"}>{checkText}</div>
        <div className="sequenceCheckGrid">
          {audit.identity != null && (
            <span><strong>{audit.identity}%</strong> identity</span>
          )}
          {audit.query_coverage != null && (
            <span><strong>{audit.query_coverage}%</strong> query coverage</span>
          )}
          {audit.subject_coverage != null && (
            <span><strong>{audit.subject_coverage}%</strong> subject coverage</span>
          )}
        </div>
        {alignUrl && (
          <div className="evidenceCardRow">
            <span className="evidenceCardLabel">Alignment</span>
            <a className="artifactLink" href={alignUrl} download="sequence_alignment.txt">
              <Download size={12} />
              sequence_alignment.txt
            </a>
          </div>
        )}
      </div>
    </div>
  );
}

function homologEvidenceEmpty(h: HomologLiteratureScope | null | undefined, kind: string): string {
  if (h && (h.disabled || !h.searched?.length)) return "Homolog literature not searched";
  return `No supporting ${kind} evidence found${h ? " in the searched homologs" : ""}`;
}

function homologSearchNote(h?: HomologLiteratureScope | null): string | null {
  if (!h) return null;
  if (h.disabled) return "Homolog literature search was turned off for this run.";

  const searched = h.searched?.length ?? 0;
  const available = h.tier_a_available ?? 0;
  const skipped = h.skipped_below_identity ?? 0;

  if (searched === 0 && skipped > 0) {
    const best = h.best_skipped_identity ?? 0;
    return (
      `Homolog literature was not searched: none met the ${h.min_identity}% sequence identity requirement ` +
      `for this search (closest: ${best.toFixed(1)}%).`
    );
  }
  if (searched === 0 && (h.skipped_no_gene_name ?? 0) > 0) {
    return "Homolog literature was not searched: none of the close homologs has a gene name to search by.";
  }
  if (searched === 0 && available === 0) {
    return "No close homologs were available for a literature search.";
  }
  if (searched === 0) {
    return "Homolog literature was not searched in this run.";
  }

  const nameless = h.skipped_no_gene_name ?? 0;
  const unsearched = Math.max(0, available - searched - skipped - nameless);
  let note = `Literature was searched for ${searched} of ${available} close homolog${available === 1 ? "" : "s"}, by gene name and species`;
  note += h.order === "curated_first" ? " (Swiss-Prot or EC-annotated proteins first)." : ".";
  if (nameless > 0) {
    note += ` ${nameless} ${nameless === 1 ? "has" : "have"} no gene name to search by.`;
  }
  if (h.stopped_candidate_budget) {
    note += " The limit on retrieved papers was reached.";
  } else if (h.stopped_at_limit && unsearched > 0) {
    note += ` This run reached the ${h.mode ?? "selected"} search limit of ${h.homolog_max} homologs.`;
  }
  return note;
}

function LiteratureSearchNotes({ summary }: { summary: EvidenceSummary }) {
  const unresolved = summary.unresolved_extractions_count ?? 0;
  const searchNote = homologSearchNote(summary.homolog_literature);
  if (!unresolved && !searchNote) return null;
  return (
    <aside className="literatureSearchNotes" aria-label="Literature search notes">
      {unresolved > 0 && (
        <p>
          {unresolved} additional {unresolved === 1 ? "paper was" : "papers were"} excluded
          because the findings could not be confidently linked to the target protein or a verified homolog.
          Details are retained in the downloadable report.
        </p>
      )}
      {searchNote && <p>{searchNote}</p>}
    </aside>
  );
}

function InputTrustBanner({
  ts,
  loading,
  fold,
}: {
  ts: TrainingSimilarity | null;
  loading: boolean;
  fold: string;
}) {
  if (loading) {
    return <span className="trustBanner trustBanner--info">Checking similarity to training data…</span>;
  }
  if (!ts) return null;
  if (!ts.available) {
    return (
      <span className="trustBanner trustBanner--info">
        Training-set similarity unavailable{ts.reason ? `: ${ts.reason}` : ""}
      </span>
    );
  }
  // Deliberately not a gate. A prediction is still produced for anything; this
  // says how much of it rests on relatives the model actually saw in training.
  const detected = ts.detected !== false && typeof ts.max_identity === "number";
  const pct = detected ? (ts.max_identity as number) : 0;
  const foldName = foldLabel(fold);
  if (!detected) {
    // Rare and consequential (possibly not a GT, or the wrong fold), so this
    // one keeps its full explanation.
    const other = ts.other_fold_best;
    const caution = other?.max_identity
      ? `Nothing from the ${foldName} training set aligned. The closest training match overall is ${other.closest?.accession ?? "another sequence"} at ${other.max_identity}% identity in the ${foldLabel(other.fold)} set, a different model. Consider whether ${foldLabel(other.fold)} is the right fold.`
      : `Nothing aligned above the search threshold (MMseqs2 -s ${ts.search?.sensitivity ?? "5.7"}, E ≤ ${ts.search?.evalue ?? 0.001}). This sequence looks out of distribution and may not be a glycosyltransferase; the prediction has no support in the training set.`;
    return (
      <span className="trustBanner trustBanner--warn">
        <strong>No similarity detected to the {foldName} training set</strong>
        <span className="trustBannerNote">{caution}</span>
      </span>
    );
  }
  const tone = pct >= 70 ? "ok" : "notice";
  const closest = ts.closest?.accession
    ? `closest ${ts.closest.accession}${ts.closest.donor && ts.closest.donor !== "NA" ? `, ${donorLabel(ts.closest.donor)}` : ""}`
    : null;
  const note =
    pct < 40
      ? "remote relative; treat the prediction as an extrapolation"
      : pct >= 95
      ? "near-identical sequence in training; closer to recall than generalisation"
      : null;
  return (
    <span className={`trustBanner trustBanner--${tone}`}>
      <strong>
        {pct.toFixed(1)}% max identity to the {foldName} training set
      </strong>
      {[closest, note].filter(Boolean).length > 0 && (
        <span className="trustBannerNote">{[closest, note].filter(Boolean).join(" · ")}</span>
      )}
    </span>
  );
}


function stepLabel(step: string | null): string {
  if (!step) return "Starting…";
  const map: Record<string, string> = {
    starting: "Starting…",
    normalization: "Normalizing input…",
    taxonomy: "Classifying family…",
    homology: "Finding homologs…",
    literature_retrieval: "Retrieving literature…",
    literature_triage: "Triaging evidence…",
    cluster_analysis: "Analyzing genomic context…",
    report: "Generating report…",
    done: "Complete",
    error: "Error",
  };
  return map[step] ?? step;
}

function VerificationKey({ id }: { id: string }) {
  const [copied, setCopied] = useState(false);
  // Results persist on disk under this id and resolve even if the cache index
  // is lost, so the link is safe to hand out as something to come back to.
  const link = `${window.location.origin}${window.location.pathname}?evidence=${id}`;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(link);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable (non-secure origin); the address bar has the link */
    }
  };
  return (
    <button type="button" onClick={copy} className="verificationKeyCopy" title={`Report key ${id}`}>
      {copied ? "Copied" : "Copy link"}
    </button>
  );
}
function ReportNote({
  generatedAt,
  downloads = [],
}: {
  generatedAt?: string | null;
  downloads?: [string, string][];
}) {
  return (
    <div className="provenanceNote">
      {generatedAt && (
        <span>Generated {generatedAt.slice(0, 16).replace("T", " ")} UTC</span>
      )}
      {downloads.length > 0 && (
        <span className="reportNoteDownloads">
          {downloads.map(([name, url]) => (
            <a key={name} className="textLinkBtn" href={`${API_BASE}${url}`} download={name}>
              <Download size={12} aria-hidden="true" />
              {name.endsWith(".html") ? "HTML report" : name.endsWith(".md") ? "Markdown report" : "PDF report"}
            </a>
          ))}
        </span>
      )}
      <span className="provenanceDisclaimer">
        Automatically assembled evidence may be incomplete or outdated. Check the cited sources.
      </span>
    </div>
  );
}
function ordinal(n: number): string {
  const rem100 = n % 100;
  if (rem100 >= 11 && rem100 <= 13) return `${n}th`;
  switch (n % 10) {
    case 1:
      return `${n}st`;
    case 2:
      return `${n}nd`;
    case 3:
      return `${n}rd`;
    default:
      return `${n}th`;
  }
}

function EvidencePanel({
  onRestoreJob,
  onRestoreInputs,
  jobId,
  query,
  resolvedEntity,
  prediction,
}: {
  jobId: string | null;
  query: string;
  resolvedEntity: ResolvedEntity | null;
  prediction: Prediction | null;
  onRestoreJob?: (jobId: string) => void;
  onRestoreInputs?: (inputs: { primaryId: string | null; sequence: string | null }) => void;
}) {
  const [evidenceState, setEvidenceState] = useState<EvidenceState | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [error, setError] = useState("");
  const [literatureMode, setLiteratureMode] = useState<LiteratureSearchMode>("fast");
  const [keyInput, setKeyInput] = useState("");
  const [showKeyInput, setShowKeyInput] = useState(false);
  const [retrieving, setRetrieving] = useState(false);

  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // The depth selector describes the report on screen. A report opened from a
  // link or key keeps the depth it was run at; otherwise Re-run would silently
  // repeat a Deep search as Fast.
  const showEvidence = useCallback((data: EvidenceState) => {
    setEvidenceState(data);
    const mode = data.provenance?.literature_search_mode ?? data.summary?.search_scope?.literature_mode;
    if (mode === "fast" || mode === "balanced" || mode === "deep") setLiteratureMode(mode);
  }, []);

  const stopPolling = () => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  useEffect(() => () => stopPolling(), []);

  const poll = useCallback((vid: string) => {
    stopPolling();
    pollRef.current = setInterval(async () => {
      try {
        const res = await fetch(`${API_BASE}/api/evidence/${vid}`);
        if (!res.ok) return;
        const data: EvidenceState = await res.json();
        showEvidence(data);
        if (data.status === "complete" || data.status === "error") {
          stopPolling();
          setVerifying(false);
        }
      } catch {
        // network hiccup — keep polling
      }
    }, 3000);
  }, [showEvidence]);

  async function startVerification(forceRefresh = false) {
    setVerifying(true);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/api/evidence/verify`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_id: jobId,
          query,
          resolved_entity: resolvedEntity,
          prediction: prediction
            ? {
                probabilities: prediction.probabilities,
                donor: prediction.donor,
                selected_probability: prediction.selected_probability,
              }
            : null,
          force_refresh: forceRefresh,
          literature_search_mode: literatureMode,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? "Verification failed");

      const vid: string = data.verification_id;
      // Immediately fetch status to show initial state
      const statusRes = await fetch(`${API_BASE}/api/evidence/${vid}`);
      const statusData: EvidenceState = await statusRes.json();
      showEvidence(statusData);

      if (statusData.status !== "complete" && statusData.status !== "error") {
        poll(vid);
      } else {
        setVerifying(false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Verification failed");
      setVerifying(false);
    }
  }

  // Load a previous verification by its key. Results live on disk under the key
  // and resolve even if the cache index is gone, so an old key stays usable.
  async function retrieveByKey(rawKey: string) {
    let key = rawKey.trim();
    try {
      key = new URL(key).searchParams.get("evidence") ?? key;
    } catch {
      /* not a URL: a bare key */
    }
    if (!key) return;
    setRetrieving(true);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/api/evidence/${encodeURIComponent(key)}`);
      if (res.status === 404) {
        setError(`No verification found for key ${key}`);
        return;
      }
      if (!res.ok) {
        setError(`Could not retrieve ${key} (HTTP ${res.status})`);
        return;
      }
      const data: EvidenceState = await res.json();
      showEvidence(data);
      // A report on its own leaves the sequence and structure panes empty.
      // Prefer the originating prediction job, which restores the exact
      // structure and attention. Failing that -- older verifications did not
      // record one -- fall back to the accession and sequence the report itself
      // carries, which every verification has.
      if (data.job_id && onRestoreJob) {
        onRestoreJob(data.job_id);
      } else if (onRestoreInputs && data.summary) {
        onRestoreInputs({
          primaryId: data.summary.primary_id ?? data.summary.input_query ?? null,
          sequence: data.summary.canonical_sequence ?? null,
        });
      }
      setShowKeyInput(false);
      setKeyInput("");
      // A retrieved job may still be queued or running; keep watching it.
      if (data.status !== "complete" && data.status !== "error") {
        poll(data.verification_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Retrieval failed");
    } finally {
      setRetrieving(false);
    }
  }

  // Keep the active verification in the URL so a key is a link that can be
  // bookmarked or sent to someone, and so a reload does not lose the result.
  // Captured during render, before any effect runs. Reading this inside an
  // effect is unsafe: the URL-sync effect below is declared first and therefore
  // runs first, and with no verification loaded yet it would strip ?evidence
  // from the URL before the key could be read.
  const bootstrappedRef = useRef(false);
  const initialKeyRef = useRef<string | null>(
    typeof window === "undefined"
      ? null
      : new URL(window.location.href).searchParams.get("evidence"),
  );

  // Load the verification named in the URL, once.
  useEffect(() => {
    if (bootstrappedRef.current) return;
    bootstrappedRef.current = true;
    const key = initialKeyRef.current;
    if (key) retrieveByKey(key);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Keep the URL in step with the active verification, but never before the
  // bootstrap above has had its chance to consume the incoming key.
  const hadVerificationRef = useRef(false);
  useEffect(() => {
    if (!bootstrappedRef.current) return;
    const id = evidenceState?.verification_id;
    const url = new URL(window.location.href);
    if (id) {
      hadVerificationRef.current = true;
      if (url.searchParams.get("evidence") === id) return;
      url.searchParams.set("evidence", id);
    } else {
      // Absence of a verification is not enough to clear the URL: retrieval is
      // async, so state is briefly null while the key in the URL is still being
      // fetched. Only drop the parameter once a verification has actually been
      // held and then cleared.
      if (!hadVerificationRef.current) return;
      if (!url.searchParams.has("evidence")) return;
      url.searchParams.delete("evidence");
    }
    window.history.replaceState({}, "", url.toString());
  }, [evidenceState?.verification_id]);

  const vid = evidenceState?.verification_id;
  const status = evidenceState?.status;
  const evidenceBusy = verifying || status === "running" || status === "queued";
  const summary = evidenceState?.summary ?? null;
  const artifacts = evidenceState?.artifacts ?? {};
  const isReportFile = (name: string) => /\.(html|md|pdf)$/i.test(name);
  const reportFiles = Object.entries(artifacts).filter(([name]) => isReportFile(name));
  const supportingFiles = Object.entries(artifacts).filter(([name]) => !isReportFile(name));

  function TrainingSimilarityCard({ ts }: { ts: TrainingSimilarity }) {
    if (!ts?.available) return null;
    // null max_identity means nothing aligned above the search threshold, which
    // is not the same as a measured 0%.
    const detected = ts.detected !== false && typeof ts.max_identity === "number";
    const pct = detected ? (ts.max_identity as number) : null;
    const badgeCls = !detected
      ? "levelComputational"
      : pct! >= 95
      ? "levelComputational"
      : pct! >= 70
      ? "levelDirect"
      : pct! >= 40
      ? "levelHomolog"
      : "levelComputational";
    const closest = ts.closest;
    return (
      <div className="evidenceCard">
        <div className="evidenceCardHeader">Similarity to Training Data</div>
        <div className="evidenceCardBody">
          <div className="evidenceCardRow">
            <span className="evidenceCardLabel">
              Max identity{ts.fold ? ` (${foldLabel(ts.fold)})` : ""}
            </span>
            <span className="evidenceCardValue">
              <span className={`levelBadge ${badgeCls}`}>
                {detected ? `${pct!.toFixed(1)}% · ${ts.band}` : "none detected"}
              </span>
              {!detected && ts.search ? (
                <span className="foldSource">
                  no alignment at MMseqs2 -s {ts.search.sensitivity}, E ≤ {ts.search.evalue}
                </span>
              ) : null}
            </span>
          </div>
          {closest && (
            <div className="evidenceCardRow">
              <span className="evidenceCardLabel">Closest training sequence</span>
              <span className="evidenceCardValue">
                {closest.accession}
                {closest.donor && closest.donor !== "NA" ? (
                  <span className="foldSource">labelled {donorLabel(closest.donor)}</span>
                ) : null}
                {typeof closest.query_coverage === "number" ? (
                  <span className="foldSource">{closest.query_coverage}% query coverage</span>
                ) : null}
              </span>
            </div>
          )}
          {!detected && ts.other_fold_best?.max_identity ? (
            <div className="evidenceCardRow">
              <span className="evidenceCardLabel">Closest in the other fold</span>
              <span className="evidenceCardValue">
                {ts.other_fold_best.closest?.accession}
                <span className="foldSource">
                  {ts.other_fold_best.max_identity}% identity ·{" "}
                  {foldLabel(ts.other_fold_best.fold)} set, a different model
                </span>
              </span>
            </div>
          ) : null}
          <div className="evidenceCardRow evidenceCardRowStacked">
            <span className="evidenceCardLabel">Interpretation</span>
            <span className="evidenceCardValue evidenceCardValueStacked">
              {ts.interpretation}
            </span>
          </div>
        </div>
      </div>
    );
  }

  const modelDonor = prediction?.probabilities?.[0]?.donor ?? summary?.predicted_donor ?? null;
  const modelScore = prediction?.probabilities?.[0]?.probability ?? summary?.predicted_donor_score ?? null;

  return (
    <div className="evidencePanel">
      <div className="evidencePanelHeader">
        <h2>Evidence Verification</h2>
        <div className="evidenceHeaderControls">
          <label className="literatureModeControl">
            <span className="searchDepthLabel">
              Search depth
              <span className="helpIcon" tabIndex={0} aria-label="Search depth details">
                <HelpCircle size={13} />
                <span className="helpTooltip">
                  Fast: up to 10 candidates, 1 homolog search, selective full text, up to 2 extracted papers.
                  Balanced: up to 20 candidates, 2 homolog searches, metadata enrichment, selective full text, up to 4 extracted papers.
                  Deep: up to 50 candidates, 5 homolog searches, distant-homolog sweeps, full text, up to 8 extracted papers.
                </span>
              </span>
            </span>
            <select
              value={literatureMode}
              onChange={(event) => setLiteratureMode(event.target.value as LiteratureSearchMode)}
              disabled={evidenceBusy}
            >
              <option value="fast">Fast</option>
              <option value="balanced">Balanced</option>
              <option value="deep">Deep</option>
            </select>
          </label>
          {status === "complete" && (
            <button
              className="evidenceRefreshBtn"
              onClick={() => startVerification(true)}
              disabled={verifying}
              title="Run the evidence search again at the selected depth"
            >
              <RefreshCw size={13} />
              Re-run
            </button>
          )}
          {status === "error" && (
            <button
              className="evidenceRefreshBtn"
              onClick={() => { setEvidenceState(null); startVerification(true); }}
              disabled={verifying}
            >
              <RefreshCw size={13} />
              Retry
            </button>
          )}
          {showKeyInput ? (
            <span className="retrieveKeyBox">
              <input
                type="text"
                value={keyInput}
                placeholder="Paste a report link or key"
                aria-label="Report link or key"
                autoFocus
                onChange={(e) => setKeyInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") retrieveByKey(keyInput);
                  if (e.key === "Escape") setShowKeyInput(false);
                }}
              />
              <button
                className="evidenceRefreshBtn"
                onClick={() => retrieveByKey(keyInput)}
                disabled={retrieving || !keyInput.trim()}
              >
                {retrieving ? <Loader2 className="spin" size={13} /> : "Retrieve"}
              </button>
              <button
                className="evidenceRefreshBtn"
                onClick={() => setShowKeyInput(false)}
              >
                Cancel
              </button>
            </span>
          ) : (
            <button
              type="button"
              className="textLinkBtn"
              onClick={() => setShowKeyInput(true)}
              title="Open a previous report from its link or key"
            >
              Open saved report
            </button>
          )}
          {!evidenceState && (
            <button
              className="evidenceVerifyBtn"
              onClick={() => startVerification(false)}
              disabled={evidenceBusy || (!query && !resolvedEntity)}
            >
              {verifying ? <Loader2 className="spin" size={15} /> : <Search size={15} />}
              Verify Evidence
            </button>
          )}
        </div>
      </div>

      <div className="evidencePanelBody">
        {error && <div className="error">{error}</div>}

        {evidenceState && (
          <div className="evidenceStatus">
            <span
              className={`evidenceStatusDot ${
                status === "complete"
                  ? "complete"
                  : status === "error"
                  ? "error"
                  : "running"
              }`}
            />
            {status === "complete" && (
              <span>
                Complete
                {evidenceState.reused && " · "}
                {evidenceState.reused && (
                  <span className="cacheNote">
                    Reused cached result
                  </span>
                )}
              </span>
            )}
            {evidenceState.verification_id && (
              <VerificationKey id={evidenceState.verification_id} />
            )}
            {status === "queued" && (
              <span>
                Queued
                {evidenceState.queue_position
                  ? ` · ${ordinal(evidenceState.queue_position)} in line`
                  : ""}
                <span className="cacheNote">
                  {" "}
                  · runs {evidenceState.max_concurrent_runs ?? 1} at a time
                </span>
              </span>
            )}
            {status === "running" && (
              <span>{stepLabel(evidenceState.current_step)}</span>
            )}
            {status === "error" && (
              <span style={{ color: "#ef4444" }}>
                Error{evidenceState.error ? `: ${evidenceState.error.slice(0, 120)}` : ""}
              </span>
            )}
          </div>
        )}

        {status === "complete" && evidenceState && (
          <ReportNote
            generatedAt={evidenceState.provenance?.generated_at ?? evidenceState.last_verified}
            downloads={reportFiles}
          />
        )}

        {!evidenceState && !error && (
          <p className="empty" style={{ padding: 0 }}>
            Run evidence verification to see biochemical support for this prediction.
          </p>
        )}

        {status === "complete" && !summary && (
          <div className="warn">
            Evidence verification finished, but no structured report artifacts were produced.
            Refresh evidence to rerun the agent, or check the downloaded runner logs if available.
          </div>
        )}

        {status === "complete" && summary && (
          <>
            {/* Checks that decide how the evidence below should be read come
                first; a sequence that maps cleanly is only a confirmation and
                goes with the other input checks at the end. */}
            {summary.sequence_audit && summary.sequence_audit.classification !== "direct" && (
              <SequenceAuditCard
                audit={summary.sequence_audit}
                verificationId={evidenceState!.verification_id}
              />
            )}
            <CAZyCard summary={summary} modelFold={prediction?.fold ?? null} />
            <AgreementCard summary={summary} modelDonor={modelDonor} modelScore={modelScore} />
            <AcceptorCard summary={summary} />
            <LiteratureCard summary={summary} />
            <LiteratureSearchNotes summary={summary} />
            <HomologsCard
              tierA={summary.tier_a_hits ?? []}
              tierB={summary.tier_b_hits ?? []}
              scope={summary.search_scope}
            />
            {summary.training_similarity && (
              <TrainingSimilarityCard ts={summary.training_similarity} />
            )}
            {summary.sequence_audit && summary.sequence_audit.classification === "direct" && (
              <SequenceAuditCard
                audit={summary.sequence_audit}
                verificationId={evidenceState!.verification_id}
              />
            )}

            {supportingFiles.length > 0 && (
              <details className="supportingFiles">
                <summary>Supporting files and logs</summary>
                <div className="artifactLinks">
                  {supportingFiles.map(([name, url]) => (
                    <a key={name} className="artifactLink" href={`${API_BASE}${url}`} download={name}>
                      <Download size={12} aria-hidden="true" />{name}
                    </a>
                  ))}
                </div>
              </details>
            )}
          </>
        )}
      </div>
    </div>
  );
}

function ServiceStatus({ health, error }: { health: HealthStatus | null; error: string }) {
  const queue = health?.gpu_queue;
  const evidence = health?.evidence_queue;
  const active = health?.active_work;
  const missing = health?.missing_tools ?? [];
  const apiOk = Boolean(health?.ok) && !error;
  const ragOk = health?.rag_ready !== false && missing.length === 0;
  const busy = Boolean(active || evidence?.running || evidence?.queued || (queue && (queue.running > 0 || queue.waiting > 0)));
  const tone = !apiOk ? "bad" : !ragOk ? "warn" : busy ? "busy" : "ok";
  const elapsed = active?.elapsed_seconds ?? queue?.elapsed_seconds;
  const elapsedText = typeof elapsed === "number" ? ` for ${elapsed}s` : "";
  const modelText = active?.model_type && active?.fold ? ` ${active.model_type.toUpperCase()}/${active.fold.toUpperCase()}` : "";
  const residueText = typeof active?.residue_count === "number" ? `, ${active.residue_count} residues` : "";
  const queueText = active
    ? `${active.kind ?? "work"}${modelText}: ${active.phase ?? "running"}${residueText}${elapsedText}`
    : evidence?.running
      ? `Evidence: ${evidence.current?.step ?? "running"}`
      : evidence?.queued
        ? `Evidence queued ${evidence.queued}/${evidence.max_queued}`
        : queue
          ? `GPU ${queue.running ? "active" : "idle"} - ${queue.waiting}/${queue.max_waiting} waiting`
          : "GPU queue unknown";
  const detail = error
    ? `API ${error}`
    : missing.length
      ? `Missing ${missing.join(", ")}`
      : health
        ? `${health.device ?? "device unknown"} - RAG ${ragOk ? "ready" : "not ready"}`
        : "Checking API";

  return (
    <div className={`status status-${tone}`} title={`${detail}. ${queueText}`}>
      <Activity size={16} />
      <div>
        <strong>{apiOk ? (busy ? "Service busy" : "Service healthy") : "Service unavailable"}</strong>
        <span>{queueText}</span>
      </div>
      <span className="statusDetail">{detail}</span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

function App() {
  const [fold, setFold] = useState("gta");
  const [modelType, setModelType] = useState("esm2");
  const [sequence, setSequence] = useState("");
  const [saprotSequence, setSaprotSequence] = useState("");
  const [donors, setDonors] = useState<string[]>([]);
  const [donor, setDonor] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [jobId, setJobId] = useState("");
  const [structureFile, setStructureFile] = useState<string | null>(null);
  // Where the loaded structure came from, for labelling only. Whether one is
  // loaded at all is structureFile/file: jobId is also set by a sequence-only
  // prediction, which has no structure.
  const [structureOrigin, setStructureOrigin] = useState<"alphafold" | "upload" | null>(null);
  const [chains, setChains] = useState<Chain[]>([]);
  const [chainId, setChainId] = useState("");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const sequenceInputRef = useRef<HTMLTextAreaElement | null>(null);
  const [plddt, setPlddt] = useState(70);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [resolvedEntity, setResolvedEntity] = useState<ResolvedEntity | null>(null);
  const [focusedResidue, setFocusedResidue] = useState<AttentionRow | null>(null);
  const [trainSim, setTrainSim] = useState<TrainingSimilarity | null>(null);
  const [trainSimLoading, setTrainSimLoading] = useState(false);
  const [attnSort, setAttnSort] = useState<SortMode>("attention");
  const [attnCount, setAttnCount] = useState<number | "all">(80);
  const [attnLabels, setAttnLabels] = useState<LabelMode>("top5");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState("");

  useEffect(() => {
    let cancelled = false;
    setError("");
    fetch(`${API_BASE}/api/donors?model_type=${modelType}&fold=${fold}`)
      .then((res) => {
        if (!res.ok) throw new Error("Could not load donors");
        return res.json();
      })
      .then((data) => {
        if (cancelled) return;
        setDonors(data.donors);
        // A restored job sets model, fold and donor together; resetting to the
        // first donor here would leave the selector naming a different donor
        // from the attention on screen.
        setDonor((prev) => (data.donors.includes(prev) ? prev : data.donors[0] ?? ""));
      })
      .catch((err) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, [fold, modelType]);

  useEffect(() => {
    let cancelled = false;

    const loadHealth = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/health`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data: HealthStatus = await res.json();
        if (!cancelled) {
          setHealth(data);
          setHealthError("");
        }
      } catch (err) {
        if (!cancelled) setHealthError(err instanceof Error ? err.message : "unreachable");
      }
    };

    loadHealth();
    const timer = window.setInterval(loadHealth, 5000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  const selectedChain = useMemo(
    () => chains.find((chain) => chain.chain_id === chainId),
    [chains, chainId]
  );

  // Derive the SaProt sequence from the loaded structure. Without one there is
  // nothing to derive, and the box may hold a pasted SaProt sequence -- which a
  // sequence-only prediction (it sets jobId but no chain) must not wipe. The
  // handlers that unload a structure clear the box themselves.
  useEffect(() => {
    if (!jobId || !chainId) return;
    let cancelled = false;
    // Debounced: the pLDDT cutoff changes the masking, and is typed digit by digit.
    const timer = window.setTimeout(() => {
      fetch(`${API_BASE}/api/structures/saprot_sequence`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: jobId, chain_id: chainId, plddt_threshold: plddt }),
      })
        .then((res) => (res.ok ? res.json() : null))
        .then((data) => {
          if (!cancelled && data?.saprot_sequence) setSaprotSequence(data.saprot_sequence);
        })
        .catch(() => {});
    }, 300);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [jobId, chainId, plddt]);

  function handleResolved(entity: ResolvedEntity, warnings: string[]) {
    setResolvedEntity(entity);
    setSequence(entity.sequence ?? "");
    setPrediction(null);
    setFocusedResidue(null);
    setFile(null);
    setJobId("");
    setStructureFile(null);
    setStructureOrigin(null);
    setChains([]);
    setChainId("");
    setSaprotSequence("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  // A lookup that finds nothing still means the user has moved on from the
  // previous protein. Drop what was derived from it -- its accession would
  // otherwise ride along on the next prediction and evidence run -- but keep
  // anything the user supplied themselves.
  function handleLookupFailed() {
    const stale = resolvedEntity;
    if (!stale) return;
    setResolvedEntity(null);
    setPrediction(null);
    setFocusedResidue(null);
    if (stale.sequence && sequence === stale.sequence) setSequence("");
    if (structureOrigin === "alphafold") removeStructure();
  }

  function focusSequenceInput() {
    // SaProt reads its input from a structure; a pasted amino-acid sequence
    // needs one of the sequence checkpoints.
    if (modelType === "saprot") setModelType("esm2");
    // Deferred so the textarea exists if the model switch just mounted it.
    window.setTimeout(() => {
      const el = sequenceInputRef.current;
      if (!el) return;
      el.scrollIntoView({ behavior: "smooth", block: "center" });
      el.focus({ preventScroll: true });
    }, 0);
  }

  function openStructurePicker() {
    fileInputRef.current?.click();
  }

  async function handleAlphaFoldFetch() {
    if (!resolvedEntity?.primary_id) return;
    const prevChainSeq = selectedChain?.sequence;
    setLoading(true);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/api/protein/alphafold`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ accession: resolvedEntity.primary_id }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? "AlphaFold fetch failed");
      const defaultChain: Chain | undefined = data.chains[0];
      setJobId(data.job_id);
      setStructureFile(data.structure_file ?? "input.cif");
      setStructureOrigin("alphafold");
      setChains(data.chains);
      setChainId(defaultChain?.chain_id ?? "");
      setFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setSaprotSequence("");
      setPrediction(null);
      setFocusedResidue(null);
      // The structure is a reference canvas; keep a sequence the user or a
      // lookup supplied, so a genuine mismatch stays visible, but replace one
      // that was only ever the previous structure's chain.
      if (defaultChain?.sequence) {
        setSequence((prev) => (followsChain(prev, prevChainSeq) ? defaultChain.sequence : prev));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "AlphaFold fetch failed");
    } finally {
      setLoading(false);
    }
  }

  async function handleStructureUpload(nextFile: File | null) {
    const prevChainSeq = selectedChain?.sequence;
    setFile(nextFile);
    setChains([]);
    setChainId("");
    setJobId("");
    setStructureFile(null);
    setStructureOrigin(null);
    setSaprotSequence("");
    setPrediction(null);
    setFocusedResidue(null);
    if (!nextFile) return;
    setLoading(true);
    setError("");
    const form = new FormData();
    form.append("file", nextFile);
    try {
      const res = await fetch(`${API_BASE}/api/structures/chains`, {
        method: "POST",
        body: form,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? "Could not parse structure");
      const defaultChain: Chain | undefined = data.chains[0];
      setJobId(data.job_id);
      setStructureFile(data.structure_file ?? null);
      setStructureOrigin("upload");
      setChains(data.chains);
      setChainId(defaultChain?.chain_id ?? "");
      // Seed the sequence from the structure unless the user or a lookup
      // provided one, which is then validated against the chain instead.
      if (defaultChain?.sequence) {
        setSequence((prev) => (followsChain(prev, prevChainSeq) ? defaultChain.sequence : prev));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not parse structure");
    } finally {
      setLoading(false);
    }
  }

  function removeStructure() {
    setFile(null);
    setJobId("");
    setStructureFile(null);
    setStructureOrigin(null);
    setChains([]);
    setChainId("");
    setSaprotSequence("");
    setPrediction(null);
    setFocusedResidue(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  function handleChainChange(newChainId: string) {
    const newChain = chains.find((c) => c.chain_id === newChainId);
    setChainId(newChainId);
    setPrediction(null);
    setFocusedResidue(null);
    setSaprotSequence("");
    // Follow the structure only when the sequence is empty or is still tracking
    // the previously selected chain; keep a user/lookup-provided sequence intact.
    if (newChain?.sequence) {
      setSequence((prev) => (followsChain(prev, selectedChain?.sequence) ? newChain.sequence : prev));
    }
  }

  async function runPrediction(donorOverride?: string) {
    // Passed explicitly rather than read from state: switching donor in the
    // viewer sets state and re-predicts in the same tick, and setState is async.
    // Without an explicit choice, let the model pick: "auto" paints attention for
    // the donor it actually predicts, rather than whichever happened to be first
    // in the list. The forward pass computes every donor's attention anyway, so
    // this costs nothing.
    const activeDonor = donorOverride ?? "auto";
    if (structureMismatch) {
      setError("Sequence does not match the selected structure chain.");
      return;
    }
    setLoading(true);
    setError("");
    setPrediction(null);
    setFocusedResidue(null);
    const form = new FormData();
    form.append("fold", fold);
    form.append("model_type", modelType);
    form.append("donor", activeDonor);
    form.append("sequence", effectiveSequence);
    form.append("saprot_sequence", saprotSequence);
    form.append("chain_id", chainId);
    form.append("plddt_threshold", String(plddt));
    if (jobId) form.append("job_id", jobId);
    if (file && !jobId) form.append("file", file);
    if (resolvedEntity) {
      form.append("resolved_entity_json", JSON.stringify(resolvedEntity));
    }
    try {
      const res = await fetch(`${API_BASE}/api/predict`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? "Prediction failed");
      setPrediction(data);
      setJobId(data.job_id);
      // Keep the viewer's selector in step with whichever donor was actually
      // used, so an auto-chosen donor is reflected rather than leaving the
      // control showing something the map does not correspond to.
      if (data.donor) setDonor(data.donor);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  }

  // The amino-acid sequence the prediction will actually use. An empty box with
  // a structure loaded means the selected chain, just as the SaProt box fills
  // from it; SaProt always reads the chain when there is one.
  const effectiveSequence = useMemo(() => {
    if (selectedChain && (modelType === "saprot" || !sequence.trim())) return selectedChain.sequence;
    if (modelType === "saprot" && saprotSequence.trim()) return aminoAcidsFromSaprot(saprotSequence);
    return sequence;
  }, [modelType, selectedChain, sequence, saprotSequence]);

  const seqSource = useMemo((): "chain" | "lookup" | "pasted" | null => {
    if (!sequence.trim()) return selectedChain ? "chain" : null;
    if (selectedChain && sequence === selectedChain.sequence) return "chain";
    if (resolvedEntity?.sequence && sequence === resolvedEntity.sequence) return "lookup";
    return "pasted";
  }, [sequence, selectedChain, resolvedEntity]);

  // For the sequence checkpoints (ESM-2 / ESM-C) the structure is only a canvas
  // for painting attention, so its chain must correspond to the input sequence.
  // SaProt derives its input from the structure, so there is nothing to compare.
  const structureMismatch = useMemo(() => {
    if (modelType === "saprot") return false;
    if (!selectedChain || !sequence.trim()) return false;
    return normalizeSeq(sequence) !== normalizeSeq(selectedChain.sequence);
  }, [modelType, selectedChain, sequence]);

  const structureLoaded = Boolean(structureFile || file);

  const displayRows = useMemo(() => {
    if (!prediction) return [];
    let rows = [...prediction.attention];
    if (attnSort === "attention") {
      rows.sort(
        (a, b) => b.normalized_attention - a.normalized_attention || a.position - b.position
      );
    }
    return attnCount === "all" ? rows : rows.slice(0, attnCount as number);
  }, [prediction, attnSort, attnCount]);

  const evidenceQuery =
    resolvedEntity?.primary_id ||
    (resolvedEntity?.input_type === "Sequence" ? resolvedEntity.sequence : null) ||
    effectiveSequence ||
    "";

  // Check how close the input is to the training data as soon as there is a
  // sequence, not after predicting. A sequence with no training relative may be
  // out of distribution -- possibly not a glycosyltransferase at all -- and the
  // user should know that before reading a confident-looking score.
  useEffect(() => {
    const clean = effectiveSequence.replace(/\s+/g, "");
    if (clean.length < 25) {
      setTrainSim(null);
      return;
    }
    let cancelled = false;
    setTrainSimLoading(true);
    const timer = setTimeout(() => {
      fetch(`${API_BASE}/api/sequence/training-similarity`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sequence: clean, fold }),
      })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          if (!cancelled) setTrainSim(d);
        })
        .catch(() => {
          if (!cancelled) setTrainSim(null);
        })
        .finally(() => {
          if (!cancelled) setTrainSimLoading(false);
        });
    }, 600);
    return () => {
      cancelled = true;
      clearTimeout(timer);
      setTrainSimLoading(false);
    };
  }, [effectiveSequence, fold]);

  // Attention is computed per donor, so switching donor in the viewer means
  // re-running the prediction. Warm, that is a sub-second round trip.
  const handleDonorChange = useCallback(
    (next: string) => {
      setDonor(next);
      if (prediction) runPrediction(next);
    },
    // runPrediction closes over the current inputs; prediction gates the re-run.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [prediction, fold, modelType, effectiveSequence, saprotSequence, jobId, chainId, plddt],
  );

  // Re-open the prediction job behind a retrieved verification, so an evidence
  // link restores the sequence, structure and attention view rather than a
  // report floating above empty inputs.
  const restoreJob = useCallback(async (restoreId: string) => {
    if (!restoreId || restoreId === jobId) return;
    try {
      const res = await fetch(`${API_BASE}/api/jobs/${restoreId}`);
      if (!res.ok) return;
      const data = await res.json();
      const restoredChains: Chain[] = data.chains ?? [];
      const pred: Prediction | null = data.prediction ?? null;
      // Seed from the chain the prediction used, not simply the first one, or
      // the restored sequence would not match the restored chain.
      const restoredChainId: string = pred?.chain_id ?? restoredChains[0]?.chain_id ?? "";
      const restoredChain = restoredChains.find((c) => c.chain_id === restoredChainId);
      // Reopening a job replaces the workspace. Anything kept from before --
      // sequence, looked-up protein, an older prediction -- would describe a
      // different protein from the structure and report now on screen.
      setJobId(data.job_id);
      setStructureFile(data.structure_file ?? "input.cif");
      setStructureOrigin(data.structure_source === "alphafold" ? "alphafold" : "upload");
      setChains(restoredChains);
      setChainId(restoredChainId);
      setFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setSaprotSequence("");
      setFocusedResidue(null);
      setSequence(restoredChain?.sequence || data.manifest?.sequence || "");
      const savedEntity: ResolvedEntity | null = data.manifest?.resolved_entity ?? null;
      setResolvedEntity(
        savedEntity ??
          (data.accession
            ? ({ primary_id: data.accession, sequence: restoredChain?.sequence ?? "" } as ResolvedEntity)
            : null),
      );
      setPrediction(pred);
      if (pred?.model_type) setModelType(pred.model_type);
      if (pred?.fold) setFold(pred.fold);
      if (pred?.donor) setDonor(pred.donor);
    } catch {
      /* restoring inputs is best-effort; the report itself is already shown */
    }
  }, [jobId]);

  // Fallback restore for verifications that predate job linking: the report
  // still carries the accession and canonical sequence, so the inputs can be
  // rebuilt and the structure pulled from AlphaFold.
  const restoreInputs = useCallback(
    async ({ primaryId, sequence: seq }: { primaryId: string | null; sequence: string | null }) => {
      if (!primaryId && !seq) return;
      // Already on this protein: leave the workspace as it is.
      if (primaryId && resolvedEntity?.primary_id === primaryId) return;
      // Otherwise rebuild it around the report's protein. Filling only the empty
      // fields would pair the report with another protein's sequence or
      // structure, and an AlphaFold model fetched beside a stale sequence would
      // open straight into a mismatch.
      removeStructure();
      setSequence(seq ?? "");
      setResolvedEntity(
        primaryId ? ({ primary_id: primaryId, sequence: seq ?? "" } as ResolvedEntity) : null,
      );
      // Only something accession-shaped has a structure to fetch; a raw
      // sequence query does not.
      if (!primaryId || !/^[A-Z0-9]{6,10}$/i.test(primaryId)) return;
      try {
        const res = await fetch(`${API_BASE}/api/protein/alphafold`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ accession: primaryId }),
        });
        if (!res.ok) return;
        const data = await res.json();
        const first: Chain | undefined = data.chains?.[0];
        setJobId(data.job_id);
        setStructureFile(data.structure_file ?? "input.cif");
        setStructureOrigin("alphafold");
        setChains(data.chains ?? []);
        setChainId(first?.chain_id ?? "");
        if (first?.sequence) setSequence((prev) => (prev.trim() ? prev : first.sequence));
      } catch {
        /* best effort: the report is already shown without a structure */
      }
    },
    // removeStructure only calls state setters, which are stable.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [resolvedEntity],
  );

  return (
    <main className="app">
      <header className="topbar">
        <div>
          <h1>Glydentify</h1>
          <p>Predict donor substrates and explore supporting evidence.</p>
        </div>
        <ServiceStatus health={health} error={healthError} />
      </header>

      <LookupBar
        onResolved={handleResolved}
        onFailed={handleLookupFailed}
        onUseSequence={focusSequenceInput}
        onUploadStructure={openStructurePicker}
      />

      <section className="workspace">
        <form
          className="panel controls"
          onSubmit={(event) => {
            event.preventDefault();
            runPrediction();
          }}
        >
          <div className="row">
            <label>
              GT fold
              <select value={fold} onChange={(e) => setFold(e.target.value)}>
                <option value="gta">GT-A</option>
                <option value="gtb">GT-B</option>
              </select>
            </label>
            <label>
              Model
              <select value={modelType} onChange={(e) => setModelType(e.target.value)}>
                <option value="esm2">ESM2-UniMol</option>
                <option value="esmc">ESMC-UniMol</option>
                <option value="saprot">SaProt-UniMol</option>
              </select>
            </label>
          </div>

          {modelType !== "saprot" ? (
            <label>
              Amino-acid sequence
              <textarea
                ref={sequenceInputRef}
                value={sequence}
                onChange={(e) => setSequence(e.target.value)}
                // Emptied with a structure loaded: show the chain sequence that
                // will be used, as the SaProt box does. Not on every keystroke,
                // or clearing the box to paste a replacement would refill it.
                onBlur={() => {
                  if (!sequence.trim() && selectedChain) setSequence(selectedChain.sequence);
                }}
                rows={7}
                placeholder={
                  selectedChain
                    ? `Leave empty to use structure chain ${selectedChain.chain_id}`
                    : "Paste protein sequence, or use Lookup above to auto-fill"
                }
              />
              {seqSource && seqSource !== "chain" && (
                <span className="seqSource">
                  {seqSource === "lookup" ? "From protein lookup" : "Pasted amino-acid sequence"}
                </span>
              )}
              <InputTrustBanner ts={trainSim} loading={trainSimLoading} fold={fold} />
            </label>
          ) : (
            <label>
              SaProt sequence
              <textarea
                value={saprotSequence}
                onChange={(e) => setSaprotSequence(e.target.value)}
                rows={4}
                placeholder="Upload a structure to generate, or paste manually"
              />
              {saprotSequence && (
                <span className="seqSource">
                  {chainId
                    ? `SaProt sequence for chain ${chainId}`
                    : "Pasted SaProt sequence"}
                </span>
              )}
              <InputTrustBanner ts={trainSim} loading={trainSimLoading} fold={fold} />
            </label>
          )}

          <div className="structureUpload">
            <button type="button" className="upload" onClick={openStructurePicker}>
              <Upload size={18} aria-hidden="true" />
              Upload structure
            </button>
            <span className="uploadFormats">PDB, CIF, or mmCIF</span>
            <input
              ref={fileInputRef}
              type="file"
              hidden
              aria-label="Structure file"
              accept=".pdb,.cif,.mmcif"
              onChange={(e) => {
                const selectedFile = e.target.files?.[0];
                if (selectedFile) handleStructureUpload(selectedFile);
              }}
            />
          </div>

          {structureLoaded && (
            <div className="structureStatus" role="status">
              <span>
                {structureOrigin === "alphafold"
                  ? "AlphaFold structure loaded"
                  : structureOrigin
                  ? "Uploaded structure loaded"
                  : "Structure loaded"}
                {file && structureOrigin !== "alphafold" && <small> · {file.name}</small>}
              </span>
              <button type="button" className="textLinkBtn textLinkBtn--danger" onClick={removeStructure}>
                <Trash2 size={13} aria-hidden="true" />
                Remove
              </button>
            </div>
          )}

          {resolvedEntity?.structure_available &&
            resolvedEntity?.structure_source === "AlphaFold DB" &&
            !structureLoaded && (
              <button
                type="button"
                className="alphafoldBtn"
                onClick={handleAlphaFoldFetch}
                disabled={loading}
              >
                {loading ? <Loader2 className="spin" size={14} /> : <Download size={14} />}
                Use AlphaFold structure
              </button>
            )}

          {structureLoaded && (
          <div className="row chainControls">
            <label>
              Structure chain
              <select
                value={chainId}
                onChange={(e) => handleChainChange(e.target.value)}
                disabled={!chains.length}
              >
                <option value="">No chain selected</option>
                {chains.map((chain) => (
                  <option key={chain.chain_id} value={chain.chain_id}>
                    Chain {chain.chain_id} · {chain.residue_count} residues · {chain.sequence_preview}{chain.sequence.length > chain.sequence_preview.length ? "…" : ""}
                  </option>
                ))}
              </select>
            </label>
            <label>
              pLDDT cutoff
              <input
                type="number"
                min="0"
                max="100"
                value={plddt}
                onChange={(e) => setPlddt(Number(e.target.value))}
              />
            </label>
          </div>

          )}

          {structureMismatch && (
            <div className="warn structWarn">
              <AlertTriangle size={16} />
              <span>
                The amino-acid sequence does not match structure chain {chainId}. Painting attention
                on this structure would be misleading — edit the sequence or remove the structure to
                run a prediction.
                {selectedChain && (
                  <button
                    type="button"
                    className="inlineAction"
                    onClick={() => setSequence(selectedChain.sequence)}
                  >
                    Use chain {chainId} sequence
                  </button>
                )}
              </span>
            </div>
          )}

          
          <button
            className="primary"
            type="submit"
            disabled={loading || !donor || !effectiveSequence.trim() || structureMismatch}
          >
            {loading ? <Loader2 className="spin" size={18} /> : <Play size={18} />}
            Run prediction
          </button>
          {error && <div className="error">{error}</div>}
        </form>

        <section className="mainColumn">
          <StructureViewer
            prediction={prediction}
            jobId={jobId}
            structureFile={structureFile}
            focusedResidue={focusedResidue}
            labelMode={attnLabels}
            selectedChainId={chainId || null}
            donors={donors}
            donor={donor}
            onDonorChange={handleDonorChange}
            busy={loading}
          />

          <div className="resultsGrid">
            <div className="panel">
              <div className="panelHeader">
                <h2>Prediction Scores</h2>
              </div>
              {prediction ? (
                <div className="tableWrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Donor</th>
                        <th>Probability</th>
                      </tr>
                    </thead>
                    <tbody>
                      {prediction.probabilities.map((row) => (
                        <tr key={row.donor} className={row.predicted ? "predictedRow" : undefined}>
                          <td>
                            {donorLabel(row.donor)}
                            {row.predicted && <span className="predictedTag">predicted</span>}
                          </td>
                          <td>{row.probability.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p className="empty">No prediction yet.</p>
              )}
            </div>

            <div className="panel">
              <div className="panelHeader">
                <h2>Residue Attention</h2>
                {prediction && (
                  <a
                    href={`${API_BASE}/api/jobs/${prediction.job_id}/download/attention.csv`}
                  >
                    <Download size={15} /> CSV
                  </a>
                )}
              </div>
              {prediction ? (
                <>
                  {prediction.sequence_match === false && (
                    <div className="warn">
                      The {prediction.model_type === "saprot" ? "SaProt" : "amino-acid"} sequence used for this prediction does not match the selected structure chain.
                    </div>
                  )}
                  <div className="attnControls">
                    <label>
                      Sort
                      <select
                        value={attnSort}
                        onChange={(e) => setAttnSort(e.target.value as SortMode)}
                      >
                        <option value="attention">Highest attention</option>
                        <option value="sequence">Sequence position</option>
                      </select>
                    </label>
                    <label>
                      Count
                      <select
                        value={String(attnCount)}
                        onChange={(e) =>
                          setAttnCount(e.target.value === "all" ? "all" : Number(e.target.value))
                        }
                      >
                        <option value="20">Top 20</option>
                        <option value="50">Top 50</option>
                        <option value="80">Top 80</option>
                        <option value="all">All</option>
                      </select>
                    </label>
                    <label>
                      Labels
                      <select
                        value={attnLabels}
                        onChange={(e) => setAttnLabels(e.target.value as LabelMode)}
                      >
                        <option value="top5">Top 5 attention</option>
                        <option value="high">High attention (≥0.5)</option>
                        <option value="top10">Top 10</option>
                        <option value="top20">Top 20</option>
                        <option value="none">None</option>
                      </select>
                    </label>
                  </div>
                  <div className="tableWrap compact">
                    <table>
                      <thead>
                        <tr>
                          {attnSort === "attention" && <th>#</th>}
                          <th>Position</th>
                          <th>Raw</th>
                          <th>Normalized</th>
                        </tr>
                      </thead>
                      <tbody>
                        {displayRows.map((row, idx) => (
                          <tr
                            key={row.position}
                            className={`attnRow${focusedResidue?.position === row.position ? " focused" : ""}`}
                            onClick={() =>
                              setFocusedResidue((prev) =>
                                prev?.position === row.position ? null : row
                              )
                            }
                          >
                            {attnSort === "attention" && <td>{idx + 1}</td>}
                            <td>
                              <button
                                type="button"
                                className="residueFocus"
                                aria-label={`Focus residue ${row.residue_name ?? ""}${row.residue_number ?? row.position}`}
                                aria-pressed={focusedResidue?.position === row.position}
                              >
                                {row.residue_name
                                  ? `${row.residue_name}${row.residue_number ?? row.position}`
                                  : row.position}
                              </button>
                            </td>
                            <td>{row.raw_attention.toFixed(5)}</td>
                            <td>{row.normalized_attention.toFixed(3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              ) : (
                <p className="empty">Run a prediction to see residue attention.</p>
              )}
            </div>
          </div>

          {/* Always rendered: retrieving a saved verification by key must not
              require first entering a sequence. Verify stays disabled until
              there is something to verify. */}
          {(
            <EvidencePanel
              onRestoreJob={restoreJob}
              onRestoreInputs={restoreInputs}
              jobId={prediction?.job_id ?? null}
              query={evidenceQuery}
              resolvedEntity={resolvedEntity}
              prediction={prediction}
            />
          )}
        </section>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
