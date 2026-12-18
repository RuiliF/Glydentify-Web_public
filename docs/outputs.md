# Output formats

What Glydentify-Web produces and how to interpret it: donor scores, residue
attention, and the two downloadable files.

**Donor scores.** Each donor gets an independent sigmoid score, so they do not
sum to 1 and several donors can score highly. Scores of 0.5 or above are marked
as predicted donors. The donor list comes from the selected checkpoint's
`label2id.json`, so it reflects what that model was trained on.

**Residue attention.** Attention is min-max normalised across residues *within
the selected donor's map*: the highest-attention residue for that donor becomes
1.0 and the lowest 0.0. Values are therefore comparable across residues for one
donor, but not across donors or across proteins. Raw scores are kept alongside
the normalised ones for anyone who needs the unscaled values. For SaProt, whose
tokens pair a residue with a structural state, the residue count is half the
token sequence length.

**`attention.csv`** has one row per residue, with `position` (1-based, along the
model input), `raw_attention` and `normalized_attention`. When the prediction
ran against a structure, four more columns carry the mapping back to that
structure: `chain_id`, `residue_number`, `insertion_code` and `residue_name`.
Use `residue_number` rather than `position` when matching to the original
structure, since the two differ wherever numbering does not start at 1 or has
gaps.

**`attention_annotated.cif`** is the input structure with the normalised
attention written into the B-factor field (`B_iso_or_equiv`), so any viewer can
colour by it: in PyMOL, `spectrum b`. Note that this field normally holds
crystallographic displacement, and in AlphaFold models it holds pLDDT. Here it
holds neither, and the original values are overwritten, so keep the unannotated
structure if you need them. Only the selected chain is annotated, and only its
residues with a C-alpha atom; any such residue past the end of the attention
array is written as 0.0 rather than left unchanged.

**Sequence and structure.** When both a sequence and a structure are given, the
chain's sequence is compared with the supplied one and any mismatch is reported
rather than silently resolved.

---

[Documentation index](README.md) · [Repository root](../README.md)
