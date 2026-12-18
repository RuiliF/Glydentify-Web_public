"""Conservative source checks, independent of the language model provider.

These checks establish textual support, not biological truth. Ambiguous and
legacy extractions remain available for review rather than becoming direct evidence.
"""
import re

SCHEMA_VERSION = 2

def known(value):
    value = str(value or '').strip()
    return value if value.lower() not in {'', 'unknown', 'n/a', 'none', 'null', 'glycosyltransferase', 'unknown protein'} else ''

def normalise(text):
    return ' '.join(str(text or '').split()).casefold()

def verified_quotes(values, text):
    if isinstance(values, str): values = [values]
    return list(dict.fromkeys(str(q).strip() for q in (values or [])
        if len(str(q).strip()) >= 15 and normalise(q) in normalise(text)))

# A chemical-form gate, deliberately not restricted to prediction checkpoints.
# Unrecognised/non-nucleotide donors remain in the raw extraction for review.
DONOR = re.compile(r'\b(?:UDP|GDP|ADP|CDP|CMP|dTDP|TDP)[\s\-–—]+(?:N[\s\-]*acetyl[\s\-]*)?(?:glucuronic[\s\-]+acid|galacturonic[\s\-]+acid|sialic[\s\-]+acid|[A-Za-z][A-Za-z0-9]*(?:[\s\-]+acid)?)\b', re.I)

def donor_key(value):
    value = re.sub(r'[^a-z0-9]', '', str(value).lower())
    for full, short in [('nacetylglucosamine','glcnac'), ('nacetylgalactosamine','galnac'),
                        ('glucuronicacid','glca'), ('galacturonicacid','gala'),
                        ('sialicacid','neu5ac'), ('mannose','man'), ('galactose','gal'),
                        ('glucose','glc'), ('xylose','xyl'), ('fucose','fuc'), ('rhamnose','rha')]:
        value = value.replace(full, short)
    return value

def supported_donors(values, quotes):
    found = {donor_key(m.group()) for q in quotes for m in DONOR.finditer(q)}
    return list(dict.fromkeys(str(v).strip() for v in values
        if DONOR.fullmatch(str(v).strip()) and donor_key(v) in found))

def contains_token(text, token):
    return bool(known(token) and re.search(r'(?<!\w)' + re.escape(str(token)) + r'(?!\w)', text, re.I))

def gene_aliases(gene, organism):
    """Include conventional budding-yeast protein suffixes, not paralogs."""
    gene = known(gene)
    aliases = [gene] if gene else []
    if gene and normalise(organism).startswith('saccharomyces cerevisiae') and re.fullmatch(r'[A-Za-z]+[0-9]+', gene):
        aliases.append(gene + 'p')
    return aliases

def organism_in_quote(quote, organism, source):
    organism = ' '.join(known(organism).split()[:2])
    if not organism:
        return False
    if contains_token(quote, organism):
        return True
    parts = organism.split()
    if len(parts) != 2 or not contains_token(source, organism):
        return False
    genus, species = parts
    # Resolve an abbreviated genus only when this article supplies its full
    # name and no conflicting expansion with the same initial and epithet.
    expansions = re.findall(r'\b(' + re.escape(genus[0].upper()) + r'[a-z]{2,})\s+' + re.escape(species) + r'\b', source)
    if any(name.casefold() != genus.casefold() for name in expansions):
        return False
    return bool(re.search(r'(?<!\w)' + re.escape(genus[0]) + r'\.\s*' + re.escape(species) + r'(?!\w)', quote, re.I))


def extraction_context(state, article):
    meta = state.get('metadata') or {}
    target = {'id': known(state.get('primary_id')), 'gene_name': known(meta.get('gene_name')),
              'locus_tag': known(meta.get('locus_tag')), 'organism': known(state.get('organism'))}
    hits = (state.get('tier_a_hits') or []) + (state.get('tier_b_hits') or [])
    return {'target': target, 'homologs': [{k: h.get(k, '') for k in ('id','gene_name','locus_tag','organism')} for h in hits],
            'found_via': article.get('found_via', ''), 'publication_source': article.get('source', '')}

def validate_attribution(data, text, context):
    context = context or {}
    quotes = verified_quotes(data.get('identity_quotes'), text)
    relation = data.get('entity_relation', 'unresolved')
    # One extraction must refer to one assayed entity/construct. Never merge a
    # paper's multiple proteins or variant activities into the query protein.
    if data.get('entity_ambiguous') is not False or not quotes:
        return 'unresolved', quotes
    if relation == 'target':
        entities = [context.get('target') or {}]
    elif relation == 'homolog':
        entities = [h for h in context.get('homologs', []) if h.get('id') == data.get('matched_entity_id')]
    else:
        return 'unresolved', quotes
    entity = known(data.get('entity_assayed'))
    if not entity or entity.lower() == 'target':
        return 'unresolved', quotes
    scope = 'direct' if relation == 'target' else 'homolog'
    for h in entities:
        # Require the assayed entity and explicit accession, or gene AND species,
        # together in a source passage. Retrieval route alone is insufficient.
        if any(_links_entity(q, h, entity, text) for q in quotes):
            return scope, quotes
    # The model has judged which protein was assayed (above), but models differ
    # in which sentences they quote: some cite "Mnt2p catalyzes ..." and not the
    # sentence naming its species. Find that linking sentence in the source
    # ourselves; the requirement is unchanged, only who locates the passage.
    for h in entities:
        passage = find_identity_passage(entity, h, text)
        if passage:
            return scope, quotes + [passage]
    return 'unresolved', quotes

def _links_entity(passage, h, entity, source):
    accession = contains_token(passage, h.get('id'))
    gene = any(contains_token(passage, alias) for alias in gene_aliases(h.get('gene_name'), h.get('organism')) + [h.get('locus_tag')])
    organism = ' '.join(known(h.get('organism')).split()[:2])
    return contains_token(passage, entity) and (accession or (gene and organism_in_quote(passage, organism, source)))

# A sentence ends at . ! or ? followed by a capital or bracket, so "S. cerevisiae"
# and "E. coli" do not split. Over-long "sentences" are merged headings or
# tables from HTML/PDF extraction, not a single statement, and are skipped.
_SENTENCE_BREAK = re.compile(r'(?<=[.!?])\s+(?=[A-Z(\[])')
MAX_IDENTITY_PASSAGE_CHARS = 500

def find_identity_passage(entity, h, text):
    """Return a verbatim source sentence linking `entity` to `h`, or None."""
    for sentence in _SENTENCE_BREAK.split(' '.join(str(text or '').split())):
        sentence = sentence.strip()
        if 15 <= len(sentence) <= MAX_IDENTITY_PASSAGE_CHARS and _links_entity(sentence, h, entity, text):
            return sentence
    return None

def evidence_scope(evidence):
    # A v1 "Target" placeholder or UniProt article link is not identity proof.
    if evidence.get('validation_version') != SCHEMA_VERSION:
        return 'unresolved'
    scope = evidence.get('attribution_scope', 'unresolved')
    if not evidence.get('identity_quotes') or not (evidence.get('donors_positive') or evidence.get('acceptors')):
        return 'unresolved'
    return scope if scope in {'direct', 'homolog'} else 'unresolved'
