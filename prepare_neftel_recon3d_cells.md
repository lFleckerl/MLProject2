# prepare_neftel_recon3d — cellules et sorties

## Cellule 1 — markdown

# Preparing a metabolism-aware single-cell dataset
## Neftel et al. 2019 (glioblastoma, Smart-seq2) + Recon3D gene–protein–reaction rules

**ML4Science project — Learning metabolism-informed single-cell representations through GPR networks**

### Why this notebook exists
Your project asks a single question: *if we organise single-cell gene expression according to the metabolic network
(through gene–protein–reaction rules), do we see metabolic differences between cancer cells that standard
expression-based analyses miss?*

Before any machine learning, we need two things prepared carefully:
1. **A clean single-cell dataset** of cancer cells, with labels from the original paper that we will use *only* to evaluate results.
2. **A clean representation of the metabolic network**: which genes encode which reactions, and how (complexes vs alternative enzymes).

Most problems in projects like this come from data preparation, not from the model: wrong gene names that silently
drop half of the network, duplicated features that make a self-supervised task trivial, or labels leaking into training.
This notebook makes every one of these steps explicit, so you understand what each file you receive contains and why.

### What you will get at the end
- `neftel_ss2_malignant.h5ad`: malignant cells × genes, with evaluation labels. **The main dataset.**
- **The GPR network** (`gpr_net_*` files): the wiring genes → enzyme complexes (AND) → reactions (OR), as two sparse matrices,
  ready to be used as the first layers of your neural network, plus randomly rewired versions for the control experiment.
- `neftel_ss2_gpr_group_scores.h5ad`: the same cells × reaction groups with a fixed min/max rule (a **reference**, used for sanity checks).
- Tables describing every reaction and every reaction group.

### The model you will build (in one paragraph)
Each cell is an input vector: the expression of ~1,200 metabolic genes. The first layers of the network are **not fully
connected**: they are wired following the GPR rules. Genes feed **complex nodes** (AND: all subunits needed, implemented as a
learnable *soft minimum*), and complexes or single genes feed **reaction nodes** (OR: alternative enzymes, implemented as a
learnable *weighted combination*). The ~1,000 reaction nodes are then compressed by a normal dense encoder into a small
**cell embedding**, and a decoder reconstructs the expression of genes that were **hidden (masked)** in the input.
The embedding is what you cluster and compare with the published cell states.

### Glossary
| Term | Meaning |
|---|---|
| **GEM** | Genome-scale metabolic model: all known metabolic reactions of an organism, with their metabolites and the genes that encode the enzymes. Recon3D is a GEM of human metabolism. |
| **GPR rule** | Gene–protein–reaction rule: a Boolean expression saying which genes are needed for a reaction, e.g. `(A and B) or C`. |
| **AND** | Enzyme complex: all subunits are needed (A *and* B together form the enzyme). |
| **OR** | Isoenzymes: alternative enzymes, any one of them can catalyse the reaction. |
| **Smart-seq2** | Plate-based, full-length single-cell RNA-seq: fewer cells than droplet methods (10x) but many more genes detected per cell. |
| **TPM** | Transcripts per million: expression normalised for gene length and sequencing depth. |
| **Malignant cell** | A tumour cell, as opposed to immune, stromal or normal brain cells in the same sample. |
| **Meta-module / cellular state** | Gene programs defined by Neftel et al. that describe the main states of glioblastoma cells (MES, AC, OPC, NPC). |

### The one rule you must not break
> The cellular-state labels (`state4`, `state6`) are for **evaluation only**. They must never be used to train or tune
> the embedding model. Otherwise you cannot claim that your model *discovered* structure.

### Input files expected in `data/`
- `GSM3828672_Smartseq2_GBM_IDHwt_processed_TPM.tsv.gz`: expression matrix (GEO GSE131928, sample GSM3828672)
- `IDHwtGBM.Metadata.SS2.txt`: per-cell metadata (Single Cell Portal, study SCP393)
- `Recon3D.json`: the metabolic model (cobra-loadable)
- optional `hgnc_complete_set.txt`: official human gene nomenclature, only needed to rescue renamed genes

## Cellule 2 — markdown

## 0. Setup and parameters

All choices that affect the result are collected here, so they are visible and easy to change.
Each parameter is explained below; **if you change one, write it down in your report**.

| Parameter | Value | Why |
|---|---|---|
| `INCLUDE_PEDIATRIC` | `True` | Neftel et al. defined the four states using adult and paediatric tumours together, so we keep both to stay consistent with their labels. |
| `MIN_CELL_FRAC_GENE` | 0.01 | A gene detected in fewer than 1% of cells carries almost no information about differences between cells and mostly adds noise. |
| `N_HVG` | 2000 | Number of highly variable genes flagged for an optional standard pipeline (PCA on HVGs). The project baseline uses the metabolic genes (`in_gpr`) instead. |
| `PURE_MARGIN` | 0.5 | Some cells sit between two states ("hybrids"). A cell is called *pure* if its best state score exceeds its second best by at least this margin. This is our convention, not the paper's exact definition. |
| `CYCLING_THRESHOLD` | 1.0 | Threshold on the cell-cycle scores provided by the authors to call a cell "cycling" (dividing). This is our choice (a commonly used cutoff for these scores), not a value taken from the paper; the fraction of cycling cells it gives is printed in section 6. |
| `DROP_TRANSPORT` | `True` | Transport reactions move a metabolite between compartments; their GPRs are often poorly annotated and are not "metabolism" in the sense we care about. |
| `MIN_CELL_FRAC_GROUP` | 0.05 | A reaction group that is non-zero in fewer than 5% of cells is flagged as low coverage: it cannot inform similarities between most cells. |
| `MAX_TERMS_PER_GROUP` | 256 | When a GPR is rewritten as "OR of ANDs" (section 10), a few very nested rules can expand into hundreds of alternatives. Those rare groups are left out of the network. |
| `IGNORE_MISSING_MT` | `True` | 13 subunits of the respiratory chain are encoded by mitochondrial DNA (`ND1`–`ND6`, `ND4L`, `COX1`–`COX3`, `CYTB`, `ATP6`, `ATP8`). Recon3D names them without the `MT-` prefix used in expression data, and some datasets do not contain them at all. Without this option, a single missing mtDNA subunit would delete whole respiratory complexes (complex I has 46 genes). See section 7. |

## Cellule 3 — code

```python
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd()
PROJECT_ROOT
```

**Sortie :**
```text
WindowsPath('c:/Users/lebos/MLProject2')
```

## Cellule 4 — code

```python
# If needed, install once:  !pip install scanpy cobra openpyxl
import re, json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import scanpy as sc      # single-cell analysis; also provides AnnData (sc.AnnData, sc.read_h5ad)
import cobra             # reading and querying metabolic models
from scipy import sparse # sparse matrices for the GPR network wiring
import os

pd.set_option("display.max_colwidth", 120)

DATA_DIR = Path(os.path.join(PROJECT_ROOT, 'data'))
OUT_DIR = Path(os.path.join(PROJECT_ROOT, 'data', 'prepared')); OUT_DIR.mkdir(exist_ok=True)

EXPR_FILE  = DATA_DIR / "GSM3828672_Smartseq2_GBM_IDHwt_processed_TPM.tsv.gz"  # check exact name
META_FILE  = DATA_DIR / "IDHwt.GBM.Metadata.SS2.txt"                             # from SCP393
MODEL_FILE = DATA_DIR / "Recon3D.json"
HGNC_FILE  = DATA_DIR / "hgnc_complete_set.txt"

INCLUDE_PEDIATRIC   = True
MIN_CELL_FRAC_GENE  = 0.01
N_HVG               = 2000
PURE_MARGIN         = 0.5
CYCLING_THRESHOLD   = 1.0
DROP_TRANSPORT      = True
MIN_CELL_FRAC_GROUP = 0.05
MAX_TERMS_PER_GROUP = 256     # see section 10: GPRs that expand into more alternatives than this are left out
IGNORE_MISSING_MT   = True    # mtDNA-encoded subunits (ND1, COX1, CYTB, ATP6, ...) not found in the data are
                              # treated as "always present" inside complexes instead of deleting the complex

# Fail early if an input file is missing, instead of crashing halfway through the notebook
for f in [EXPR_FILE, META_FILE, MODEL_FILE] + ([HGNC_FILE] if HGNC_FILE else []):
    print(("OK      " if Path(f).exists() else "MISSING ") + str(f))
```

**Sortie :**
```text
OK      c:\Users\lebos\MLProject2\data\GSM3828672_Smartseq2_GBM_IDHwt_processed_TPM.tsv.gz
OK      c:\Users\lebos\MLProject2\data\IDHwt.GBM.Metadata.SS2.txt
OK      c:\Users\lebos\MLProject2\data\Recon3D.json
OK      c:\Users\lebos\MLProject2\data\hgnc_complete_set.txt
```

## Cellule 5 — markdown

## 1. The metabolic model (Recon3D)

### What a genome-scale model contains
Recon3D describes human metabolism as a network:
- **Metabolites** (glucose, ATP, lactate, ...), each located in a **compartment** (cytosol `c`, mitochondrion `m`, extracellular `e`, ...).
  The same molecule in two compartments is two different metabolites.
- **Reactions**, each converting some metabolites into others, grouped into **subsystems** (glycolysis, TCA cycle, fatty acid oxidation, ...).
- **Genes**, linked to reactions through **GPR rules**.

In this project we use **only the GPR layer**: which genes support which reactions. We do not compute fluxes, and we do not
use stoichiometry or reaction bounds. Exploring the model first tells us how much of the network expression data can inform at all.

## Cellule 6 — code

```python
def load_model(path):
    """Load a metabolic model in any of the common formats."""
    path = Path(path); s = path.suffix.lower()
    if s == ".json": return cobra.io.load_json_model(str(path))
    if s in (".xml", ".sbml"): return cobra.io.read_sbml_model(str(path))
    if s == ".mat": return cobra.io.load_matlab_model(str(path))
    raise ValueError(f"Unsupported model format: {s}")

model = load_model(MODEL_FILE)
print(model.id)
print(f"Reactions:   {len(model.reactions)}")
print(f"Metabolites: {len(model.metabolites)}")
print(f"Genes (transcript-level IDs): {len(model.genes)}")
print("Compartments:", model.compartments)
```

**Sortie :**
```text
Recon3D
Reactions:   10600
Metabolites: 5835
Genes (transcript-level IDs): 2248
Compartments: {'c': 'cytosol', 'l': 'lysosome', 'm': 'mitochondria', 'r': 'endoplasmic reticulum', 'e': 'extracellular space', 'x': 'peroxisome/glyoxysome', 'n': 'nucleus', 'g': 'golgi apparatus', 'i': 'inner mitochondrial compartment'}
```

## Cellule 7 — markdown

### 1.1 Gene identifiers and annotation

**What we look at.** In Recon3D a gene ID such as `26_AT1` means *Entrez gene 26, transcript 1*. The human-readable gene
symbol (`AOC1`) is stored in `gene.name`. One gene can appear as several transcript IDs (`26_AT1`, `26_AT2`, ...).

**Why it matters.**
- Our expression data is measured **per gene**, not per transcript, so transcripts of the same gene must be collapsed into one.
- The expression matrix uses **gene symbols**. If a model symbol does not match the data symbol (for example because a gene
  was renamed), the gene is silently lost, and with it every reaction that depends on it. Checking consistency here prevents
  losing parts of the network without noticing.

**What to look for in the output:** how many transcript IDs collapse to how many genes, whether any gene has no symbol, and
whether one Entrez ID has several symbols (or the opposite), which would signal annotation problems.

## Cellule 8 — code

```python
def base_gene_id(gid):
    """Strip the transcript suffix: '26_AT1' (BiGG style) or '26.1' (VMH style) -> '26' (Entrez ID)."""
    return re.sub(r"(_AT\d+|\.\d+)$", "", str(gid))

# One row per transcript-level gene ID in the model
genes_df = pd.DataFrame([{
    "gene_id": g.id,
    "entrez": base_gene_id(g.id),
    "symbol": (g.name or "").strip(),
    "n_reactions": len(g.reactions),
    "annotation_keys": ",".join(sorted(g.annotation.keys())) if g.annotation else "",
} for g in model.genes])

print(f"Transcript-level IDs: {len(genes_df)}")
print(f"Unique Entrez genes:  {genes_df['entrez'].nunique()}")
print(f"Unique symbols:       {genes_df.loc[genes_df['symbol'] != '', 'symbol'].nunique()}")
print(f"IDs without a symbol: {(genes_df['symbol'] == '').sum()}")
display(genes_df.head(10))
```

**Sortie :**
```text
Transcript-level IDs: 2248
Unique Entrez genes:  1884
Unique symbols:       1865
IDs without a symbol: 19
```

```text
     gene_id entrez    symbol  n_reactions  \
0          0      0                      1   
1     26_AT1     26      AOC1           15   
2    314_AT1    314      AOC2            8   
3   8639_AT1   8639      AOC3            6   
4    314_AT2    314      AOC2            8   
5   1591_AT1   1591   CYP24A1            2   
6   1594_AT1   1594   CYP27B1            3   
7  10993_AT1  10993       SDS            4   
8   6818_AT1   6818   SULT1A3           18   
9  89874_AT1  89874  SLC25A21            3   

                                            annotation_keys  
0                                                       sbo  
1  ccds,ncbigene,ncbigi,omim,refseq_name,refseq_synonym,sbo  
2    ccds,hprd,ncbigene,omim,refseq_name,refseq_synonym,sbo  
3    ccds,hprd,ncbigene,omim,refseq_name,refseq_synonym,sbo  
4    ccds,hprd,ncbigene,omim,refseq_name,refseq_synonym,sbo  
5         ccds,ncbigene,omim,refseq_name,refseq_synonym,sbo  
6    ccds,hprd,ncbigene,omim,refseq_name,refseq_synonym,sbo  
7    ccds,hprd,ncbigene,omim,refseq_name,refseq_synonym,sbo  
8         ccds,ncbigene,omim,refseq_name,refseq_synonym,sbo  
9    ccds,hprd,ncbigene,omim,refseq_name,refseq_synonym,sbo
```

## Cellule 9 — code

```python
# How many transcripts per gene? (all of them will be collapsed into a single gene)
tx_per_gene = genes_df.groupby("entrez").size()
print("Transcripts per Entrez gene:")
print(tx_per_gene.value_counts().sort_index())

# Consistency checks: ideally one Entrez ID <-> one symbol
sym_per_entrez = genes_df[genes_df["symbol"] != ""].groupby("entrez")["symbol"].nunique()
print(f"\nEntrez IDs with >1 symbol: {(sym_per_entrez > 1).sum()}")
entrez_per_sym = genes_df[genes_df["symbol"] != ""].groupby("symbol")["entrez"].nunique()
print(f"Symbols with >1 Entrez ID: {(entrez_per_sym > 1).sum()}")

# Cross-references stored in the model (other databases)
g0 = model.genes[0]
print(f"\nExample gene {g0.id} ({g0.name}) annotation:", g0.annotation)

# Genes involved in many reactions are "hubs": their expression influences many reaction features at once
print("\nMost connected genes:")
display(genes_df.groupby(["entrez", "symbol"])["n_reactions"].max()
        .sort_values(ascending=False).head(15).reset_index())
```

**Sortie :**
```text
Transcripts per Entrez gene:
1     1647
2      171
3       43
4        8
5        9
6        4
11       1
18       1
Name: count, dtype: int64

Entrez IDs with >1 symbol: 0
Symbols with >1 Entrez ID: 0

Example gene 0 () annotation: {'sbo': 'SBO:0000243'}

Most connected genes:
```

```text
   entrez   symbol  n_reactions
0    9057   SLC7A6          307
1    6564  SLC15A1          252
2    6565  SLC15A2          243
3    3030    HADHA          168
4    1962   EHHADH          166
5   10599  SLCO1B1          148
6   11001  SLC27A2          123
7    2180    ACSL1          122
8      30    ACAA1          116
9    8140   SLC7A5          115
10   6579  SLCO1A2          106
11   3032    HADHB          105
12   1374    CPT1A          103
13   2181    ACSL3          102
14     51    ACOX1          100
```

## Cellule 10 — markdown

### 1.2 Reading GPR rules

**What a GPR rule says.** Take `(A and B) or C`:
- `A and B`: A and B are subunits of one **enzyme complex**. The complex exists only if *both* are expressed.
- `... or C`: C is an **isoenzyme**, an alternative enzyme that catalyses the same reaction on its own.

**How we turn this into a number per cell.** A common convention in the field (used by methods such as E-Flux, GIMME, iMAT) is:
- **AND → minimum**: a complex is limited by its least expressed subunit.
- **OR → maximum**: with alternative enzymes, the best expressed one is what counts.

So for `(A and B) or C` the reaction score is `max(min(A, B), C)`. This is a **heuristic**: mRNA level is not protein level,
and protein level is not reaction activity or flux. In the report, talk about *"GPR-associated expression programs"*,
never about measured reaction activity.

**What the code does.**
1. `parse_gpr` turns the text into a **tree**: a leaf is a gene, an inner node is `('and', [...])` or `('or', [...])`.
   Working with trees instead of strings means we can evaluate, simplify and compare rules reliably.
2. `map_tree` renames transcript IDs to gene symbols and **simplifies**:
   - `26_AT1 or 26_AT2` becomes simply `AOC1`, because both transcripts are the same gene.
   - A gene absent from the data is treated as **not expressed (0)**. Then an AND term with a missing subunit disappears
     (its minimum would be 0), while an OR keeps its other branches (the maximum ignores a 0). This is exactly what min/max
     would compute, but written explicitly.
3. `canon` writes a tree as a text where the order does not matter (`B and A` = `A and B`). We use it to detect reactions
   that have **the same rule**.

The small self-test at the end shows a rule before and after simplification.

## Cellule 11 — code

```python
# A GPR string is split into tokens: '(', ')', 'and', 'or', and gene IDs
TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")

def parse_gpr(rule):
    """Parse a GPR string into a tree: gene str | ('and', [..]) | ('or', [..]).

    Grammar (AND binds tighter than OR, as in Boolean logic):
        expr   := term ('or' term)*
        term   := factor ('and' factor)*
        factor := '(' expr ')' | gene
    """
    toks = TOKEN_RE.findall(rule or "")
    if not toks:
        return None
    pos = 0

    def peek():
        return toks[pos].lower() if pos < len(toks) else None

    def expr_():
        nonlocal pos
        args = [term_()]
        while peek() == "or":
            pos += 1
            args.append(term_())
        return args[0] if len(args) == 1 else ("or", args)

    def term_():
        nonlocal pos
        args = [factor_()]
        while peek() == "and":
            pos += 1
            args.append(factor_())
        return args[0] if len(args) == 1 else ("and", args)

    def factor_():
        nonlocal pos
        if pos >= len(toks):
            raise ValueError(f"Unexpected end of GPR: {rule}")
        t = toks[pos]; pos += 1
        if t == "(":
            node = expr_()
            if pos >= len(toks) or toks[pos] != ")":
                raise ValueError(f"Unbalanced parentheses in GPR: {rule}")
            pos += 1
            return node
        if t.lower() in ("and", "or", ")"):
            raise ValueError(f"Unexpected token '{t}' in GPR: {rule}")
        return t

    tree = expr_()
    if pos != len(toks):
        raise ValueError(f"Trailing tokens in GPR: {rule}")
    return tree

def canon(node):
    """Order-independent text form of a GPR tree, e.g. 'B and A' and 'A and B' give the same string."""
    if isinstance(node, str):
        return node
    op, args = node
    parts = sorted(a if isinstance(a, str) else f"({canon(a)})" for a in args)
    return f" {op} ".join(parts)

def genes_of(node):
    """All genes appearing in a GPR tree."""
    if node is None: return set()
    if isinstance(node, str): return {node}
    return set().union(*(genes_of(a) for a in node[1]))

IGNORE = "__ALWAYS_PRESENT__"   # sentinel for genes treated as always present (see IGNORE_MISSING_MT)

def _map_tree(node, mapping, allowed=None, ignore=frozenset()):
    """Rename leaves with `mapping` (model ID -> symbol) and simplify the tree.

    Leaves that map to None, or to a symbol not in `allowed` (genes present in the data),
    are treated as not expressed (= 0):
      - an AND node with a missing child disappears (min would be 0),
      - an OR node keeps its remaining children (max ignores a 0).
    Nested nodes of the same type are flattened and duplicated children removed,
    so 'X_AT1 or X_AT2' becomes just 'X'.
    Model IDs listed in `ignore` are treated as always present: they are removed from
    AND nodes without deleting the complex (used for mtDNA-encoded subunits missing from the data).
    """
    if node is None:
        return None
    if isinstance(node, str):
        if node in ignore:
            return IGNORE
        sym = mapping.get(node)
        if sym is None or (allowed is not None and sym not in allowed):
            return None
        return sym
    op, args = node
    kids = [_map_tree(a, mapping, allowed, ignore) for a in args]
    if op == "and":
        if any(k is None for k in kids):
            return None
        kids = [k for k in kids if k != IGNORE]   # always-present subunits do not limit the complex
    else:
        kids = [k for k in kids if k is not None and k != IGNORE]
    if not kids:
        return None
    flat = []
    for k in kids:   # (A or (B or C)) -> (A or B or C)
        flat.extend(k[1] if isinstance(k, tuple) and k[0] == op else [k])
    uniq = {canon(k): k for k in flat}   # remove duplicates created by transcript collapsing
    flat = [uniq[c] for c in sorted(uniq)]
    return flat[0] if len(flat) == 1 else (op, flat)

def map_tree(node, mapping, allowed=None, ignore=frozenset()):
    """Public entry point: same as _map_tree, but a rule made only of always-present genes gives None."""
    out = _map_tree(node, mapping, allowed, ignore)
    return None if out == IGNORE else out

def to_dnf(node, cap=MAX_TERMS_PER_GROUP):
    """Rewrite a GPR tree as an OR of AND-terms: a list of frozensets of genes. None if it explodes."""
    if isinstance(node, str):
        return [frozenset([node])]
    op, args = node
    child_terms = []
    for a in args:
        ct = to_dnf(a, cap)
        if ct is None:
            return None
        child_terms.append(ct)
    if op == "or":
        terms = [t for ct in child_terms for t in ct]
    else:  # AND: pick one alternative from every child and merge them
        terms = [frozenset()]
        for ct in child_terms:
            terms = [t | u for t in terms for u in ct]
            if len(terms) > 4 * cap:
                return None
    return terms

def simplify_terms(terms):
    """Remove duplicates and absorbed terms: (A and B) or A  ->  A."""
    uniq = sorted(set(terms), key=lambda t: (len(t), sorted(t)))
    kept = []
    for t in uniq:
        if not any(k <= t for k in kept):
            kept.append(t)
    return kept

def dnf_key(tree):
    """Canonical text of the simplified OR-of-ANDs form. Two rules that mean the same thing get the same key,
    e.g. '(PFKL and PFKM) or PFKM' and 'PFKM' both give 'PFKM'."""
    terms = to_dnf(tree)
    if terms is None:                      # too many alternatives: fall back to the tree text
        return "TREE: " + canon(tree)
    terms = simplify_terms(terms)
    return " or ".join(sorted("(" + " and ".join(sorted(t)) + ")" if len(t) > 1 else next(iter(t)) for t in terms))

# Self-test: two transcripts of the same gene (3_AT1, 3_AT2) collapse into one gene C
t = parse_gpr("(1_AT1 and 2_AT1) or 3_AT1 or 3_AT2")
print("parsed tree: ", t)
print("gene level:  ", canon(map_tree(t, {"1_AT1": "A", "2_AT1": "B", "3_AT1": "C", "3_AT2": "C"})))
# Self-test: equivalent rules get the same key
print("same key:    ", dnf_key(parse_gpr("(A and B) or A")) == dnf_key(parse_gpr("A")),
      "|", dnf_key(parse_gpr("A and (B or C)")))
```

**Sortie :**
```text
parsed tree:  ('or', [('and', ['1_AT1', '2_AT1']), '3_AT1', '3_AT2'])
gene level:   (A and B) or C
same key:     True | (A and B) or (A and C)
```

## Cellule 12 — markdown

### 1.3 Exploring GPRs across the whole model

Before touching the data we describe the network itself. This tells us what we can and cannot hope to learn.

**Reactions without a GPR.** Many reactions have no associated gene: spontaneous reactions, exchanges with the environment,
some transports. Expression cannot say anything about them, so they are out of scope.

**Boundary reactions** (exchange, demand, sink) are modelling devices that let metabolites enter or leave the system. They are
not enzymes, so we drop them.

**Transport reactions** only move a metabolite between compartments without converting it (glucose outside → glucose inside). We drop them by default: their GPRs are often generic or incomplete. Careful: the respiratory chain (complexes I, III, IV) and ATP synthase also move protons across the mitochondrial membrane, but they *convert* metabolites (NADH → NAD⁺, ADP → ATP), so they are enzymes and are kept. A reaction is therefore called transport only if, ignoring compartments, nothing is chemically changed.

**Shared GPRs: the most important point for the model.** Many reactions have *exactly the same* GPR (for example, one enzyme
acting on many similar substrates in lipid metabolism). Their expression scores are therefore **identical**. This matters for two reasons:
- **Masking (self-supervised learning).** If you hide reaction R1 but its identical twin R2 stays visible, reconstructing R1
  is trivial: the model just copies R2. The task becomes meaningless and the loss looks great for the wrong reason.
  This is why we group identical GPRs and treat each group as **one feature**.
- **Interpretation.** A subsystem with many duplicated reactions would otherwise look overly important.

**What to look for in the output:** how many unique gene-level GPRs there are compared with reactions, how large the biggest
complexes are, and which subsystems are well covered by GPRs.

## Cellule 13 — code

```python
def met_base(m):
    """Metabolite ID without its compartment suffix: 'glc__D_c' -> 'glc__D', 'glc_D[c]' -> 'glc_D'."""
    return re.sub(r"(\[[^\]]+\]|_[a-z0-9]{1,2})$", "", m.id)

def is_transport(r):
    """A reaction is a (pure) transport if it only MOVES metabolites between compartments:
    after ignoring compartments, nothing is chemically converted (e.g. glc_e -> glc_c,
    or glc_e + h_e -> glc_c + h_c). Enzymes that convert metabolites AND pump protons across a
    membrane (respiratory complexes I, III, IV, ATP synthase) are NOT transport.
    Reactions whose subsystem is annotated as transport are also flagged."""
    if "transport" in str(r.subsystem or "").lower():
        return True
    if len({m.compartment for m in r.metabolites}) < 2:
        return False
    net = {}
    for m, coef in r.metabolites.items():
        b = met_base(m)
        net[b] = net.get(b, 0.0) + coef
    return all(abs(v) < 1e-9 for v in net.values())

# Symbols as stored in the model; no expression data involved yet
symbol_map_model = {g.id: (g.name.strip() if g.name else None) for g in model.genes}

rows = []
for r in model.reactions:
    raw = (r.gene_reaction_rule or "").strip()
    tree = parse_gpr(raw) if raw else None
    gene_tree = map_tree(tree, symbol_map_model)   # transcripts -> genes, no data filter
    rows.append(dict(
        reaction_id=r.id, name=r.name, subsystem=str(r.subsystem or ""),
        gpr_raw=raw,
        gpr_gene_level=canon(gene_tree) if gene_tree is not None else "",
        has_gpr=bool(raw),
        n_transcripts=len(genes_of(tree)),
        n_genes=len(genes_of(gene_tree)),
        has_and=" and " in raw.lower(),
        has_or=" or " in raw.lower(),
        is_boundary=bool(r.boundary) or len(r.metabolites) == 1,
        is_transport=is_transport(r),
    ))
rxn_model = pd.DataFrame(rows)

print(f"Reactions with GPR:     {rxn_model['has_gpr'].sum()} / {len(rxn_model)}")
print(f"  with AND (complexes): {rxn_model['has_and'].sum()}")
print(f"  with OR (isoenzymes): {rxn_model['has_or'].sum()}")
print(f"Boundary reactions:     {rxn_model['is_boundary'].sum()}")
print(f"Transport reactions:    {rxn_model['is_transport'].sum()}")
gl = rxn_model.loc[rxn_model["gpr_gene_level"] != "", "gpr_gene_level"]
print(f"Unique gene-level GPRs: {gl.nunique()} (over {len(gl)} reactions with a GPR)")
```

**Sortie :**
```text
Reactions with GPR:     5938 / 10600
  with AND (complexes): 480
  with OR (isoenzymes): 2718
Boundary reactions:     1806
Transport reactions:    4164
Unique gene-level GPRs: 1440 (over 5935 reactions with a GPR)
```

## Cellule 14 — code

```python
# Size of GPRs: a reaction supported by many genes integrates more information
print("Genes per reaction (gene level, reactions with a GPR):")
print(rxn_model.loc[rxn_model["has_gpr"], "n_genes"].describe().round(2))

print("\nLargest GPRs (often respiratory-chain complexes):")
display(rxn_model.sort_values("n_genes", ascending=False)
        [["reaction_id", "name", "subsystem", "n_transcripts", "n_genes", "gpr_gene_level"]].head(10))

print("Examples of enzyme complexes (AND):")
display(rxn_model[rxn_model["has_and"]][["reaction_id", "name", "gpr_gene_level"]].head(10))
```

**Sortie :**
```text
Genes per reaction (gene level, reactions with a GPR):
count    5938.00
mean        2.27
std         2.54
min         0.00
25%         1.00
50%         1.00
75%         2.00
max        52.00
Name: n_genes, dtype: float64

Largest GPRs (often respiratory-chain complexes):
```

```text
      reaction_id                      name  \
4449     HMR_0765                  HMR 0765   
8781  NADH2_u10mi               NADH2 u10mi   
8089     HMR_0950                  HMR 0950   
8088     HMR_0946  Unspecific Monooxygenase   
8090     HMR_0954                  HMR 0954   
4477     HMR_2029  Unspecific Monooxygenase   
8087     HMR_0942  Unspecific Monooxygenase   
4537     HMR_2457  Unspecific Monooxygenase   
4811     HMR_6545                  HMR 6545   
4951     HMR_9804                  HMR 9804   

                                           subsystem  n_transcripts  n_genes  \
4449                         Sphingolipid metabolism             53       52   
8781                       Oxidative phosphorylation             49       46   
8089                     Arachidonic acid metabolism             28       28   
8088                     Arachidonic acid metabolism             28       28   
8090                     Arachidonic acid metabolism             28       28   
4477  Androgen and estrogen synthesis and metabolism             28       28   
8087                     Arachidonic acid metabolism             28       28   
4537                            Linoleate metabolism             28       28   
4811                   Inositol phosphate metabolism             26       26   
4951                           Propanoate metabolism             27       26   

                                                                                                               gpr_gene_level  
4449  A4GNT or ALG1L or ALG1L2 or B3GALNT2 or B3GALT1 or B3GALT2 or B3GALT5 or B3GLCT or B3GNT2 or B3GNT3 or B3GNT4 or B3G...  
8781  (ND1 and ND2 and ND3 and ND4 and ND4L and ND5 and ND6 and NDUFA1 and NDUFA10 and NDUFA11 and NDUFA12 and NDUFA13 and...  
8089  CYP19A1 or CYP1A1 or CYP1A2 or CYP1B1 or CYP2A13 or CYP2A6 or CYP2A7 or CYP2B6 or CYP2C18 or CYP2C19 or CYP2C8 or CY...  
8088  CYP19A1 or CYP1A1 or CYP1A2 or CYP1B1 or CYP2A13 or CYP2A6 or CYP2A7 or CYP2B6 or CYP2C18 or CYP2C19 or CYP2C8 or CY...  
8090  CYP19A1 or CYP1A1 or CYP1A2 or CYP1B1 or CYP2A13 or CYP2A6 or CYP2A7 or CYP2B6 or CYP2C18 or CYP2C19 or CYP2C8 or CY...  
4477  CYP19A1 or CYP1A1 or CYP1A2 or CYP1B1 or CYP2A13 or CYP2A6 or CYP2A7 or CYP2B6 or CYP2C18 or CYP2C19 or CYP2C8 or CY...  
8087  CYP19A1 or CYP1A1 or CYP1A2 or CYP1B1 or CYP2A13 or CYP2A6 or CYP2A7 or CYP2B6 or CYP2C18 or CYP2C19 or CYP2C8 or CY...  
4537  CYP19A1 or CYP1A1 or CYP1A2 or CYP1B1 or CYP2A13 or CYP2A6 or CYP2A7 or CYP2B6 or CYP2C18 or CYP2C19 or CYP2C8 or CY...  
4811  CTDSPL2 or DUSP11 or FIG4 or INPP5F or INPPL1 or MDP1 or MTMR1 or MTMR14 or MTMR2 or MTMR6 or MTMR7 or MTMR8 or NT5C...  
4951  ADH5 or AKR1B10 or AKR1B15 or AKR1C1 or AKR1C4 or BDH2 or CBR4 or CTBP1 or DHRS2 or HSD11B1L or HSD11B2 or HSD17B11 ...
```

```text
Examples of enzyme complexes (AND):
```

```text
    reaction_id  \
24    2OXOADOXm   
120  AHEXASE2ly   
126   ALAGLYexR   
130    ALCD21_D   
131    ALCD22_D   
146       AMY2e   
160    ARGLYSex   
172       ASNt4   
182   ATPasel_1   
307    CYSGLYex   

                                                                                                  name  \
24   2-Oxoadipate:lipoamde 2-oxidoreductase(decarboxylating and acceptor-succinylating) (mitochondria)   
120                                                             Beta-N-acetylhexosaminidase, lysosomal   
126                                                              L-alanine/glycine reversible exchange   
130                                                          Alcohol dehydrogenase (D-1,2-propanediol)   
131                                                             Alcohol dehydrogenase (D-lactaldehyde)   
146                                                    Alpha-amylase, extracellular (glygn2 -> glygn4)   
160                                                                 Arginine/Lysine exchanger (Arg in)   
172                                                       L-asparagine transport in via sodium symport   
182                                                          V-Type ATPase, H+ Transporting, Lysosomal   
307                                                                       L-cysteine/glycine exchanger   

                                                                                                              gpr_gene_level  
24                                                                                            DLD and DLST and OGDH and PDHX  
120                                                                                          (HEXA and HEXB) or HEXA or HEXB  
126                                                                                                       SLC3A2 and SLC7A10  
130  (ADH1A and ADH1B) or (ADH1A and ADH1C) or (ADH1B and ADH1C) or ADH1A or ADH1B or ADH1C or ADH4 or ADH5 or ADH6 or AD...  
131  (ADH1A and ADH1B) or (ADH1A and ADH1C) or (ADH1B and ADH1C) or ADH1A or ADH1B or ADH1C or ADH4 or ADH5 or ADH6 or AD...  
146                                               (SLC3A1 and SLC7A9) or AMY1A or AMY1B or AMY1C or AMY2A or AMY2B or SLC3A2  
160                                                                                                        SLC3A2 and SLC7A6  
172                                   (ACE2 and SLC6A19) or (SLC6A19 and TMEM27) or SLC38A1 or SLC38A2 or SLC38A4 or SLC6A14  
182  ((ATP6V0A1 and ATP6V0B and ATP6V0C and ATP6V0D1 and ATP6V0E1) or (ATP6V0A1 and ATP6V0B and ATP6V0C and ATP6V0D2 and ...  
307                                                                              (SLC3A2 and SLC7A10) or (SLC3A2 and SLC7A8)
```

## Cellule 15 — code

```python
# Which parts of metabolism can expression inform? (fraction of reactions with a GPR per subsystem)
sub = (rxn_model.groupby("subsystem")
       .agg(n_reactions=("reaction_id", "size"),
            n_with_gpr=("has_gpr", "sum"),
            n_transport=("is_transport", "sum"))
       .sort_values("n_reactions", ascending=False))
sub["frac_gpr"] = (sub["n_with_gpr"] / sub["n_reactions"]).round(2)
print(f"{len(sub)} subsystems")
display(sub.head(30))

# How many reactions share exactly the same gene-level GPR (the masking-leakage issue)
dup = gl.value_counts()
print("Number of reactions per unique gene-level GPR:")
print(dup.value_counts().sort_index().head(15))
print("\nMost shared GPRs:")
display(dup.head(10).rename("n_reactions").reset_index())
```

**Sortie :**
```text
106 subsystems
```

```text
                                                    n_reactions  n_with_gpr  \
subsystem                                                                     
Transport, extracellular                                   2651        1886   
Extracellular exchange                                     1560           0   
Fatty acid oxidation                                        952         843   
Drug metabolism                                             573         173   
Transport, mitochondrial                                    453         255   
Cholesterol metabolism                                      242         236   
Peptide metabolism                                          242           0   
Fatty acid synthesis                                        239         202   
Transport, endoplasmic reticular                            211          35   
Bile acid synthesis                                         185         164   
Glycerophospholipid metabolism                              165         149   
Nucleotide interconversion                                  164         157   
Transport, peroxisomal                                      154          38   
Intracellular demand                                        151           0   
Miscellaneous                                               139         118   
Sphingolipid metabolism                                     133         121   
Transport, lysosomal                                        105          11   
Transport, golgi apparatus                                   98          14   
Intracellular source/sink                                    95           0   
Eicosanoid metabolism                                        93          46   
Tyrosine metabolism                                          93          61   
Steroid metabolism                                           90          85   
Keratan sulfate degradation                                  76          74   
Transport, nuclear                                           71           2   
Glycosphingolipid metabolism                                 71          62   
Inositol phosphate metabolism                                65          46   
Folate metabolism                                            59          59   
Glycine, serine, alanine, and threonine metabolism           47          38   
Vitamin A metabolism                                         47          17   
Blood group synthesis                                        47          46   

                                                    n_transport  frac_gpr  
subsystem                                                                  
Transport, extracellular                                   2651      0.71  
Extracellular exchange                                        0      0.00  
Fatty acid oxidation                                        108      0.89  
Drug metabolism                                             286      0.30  
Transport, mitochondrial                                    453      0.56  
Cholesterol metabolism                                        0      0.98  
Peptide metabolism                                            0      0.00  
Fatty acid synthesis                                          0      0.85  
Transport, endoplasmic reticular                            211      0.17  
Bile acid synthesis                                           0      0.89  
Glycerophospholipid metabolism                                0      0.90  
Nucleotide interconversion                                    0      0.96  
Transport, peroxisomal                                      154      0.25  
Intracellular demand                                          0      0.00  
Miscellaneous                                                 1      0.85  
Sphingolipid metabolism                                       1      0.91  
Transport, lysosomal                                        105      0.10  
Transport, golgi apparatus                                   98      0.14  
Intracellular source/sink                                     0      0.00  
Eicosanoid metabolism                                         0      0.49  
Tyrosine metabolism                                           0      0.66  
Steroid metabolism                                            0      0.94  
Keratan sulfate degradation                                   0      0.97  
Transport, nuclear                                           71      0.03  
Glycosphingolipid metabolism                                  0      0.87  
Inositol phosphate metabolism                                 0      0.71  
Folate metabolism                                             0      1.00  
Glycine, serine, alanine, and threonine metabolism            0      0.81  
Vitamin A metabolism                                          0      0.36  
Blood group synthesis                                         0      0.98
```

```text
Number of reactions per unique gene-level GPR:
count
1     751
2     264
3     118
4      76
5      40
6      31
7      20
8      14
9      12
10     13
11      7
12      8
13     10
14      5
15      9
Name: count, dtype: int64

Most shared GPRs:
```

```text
                                                             gpr_gene_level  \
0                                                                    SLC7A6   
1                                                        SLC15A1 or SLC15A2   
2                                                                    SLC7A5   
3                                                                   SLCO1B1   
4                                                                   SLCO1A2   
5                                                   CPT1A or CPT1B or CPT1C   
6                                                                    SLC7A9   
7  ACSBG1 or ACSBG2 or ACSL1 or ACSL3 or ACSL4 or ACSL5 or ACSL6 or SLC27A2   
8                                                                   SLC16A1   
9                                                               CEL or LIPA   

   n_reactions  
0          297  
1          242  
2          112  
3           99  
4           94  
5           92  
6           79  
7           74  
8           68  
9           59
```

## Cellule 16 — markdown

## 2. The single-cell expression data

### Where the data comes from
Neftel et al. (Cell, 2019) profiled IDH-wildtype glioblastomas from 28 patients. Cells were sorted into plates and
sequenced with **Smart-seq2** (7,930 cells; the study also has 10x data, which we do not use).

### Why Smart-seq2 and not 10x
Smart-seq2 sequences full-length transcripts at high depth, so each cell has thousands of detected genes and far fewer
**dropouts** (genes that are expressed but measured as 0). This matters a lot for GPRs: with an AND rule, a single dropout in
one subunit makes the whole complex 0. On very sparse data, most complexes would look "off" in most cells for purely technical reasons.

### Units: log2(TPM/10 + 1)
- **TPM** corrects for gene length and for how deeply each cell was sequenced, so values are comparable between genes and cells.
- **Dividing by 10**: a single cell contains on the order of 100,000 transcripts, not a million, so TPM overstates resolution
  by about 10×. This is the convention of the Tirosh/Suvà labs, who produced the data.
- **log2(... + 1)** compresses the huge range of expression and stabilises variance; the +1 keeps zeros at zero.

The file may already be in this scale. The cell below checks the maximum value: linear TPM reaches thousands,
log values stay below about 20. **Never log-transform twice.**

## Cellule 17 — code

```python
expr = pd.read_csv(EXPR_FILE, sep="\t", index_col=0)     # rows = genes, columns = cells
expr.index = expr.index.astype(str).str.strip()
expr = expr[~expr.index.duplicated(keep="first")]        # a gene symbol must appear only once
print(expr.shape, "(genes x cells)")
display(expr.iloc[:5, :5])

vmax = float(np.nanmax(expr.values))
print("max value:", vmax)
if vmax > 50:
    print("Linear TPM detected -> converting to log2(TPM/10 + 1)")
    expr = np.log2(expr / 10.0 + 1.0)
else:
    print("Values already on log scale -> left unchanged")
```

**Sortie :**
```text
(23686, 7930) (genes x cells)
```

```text
          MGH101-P1-A04  MGH101-P1-A05  MGH101-P1-A07  MGH101-P1-A09  \
GENE                                                                   
A1BG                0.0       0.000000            0.0       0.000000   
A1BG-AS1            0.0       0.000000            0.0       0.000000   
A1CF                0.0       0.000000            0.0       0.000000   
A2M                 0.0       5.327184            0.0       8.698337   
A2M-AS1             0.0       0.000000            0.0       0.000000   

          MGH101-P1-A10  
GENE                     
A1BG           0.000000  
A1BG-AS1       0.000000  
A1CF           0.000000  
A2M            8.205094  
A2M-AS1        0.000000
```

```text
max value: 15.574831611499922
Values already on log scale -> left unchanged
```

## Cellule 18 — markdown

## 3. Per-cell metadata

The metadata from the Single Cell Portal contains, for every cell, information computed by the authors:
- **Tumour (patient) of origin**: needed to measure the *patient effect* (see below).
- **Cell type assignment**: malignant vs macrophage, oligodendrocyte, T cell. The authors identified malignant cells mainly by
  **inferred copy-number alterations** (tumour cells carry chromosome gains and losses that normal cells do not). We trust this annotation.
- **Six meta-module scores** (MES1, MES2, AC, OPC, NPC1, NPC2): how strongly each cell expresses each program, relative to
  random control genes with similar average expression.
- **Cell-cycle scores** (G1/S and G2/M).

Column names can differ between file versions, so `find_col` looks for each column under several possible names and prints what it found.
**Check the printed mapping before continuing.**

## Cellule 19 — code

```python
meta = pd.read_csv(META_FILE, sep="\t", dtype=str)
if str(meta.iloc[0, 0]).upper() == "TYPE":   # Single Cell Portal files have a second header row with data types
    meta = meta.iloc[1:]
meta = meta.set_index(meta.columns[0])       # first column = cell name
print(meta.shape)
print(meta.columns.tolist())
display(meta.head())

def find_col(df, candidates, required=True):
    """Find a column by trying several names, ignoring case, spaces and punctuation."""
    norm = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in df.columns}
    for cand in candidates:
        key = re.sub(r"[^a-z0-9]", "", cand.lower())
        if key in norm:
            return norm[key]
    if required:
        raise KeyError(f"None of {candidates} found in metadata columns: {list(df.columns)}")
    return None

COL_PATIENT  = find_col(meta, ["tumour name", "tumor name", "tumour", "sample", "patient"])
COL_CELLTYPE = find_col(meta, ["CellAssignment", "cell assignment", "cell type", "celltype"])
COL_AGE      = find_col(meta, ["GBMType", "Adult/Pediatric", "adult pediatric", "age group"], required=False)
COL_G1S      = find_col(meta, ["G1S", "G1/S"], required=False)
COL_G2M      = find_col(meta, ["G2M", "G2/M"], required=False)
SCORE_COLS = {
    "MES1": find_col(meta, ["MESlike1", "MES1", "MES-like1"], required=False),
    "MES2": find_col(meta, ["MESlike2", "MES2", "MES-like2"], required=False),
    "AC":   find_col(meta, ["AClike", "AC", "AC-like"], required=False),
    "OPC":  find_col(meta, ["OPClike", "OPC", "OPC-like"], required=False),
    "NPC1": find_col(meta, ["NPClike1", "NPC1", "NPC-like1"], required=False),
    "NPC2": find_col(meta, ["NPClike2", "NPC2", "NPC-like2"], required=False),
}
print("patient:", COL_PATIENT, "| celltype:", COL_CELLTYPE, "| age:", COL_AGE,
      "| G1S:", COL_G1S, "| G2M:", COL_G2M)
print("meta-module score columns:", SCORE_COLS)
print(meta[COL_CELLTYPE].value_counts())
```

**Sortie :**
```text
(7930, 14)
['Sample', 'GBMType', 'CellAssignment', 'CrossSection', 'GenesExpressed', 'GeneticSubclone', 'MESlike2', 'MESlike1', 'AClike', 'OPClike', 'NPClike1', 'NPClike2', 'G1S', 'G2M']
```

```text
               Sample GBMType CellAssignment CrossSection GenesExpressed  \
NAME                                                                       
MGH100-P5-A01  MGH100   Adult      Malignant         none           7403   
MGH100-P5-A03  MGH100   Adult      Malignant         none           8861   
MGH100-P5-A04  MGH100   Adult      Malignant         none           5957   
MGH100-P5-A06  MGH100   Adult      Malignant         none           7320   
MGH100-P5-A07  MGH100   Adult      Malignant         none           6513   

              GeneticSubclone            MESlike2             MESlike1  \
NAME                                                                     
MGH100-P5-A01        MGH100_3  -0.235210691098538    0.292177011540687   
MGH100-P5-A03             NaN  -0.646138155879352     -1.2536486798915   
MGH100-P5-A04             NaN    2.25733451152936  -0.0739986658631031   
MGH100-P5-A06        MGH100_1  -0.557506241077064   -0.548720861252219   
MGH100-P5-A07        MGH100_3   0.506108672250265    0.299333647510028   

                           AClike             OPClike            NPClike1  \
NAME                                                                        
MGH100-P5-A01    2.23440649321884   0.410103488627058  -0.531071223619069   
MGH100-P5-A03   -0.64760798179912   0.888222499315863   0.812496082965807   
MGH100-P5-A04   -1.14362729808451   -1.46534492178769   -1.72048930991396   
MGH100-P5-A06  -0.799967504037717   0.448709834275037   0.418595604810981   
MGH100-P5-A07  -0.384538268905799  -0.966396327588325   -1.20357760907204   

                         NPClike2                 G1S                 G2M  
NAME                                                                       
MGH100-P5-A01  -0.843401360119488  -0.971652712104557  -0.308114431198222  
MGH100-P5-A03  -0.188600125483229    3.60410116983304    1.57137909559806  
MGH100-P5-A04  -0.859114889056499  -0.339476972724265  -0.322819823094577  
MGH100-P5-A06   -0.14320178100221    3.04242309618124   0.881796036949653  
MGH100-P5-A07  -0.379411617093523   -1.00838419497562  -0.341582480702589
```

```text
patient: Sample | celltype: CellAssignment | age: GBMType | G1S: G1S | G2M: G2M
meta-module score columns: {'MES1': 'MESlike1', 'MES2': 'MESlike2', 'AC': 'AClike', 'OPC': 'OPClike', 'NPC1': 'NPClike1', 'NPC2': 'NPClike2'}
CellAssignment
Malignant          6863
Macrophage          754
Oligodendrocyte     219
T-cell               94
Name: count, dtype: int64
```

## Cellule 20 — markdown

## 4. Keep only malignant cells

**Why.** The research question is about metabolic heterogeneity **among cancer cells**. Immune cells, oligodendrocytes and
tumour cells differ so much that any method separates them easily. If we kept them, every embedding would look "good" just
by separating cell types, which would hide whether the GPR structure adds anything about cancer cell states.

**What the code does.** It matches cells between the expression matrix and the metadata (sometimes names differ only by
`.` vs `-`), then keeps cells annotated as malignant.

**What to look for:** almost all cells should be shared between the two files; the number of malignant cells and of tumours is printed.

## Cellule 21 — code

```python
common = expr.columns.intersection(meta.index)
if len(common) < 0.5 * len(meta):  # fix a common naming mismatch ('.' vs '-') between files
    expr.columns = expr.columns.str.replace(".", "-", regex=False)
    meta.index = meta.index.str.replace(".", "-", regex=False)
    common = expr.columns.intersection(meta.index)
print(f"{len(common)} cells shared (expression: {expr.shape[1]}, metadata: {len(meta)})")

meta = meta.loc[common].copy()
keep = meta[COL_CELLTYPE].str.lower().str.contains("malig")
if not INCLUDE_PEDIATRIC and COL_AGE is not None:
    keep &= ~meta[COL_AGE].str.lower().str.startswith("ped")
meta = meta[keep]
expr = expr[meta.index]
print(f"Malignant cells kept: {meta.shape[0]} from {meta[COL_PATIENT].nunique()} tumours")
```

**Sortie :**
```text
7930 cells shared (expression: 7930, metadata: 7930)
Malignant cells kept: 6863 from 28 tumours
```

## Cellule 22 — markdown

## 5. Evaluation labels: the glioblastoma cellular states

### The biology
Neftel et al. showed that malignant glioblastoma cells exist in **four main states**, each resembling a type of neural cell:

| State | Resembles | Notes |
|---|---|---|
| **MES-like** (MES1, MES2) | mesenchymal cells | MES2 is strongly associated with **hypoxia** (low oxygen), so we expect glycolysis-related genes to be high. |
| **AC-like** | astrocytes | |
| **OPC-like** | oligodendrocyte precursor cells | |
| **NPC-like** (NPC1, NPC2) | neural progenitor cells | |

Cells are **plastic**: they can move between states, and some cells sit between two states (**hybrids**).

### What the code builds
- `state6`: the meta-module with the highest score (6 classes).
- `state4`: the state with the highest score, where MES = max(MES1, MES2) and NPC = max(NPC1, NPC2) (4 classes).
- `state4_margin`: best score minus second best. A small margin means the cell is ambiguous.
- `has_state_label`: `False` for the malignant cells that have no meta-module scores in the metadata. These cells stay in
  the data (they are fine for unsupervised training) but are **excluded from every evaluation metric**.
- `is_pure`: margin ≥ `PURE_MARGIN`. Report your metrics on **all cells** and on **pure cells**: a method should not be
  penalised for "misclassifying" cells that are genuinely in between.

### How these labels will be used
Only to **evaluate** embeddings and clusters (ARI, NMI, neighbourhood purity). Never as training targets.
Also remember that these states were defined from *whole-transcriptome* programs. Your *metabolic* embedding may find a
structure that only partly matches them, and that can be a result in itself, as long as it is consistent and interpretable.

## Cellule 23 — code

```python
missing = [m for m, c in SCORE_COLS.items() if c is None]
if missing:
    raise ValueError(f"Meta-module score columns not found: {missing}. "
                     "Check the printed columns, or score cells with the Table S2 gene lists.")

S = pd.DataFrame({m: pd.to_numeric(meta[c]) for m, c in SCORE_COLS.items()}, index=meta.index)

# Some malignant cells have no meta-module scores in the metadata (NaN). They stay in the dataset
# (they are valid cells for unsupervised training) but get no state label and are excluded from evaluation.
has_label = S.notna().all(axis=1)
print(f"Cells with all 6 scores: {has_label.sum()} / {len(S)}")
if (~has_label).any():
    print("Cells WITHOUT scores per tumour:")
    print(meta.loc[~has_label, COL_PATIENT].value_counts())

# Merge the two MES and the two NPC modules into the four states of the paper
S4 = pd.DataFrame({
    "MES": S[["MES1", "MES2"]].max(axis=1),
    "AC":  S["AC"],
    "OPC": S["OPC"],
    "NPC": S[["NPC1", "NPC2"]].max(axis=1),
})
top2 = np.sort(S4.values, axis=1)[:, -2:]   # second best and best score of each cell (NaN if no scores)
margin = top2[:, 1] - top2[:, 0]

obs = pd.DataFrame(index=meta.index)
obs["patient"] = meta[COL_PATIENT].values
obs["age_group"] = meta[COL_AGE].values if COL_AGE else "unknown"
for m in S.columns:
    obs[f"score_{m}"] = S[m].values
obs["has_state_label"] = has_label.values
obs["state6"] = pd.Categorical(S[has_label].idxmax(axis=1).reindex(S.index))   # NaN for unlabelled cells
obs["state4"] = pd.Categorical(S4[has_label].idxmax(axis=1).reindex(S.index))
obs["state4_margin"] = margin
obs["is_pure"] = has_label.values & (np.nan_to_num(margin, nan=-np.inf) >= PURE_MARGIN)

print(obs["state4"].value_counts(dropna=False))
print(obs["state6"].value_counts())
print(f"Pure cells (among labelled): {obs.loc[obs['has_state_label'], 'is_pure'].mean():.1%}")
```

**Sortie :**
```text
Cells with all 6 scores: 6576 / 6863
Cells WITHOUT scores per tumour:
Sample
BT85      244
MGH102     43
Name: count, dtype: int64
state4
NPC    1986
AC     1929
MES    1614
OPC    1047
NaN     287
Name: count, dtype: int64
state6
AC      1929
OPC     1047
NPC1    1032
MES1    1008
NPC2     954
MES2     606
Name: count, dtype: int64
Pure cells (among labelled): 65.3%
```

## Cellule 24 — markdown

## 6. Building the AnnData object, filtering genes, cell cycle

### AnnData in one picture
`AnnData` is the standard container for single-cell data in Python:
- `adata.X`: the matrix, **cells × genes** (note: transposed with respect to the input file).
- `adata.obs`: one row per cell (patient, labels, scores).
- `adata.var`: one row per gene (flags such as `highly_variable`, `in_gpr`).
- `adata.uns`: free-form notes (we store how the data was prepared).

### Gene filter
Genes detected in fewer than `MIN_CELL_FRAC_GENE` of cells are removed: they cannot distinguish groups of cells and add noise.
Note that this filter also affects the metabolic network: a metabolic gene removed here counts as "not expressed" in the GPRs.

### Cell cycle: a confounder you must keep in mind
Dividing cells strongly upregulate metabolic genes, for example **nucleotide synthesis** (to copy DNA) and **lipid synthesis**
(to build membranes). A metabolic embedding can therefore end up separating *cycling vs non-cycling* cells instead of cellular
states. We do **not** remove this signal (proliferation is part of cancer metabolism), but we record it so you can check how
much of your embedding it explains. Neftel et al. found cycling cells in all four states, so the cell cycle is a separate axis.

### Highly variable genes (HVG)
We flag the 2,000 most variable genes for an optional standard pipeline (PCA on HVGs); the project baseline uses the metabolic genes. The matrix itself keeps all filtered genes.

## Cellule 25 — code

```python
adata = sc.AnnData(X=expr.T.values.astype(np.float32), obs=obs,
                   var=pd.DataFrame(index=expr.index))
adata.var_names_make_unique()

# Gene filter: fraction of cells in which each gene is detected (> 0)
frac = np.asarray((adata.X > 0).mean(axis=0)).ravel()
adata.var["frac_cells_expressed"] = frac
adata = adata[:, frac >= MIN_CELL_FRAC_GENE].copy()
print("Genes after filter:", adata.n_vars)

if COL_G1S and COL_G2M:
    # Preferred: use the authors' cell-cycle scores
    adata.obs["G1S"] = pd.to_numeric(meta.loc[adata.obs_names, COL_G1S]).values
    adata.obs["G2M"] = pd.to_numeric(meta.loc[adata.obs_names, COL_G2M]).values
    adata.obs["cycling"] = adata.obs[["G1S", "G2M"]].max(axis=1) > CYCLING_THRESHOLD
    n_nan = int(adata.obs[["G1S", "G2M"]].isna().any(axis=1).sum())
    print(f"Cells without cell-cycle scores (counted as not cycling): {n_nan}")
else:
    # Fallback: standard cell-cycle gene lists (Tirosh et al. 2016), scored with scanpy
    S_GENES = """MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1
    MLF1IP CENPU HELLS RFC2 RPA2 NASP RAD51AP1 GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2
    RAD51 RRM2 CDC45 CDC6 EXO1 TIPIN DSCC1 BLM CASP8AP2 USP1 CLSPN POLA1 CHAF1B BRIP1 E2F8""".split()
    G2M_GENES = """HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO
    CENPF TACC3 FAM64A PIMREG SMC4 CCNB2 CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1
    KIF20B HJURP CDCA3 HN1 JPT1 CDC20 TTK CDC25C KIF2C RANGAP1 NCAPD2 DLGAP5 CDCA2 CDCA8
    ECT2 KIF23 HMMR AURKA PSRC1 ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA""".split()
    sc.tl.score_genes_cell_cycle(
        adata,
        s_genes=[g for g in S_GENES if g in adata.var_names],
        g2m_genes=[g for g in G2M_GENES if g in adata.var_names],
    )
    adata.obs = adata.obs.rename(columns={"S_score": "G1S", "G2M_score": "G2M"})
    adata.obs["cycling"] = adata.obs["phase"] != "G1"   # scanpy scores are on a different scale

print(f"Cycling cells: {adata.obs['cycling'].mean():.1%}")

adata.uns["log1p"] = {"base": 2}   # tell scanpy the data is log2(... + 1), not natural log
sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor="seurat")
print("HVGs flagged:", int(adata.var["highly_variable"].sum()))
```

**Sortie :**
```text
Genes after filter: 17666
Cells without cell-cycle scores (counted as not cycling): 287
Cycling cells: 17.8%
HVGs flagged: 2000
```

## Cellule 26 — markdown

## 7. Connecting the model to the data: gene mapping

**What happens.** Each model gene ID (`26_AT1`) is translated into the symbol used in the expression matrix (`AOC1`).
The symbol comes from `gene.name` in Recon3D. If that symbol is not in the data, it may be because the gene was renamed
between the model and the data (the data is from 2019). With the optional HGNC table we try the gene's previous names and aliases.

**Why it matters.** Every unmapped gene is treated as "not expressed". For an enzyme complex, one unmapped subunit removes the
whole complex. A mapping bug can therefore silently delete large parts of the network.

**How to read the output.** Missing model genes fall into two categories:
- **Removed by the expression filter**: genes that are in the matrix but rarely detected. This is expected and fine (often
  tissue-specific enzymes, e.g. liver or kidney genes, that are simply not expressed in brain tumours).
- **Absent from the matrix altogether**: these may be naming problems. If you see well-known metabolic genes in this list,
  set `HGNC_FILE` and run again.

**Mitochondrial DNA genes need special care.** 13 respiratory-chain subunits are encoded by the mitochondrial genome.
Recon3D calls them `ND1`, `COX1`, `CYTB`, ... while expression matrices usually call them `MT-ND1`, `MT-CO1`, `MT-CYB`, or
leave them out entirely. Because they sit inside large AND rules (complex I, III, IV, V), losing one of them would
delete the whole complex, that is the core of oxidative phosphorylation. The code first tries the `MT-` names; if they are
still missing and `IGNORE_MISSING_MT = True`, they are treated as **always present**, so the complex is scored from its
nuclear-encoded subunits only. Check the printed `Mitochondrial DNA genes` line and mention the choice in your report.

## Cellule 27 — code

```python
data_genes = set(adata.var_names)

# Optional rescue table: Entrez ID -> a symbol (current, previous or alias) that is present in the data
entrez2sym = {}
if HGNC_FILE is not None:
    hgnc = pd.read_csv(HGNC_FILE, sep="\t", dtype=str, low_memory=False).dropna(subset=["entrez_id"])
    official = set(hgnc["symbol"])
    for _, r in hgnc.iterrows():
        cands = [r["symbol"]]
        for col in ("prev_symbol", "alias_symbol"):
            if isinstance(r.get(col), str):
                cands += r[col].split("|")
        # An old name or alias is accepted only if it is NOT the official symbol of another gene
        # (aliases are ambiguous: the alias of gene X can be the official name of gene Y)
        cands = [c for c in cands if c == r["symbol"] or c not in official]
        entrez2sym[r["entrez_id"].split(".")[0]] = next((c for c in cands if c in data_genes), r["symbol"])

# The 13 protein-coding genes of mitochondrial DNA: Recon3D names them without the 'MT-' prefix
MT_GENES = {"ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6",
            "COX1", "COX2", "COX3", "CYTB", "ATP6", "ATP8"}
MT_ALIASES = {"COX1": ["MT-CO1", "MTCO1"], "COX2": ["MT-CO2", "MTCO2"], "COX3": ["MT-CO3", "MTCO3"]}

def mt_candidates(sym):
    return MT_ALIASES.get(sym, []) + [f"MT-{sym}", f"MT{sym}"]

gene_map, rescued_ids = {}, set()
for g in model.genes:
    sym = g.name.strip() if g.name else None   # Recon3D stores the symbol in gene.name
    if sym is None:
        # No name in Recon3D: these IDs are mostly pseudogenes (e.g. TPI1P2, GGT3P), which do not encode
        # functional enzymes. We do not try to rescue them.
        gene_map[g.id] = None
        continue
    if sym in MT_GENES and sym not in data_genes:            # 1) mitochondrial genes: try 'MT-' names
        sym = next((c for c in mt_candidates(sym) if c in data_genes), sym)
    if sym not in data_genes:                                 # 2) renamed genes: HGNC via Entrez ID
        alt = entrez2sym.get(base_gene_id(g.id))
        if alt in data_genes:
            sym = alt
            rescued_ids.add(g.id)
    gene_map[g.id] = sym

# A rescued (old) name shared by two different genes is ambiguous (e.g. old 'MLL2' was used for both
# KMT2B and KMT2D): undo those rescues rather than guessing
claims = {}
for gid, sym in gene_map.items():
    if sym in data_genes:
        claims.setdefault(sym, set()).add(base_gene_id(gid))
for gid in list(rescued_ids):
    if len(claims.get(gene_map[gid], ())) > 1:
        gene_map[gid] = None
        rescued_ids.discard(gid)

# Show every rescue, so that a wrong match can be spotted by eye
rescued = sorted({((g.name or "").strip(), gene_map[g.id]) for g in model.genes
                  if gene_map[g.id] in data_genes and gene_map[g.id] != (g.name or "").strip()})
# (includes mitochondrial 'MT-' renames, if any)
print(f"Genes rescued (model name -> name in data): {len(rescued)}")
print("  ", ", ".join(f"{a}->{b}" for a, b in rescued))
# Two different model genes must not end up on the same data gene
sym_to_entrez = {}
for g in model.genes:
    if gene_map[g.id] in data_genes:
        sym_to_entrez.setdefault(gene_map[g.id], set()).add(base_gene_id(g.id))
clash = {k: v for k, v in sym_to_entrez.items() if len(v) > 1}
print("Data genes claimed by more than one model gene (should be empty):", clash)

# mtDNA subunits still not found -> treated as always present (if IGNORE_MISSING_MT)
mt_status = {m: next((c for c in [m] + mt_candidates(m) if c in data_genes),
                     "not in filtered data" if any(c in set(expr.index) for c in [m] + mt_candidates(m))
                     else "absent from matrix")
             for m in sorted(MT_GENES)}
print("Mitochondrial DNA genes:", mt_status)
ignore_ids = frozenset(g.id for g in model.genes
                       if (g.name or "").strip() in MT_GENES and gene_map[g.id] not in data_genes) \
             if IGNORE_MISSING_MT else frozenset()
print(f"mtDNA model gene IDs treated as always present: {len(ignore_ids)}")

model_syms = {v for v in gene_map.values() if v}
found = model_syms & data_genes
print(f"Unique model genes (symbols): {len(model_syms)}")
print(f"Found in filtered data:       {len(found)} ({len(found)/len(model_syms):.1%})")
missing_syms = sorted(model_syms - data_genes)

all_expr_genes = set(expr.index)
removed_by_filter = set(missing_syms) & all_expr_genes
absent = set(missing_syms) - all_expr_genes
print(f"Missing: {len(missing_syms)}")
print(f"  removed by the {MIN_CELL_FRAC_GENE:.0%} expression filter (expected): {len(removed_by_filter)}")
print(f"  absent from the matrix (check naming!):        {len(absent)}")
print("  ALL genes absent from the matrix (read this list: are any important for your tumour?):")
print("  ", sorted(absent))
print("  examples of genes removed by the expression filter:", sorted(removed_by_filter)[:40])
```

**Sortie :**
```text
Genes rescued (model name -> name in data): 37
   ACP7->PAPL, AZIN2->ADC, B3GLCT->B3GALTL, B4GAT1->B3GNT1, BCO1->BCMO1, FAXDC2->C5orf4, GPAT4->AGPAT6, HACD1->PTPLA, HACD2->PTPLB, HACD3->PTPLAD1, HACD4->PTPLAD2, HYKK->AGPHD1, KMT2A->MLL, KMT2C->MLL3, KMT2E->MLL5, KMT5A->SETD8, KMT5B->SUV420H1, KMT5C->SUV420H2, KYAT1->CCBL1, NAPRT->NAPRT1, NT5C3A->NT5C3, PHYKPL->AGXT2L2, PLPP1->PPAP2A, PLPP2->PPAP2C, PLPP3->PPAP2B, PLPP4->PPAPDC1A, PLPP5->PPAPDC1B, PLPP6->PPAPDC2, PLPP7->PPAPDC3, PLPPR2->LPPR2, PLPPR3->LPPR3, PLPPR4->LPPR4, PLPPR5->LPPR5, PXYLP1->ACPL2, SC5D->SC5DL, TKFC->DAK, TNS2->TENC1
Data genes claimed by more than one model gene (should be empty): {}
Mitochondrial DNA genes: {'ATP6': 'absent from matrix', 'ATP8': 'absent from matrix', 'COX1': 'absent from matrix', 'COX2': 'absent from matrix', 'COX3': 'absent from matrix', 'CYTB': 'absent from matrix', 'ND1': 'absent from matrix', 'ND2': 'absent from matrix', 'ND3': 'absent from matrix', 'ND4': 'absent from matrix', 'ND4L': 'absent from matrix', 'ND5': 'absent from matrix', 'ND6': 'absent from matrix'}
mtDNA model gene IDs treated as always present: 11
Unique model genes (symbols): 1863
Found in filtered data:       1584 (85.0%)
Missing: 279
  removed by the 1% expression filter (expected): 262
  absent from the matrix (check naming!):        17
  ALL genes absent from the matrix (read this list: are any important for your tumour?):
   ['AOC1', 'CBSL', 'COX1', 'COX2', 'COX3', 'CYTB', 'ETNPPL', 'GGT2', 'MGAT4D', 'ND1', 'ND2', 'ND3', 'ND4', 'ND4L', 'ND5', 'ND6', 'SDR42E2']
  examples of genes removed by the expression filter: ['A4GNT', 'AADAC', 'AANAT', 'ABCB11', 'ABCC11', 'ABCG8', 'ABO', 'ACE', 'ACE2', 'ACER1', 'ACP5', 'ACSM1', 'ACSM2A', 'ACSM2B', 'ACSM3', 'ACSM4', 'ADCY4', 'ADH1A', 'ADH1B', 'ADH1C', 'ADH7', 'AGXT', 'AGXT2', 'AKR1C4', 'ALDH3A1', 'ALDH3B2', 'ALOX15B', 'ALPI', 'ALPPL2', 'AMPD1', 'AMY1A', 'AMY1B', 'AMY1C', 'ANPEP', 'AQP10', 'AQP2', 'AQP9', 'ASPG', 'ATP4A', 'ATP4B']
```

## Cellule 28 — markdown

## 8. Final reaction set and GPR groups

Each reaction gets a **status** explaining whether it is kept, and why not:

| Status | Meaning |
|---|---|
| `no_gpr` | no gene associated; expression cannot inform it |
| `boundary` | exchange/demand/sink: a modelling device, not an enzyme |
| `transport` | only moves metabolites between compartments, converts nothing (dropped when `DROP_TRANSPORT=True`) |
| `genes_not_in_data` | GPR exists, but no complete enzyme can be formed from the genes present in the data |
| `kept` | used in the analysis |

Kept reactions with **the same gene-level rule** are merged into one **GPR group** (`GPR0000`, `GPR0001`, ...). Rules are compared after rewriting them as "OR of ANDs" and simplifying (explained in section 10), so that rules written differently but meaning the same thing, like `(PFKL and PFKM) or PFKM` and `PFKM`, end up in the same group. The column `gpr_or_of_ands` shows the simplified rule; `gpr_symbols` shows one of the original rules.
As explained in 1.3, this avoids information leakage when masking and avoids over-weighting duplicated reactions.
**All downstream work (graphs, masking, interpretation) should be done at group level.** The reaction table tells you which
reactions and subsystems each group represents.

## Cellule 29 — code

```python
rows, mapped_trees = [], {}
for r in model.reactions:
    raw = (r.gene_reaction_rule or "").strip()
    mapped = map_tree(parse_gpr(raw), gene_map, data_genes, ignore_ids) if raw else None   # restricted to genes in the data
    boundary = bool(r.boundary) or len(r.metabolites) == 1
    transport = is_transport(r)
    if not raw:                          status = "no_gpr"
    elif boundary:                       status = "boundary"
    elif transport and DROP_TRANSPORT:   status = "transport"
    elif mapped is None:                 status = "genes_not_in_data"
    else:                                status = "kept"
    mapped_trees[r.id] = mapped
    rows.append(dict(
        reaction_id=r.id, name=r.name, subsystem=str(r.subsystem or ""),
        gpr_raw=raw, gpr_symbols=canon(mapped) if mapped is not None else "",
        n_genes=len(genes_of(mapped)), is_boundary=boundary, is_transport=transport,
        status=status,
    ))
rxn = pd.DataFrame(rows)
print(rxn["status"].value_counts())

# One group per unique rule, compared in simplified OR-of-ANDs form, so that equivalent rules
# (e.g. '(PFKL and PFKM) or PFKM' and 'PFKM') end up in the SAME group
rxn["gpr_key"] = [dnf_key(mapped_trees[rid]) if st == "kept" else ""
                  for rid, st in zip(rxn["reaction_id"], rxn["status"])]
kept = rxn[rxn["status"] == "kept"]
key_to_gid = {k: f"GPR{i:04d}" for i, k in enumerate(sorted(kept["gpr_key"].unique()))}
rxn["gpr_group"] = rxn["gpr_key"].map(key_to_gid)

groups = (kept.groupby("gpr_key")
              .agg(gpr_symbols=("gpr_symbols", "first"),          # one of the original rules, for reading
                   reactions=("reaction_id", ";".join),
                   n_reactions=("reaction_id", "size"),
                   subsystems=("subsystem", lambda x: ";".join(sorted(set(x)))))
              .reset_index())
groups["group_id"] = groups["gpr_key"].map(key_to_gid)
group_trees = {key_to_gid[k]: mapped_trees[rid]
               for k, rid in kept.groupby("gpr_key")["reaction_id"].first().items()}
groups = groups.set_index("group_id").sort_index()
groups = groups.rename(columns={"gpr_key": "gpr_or_of_ands"})
# Genes = genes that actually matter after simplification
groups["genes"] = groups["gpr_or_of_ands"].map(
    lambda k: ";".join(sorted(set(re.findall(r"[^\s()]+", k)) - {"or", "and", "TREE:"})))
groups["n_genes"] = groups["genes"].str.count(";") + 1
groups["has_and"] = groups["gpr_or_of_ands"].str.contains(" and ")

print(f"\nKept reactions: {len(kept)} -> unique GPR groups: {len(groups)}")
print(f"Groups containing complexes (AND): {groups['has_and'].sum()}")

# Check: oxidative phosphorylation complexes must survive the mapping
oxphos = rxn[rxn["subsystem"].str.contains("Oxidative phosphorylation", case=False)]
print("\nOxidative phosphorylation reactions by status:")
print(oxphos["status"].value_counts())
display(oxphos[["reaction_id", "name", "status", "n_genes"]])
print("\nGroups representing the most reactions:")
display(groups.sort_values("n_reactions", ascending=False).head(10))
```

**Sortie :**
```text
status
no_gpr               4662
kept                 3341
transport            2323
genes_not_in_data     274
Name: count, dtype: int64

Kept reactions: 3341 -> unique GPR groups: 994
Groups containing complexes (AND): 73

Oxidative phosphorylation reactions by status:
status
kept                 7
genes_not_in_data    2
no_gpr               1
Name: count, dtype: int64
```

```text
      reaction_id                                                     name  \
1229         PPAm                                  Inorganic diphosphatase   
2742        G3PDm  Glycerol 3 phosphate dehydrogenase  FAD   mitochondrial   
5384      CYOOm2i                                                  CYOOm2i   
6509     FADH2ETC                Complex II reaction for respiratory chain   
7301          PPA                                  Inorganic diphosphatase   
8778      ATPS4mi                  ATP synthase (four protons for one ATP)   
8779   CYOR_u10mi                                               CYOR u10mi   
8781  NADH2_u10mi                                              NADH2 u10mi   
8782      CYOOm3i                                                  CYOOm3i   
9699        r0205     Sn-Glycerol-3-Phosphate: (Acceptor) 2-Oxidoreductase   

                 status  n_genes  
1229               kept        1  
2742             no_gpr        0  
5384  genes_not_in_data        0  
6509               kept        3  
7301               kept        2  
8778               kept       18  
8779               kept        9  
8781               kept       39  
8782  genes_not_in_data        0  
9699               kept        1
```

```text

Groups representing the most reactions:
```

```text
                                                         gpr_or_of_ands  \
group_id                                                                  
GPR0368                                         CPT1A or CPT1B or CPT1C   
GPR0152   ACSBG1 or ACSBG2 or ACSL1 or ACSL3 or ACSL4 or ACSL5 or ACSL6   
GPR0678                                                            LIPA   
GPR0914                                                           SOAT1   
GPR0669                                                            LCAT   
GPR0129               ACOT1 or ACOT2 or ACOT4 or ACOT6 or ACOT7 or BAAT   
GPR0829   PLA2G12A or PLA2G4A or PLA2G4B or PLA2G4E or PLA2G5 or PLA2G6   
GPR0349                                                           CMPK1   
GPR0145                                                  ACOX1 or ACOX3   
GPR0094                                         ACAA2 or HADHA or HADHB   

                                                            gpr_symbols  \
group_id                                                                  
GPR0368                                         CPT1A or CPT1B or CPT1C   
GPR0152   ACSBG1 or ACSBG2 or ACSL1 or ACSL3 or ACSL4 or ACSL5 or ACSL6   
GPR0678                                                            LIPA   
GPR0914                                                           SOAT1   
GPR0669                                                            LCAT   
GPR0129               ACOT1 or ACOT2 or ACOT4 or ACOT6 or ACOT7 or BAAT   
GPR0829   PLA2G12A or PLA2G4A or PLA2G4B or PLA2G4E or PLA2G5 or PLA2G6   
GPR0349                                                           CMPK1   
GPR0145                                                  ACOX1 or ACOX3   
GPR0094                                         ACAA2 or HADHA or HADHB   

                                                                                                                        reactions  \
group_id                                                                                                                            
GPR0368   C160CPT1;C161CPT1;C161CPT12;C180CPT1;C181CPT1;C204CPT1;C226CPT1;CLPNDCPT1;DCSPTN1CPT1;DLNLCGCPT1;EICOSTETCPT1;HPDCAC...   
GPR0152   HMR_0188;HMR_0200;HMR_0289;FACOAL1812;HMR_0267;HMR_0305;HMR_0319;HMR_0271;HMR_0393;HMR_0345;HMR_0381;HMR_0429;HMR_04...   
GPR0678   r1175;r1177;r1179;r1182;XOLEST182CEH;XOLEST226CEH;HMR_3695;HMR_3696;HMR_3703;HMR_3708;HMR_3709;HMR_3710;HMR_3712;HMR...   
GPR0914   r1164;r1167;r1170;HMR_3625;HMR_3626;HMR_3630;HMR_3636;HMR_3637;HMR_3639;HMR_3640;HMR_3644;HMR_3647;HMR_3650;HMR_3656...   
GPR0669   LCAT20e;LCAT22e;LCAT27e;LCAT29e;LCAT31e;LCAT33e;LCAT34e;LCAT36e;LCAT39e;LCAT42e;LCAT43e;LCAT44e;LCAT45e;LCAT46e;LCAT...   
GPR0129   FACOAE120;HMR_0206;HMR_0210;HMR_0214;HMR_0238;HMR_0246;HMR_0256;HMR_0302;HMR_0260;HMR_0306;HMR_0324;HMR_0268;HMR_027...   
GPR0829   PLA2_2;PCHOLOLE_HSPLA2;PEOLE_HSPLA2;PCHOLPALME_HSPLA2;PAILPALM_HSPLA2;PCHOL2LINL_HSPLA2;PE2LINL_HSPLA2;PCHOLN225_HSP...   
GPR0349   CYTK12;CYTK12n;CYTK13n;CYTK14;CYTK2n;CYTK5n;CPK1;CYTK6n;CYTK7;CYTK7n;CYTK8;CYTK8n;UMPK3;UMPK4;UMPK4n;UMPK5;UMPK6n;UM...   
GPR0145   ACOAO5p;ACOAO4p;r1448;r1449;r1450;RE1518X;RE1519X;RE1516X;HMR_1637;HMR_3057;HMR_3062;HMR_3070;HMR_3102;HMR_3321;HMR_...   
GPR0094   RE1531M;RE1534M;HMR_3114;KAT180_m;HMR_3185;HMR_3189;HMR_3193;HMR_3205;HMR_3225;HMR_3221;HMR_3229;HMR_3243;HMR_3247;R...   

          n_reactions  \
group_id                
GPR0368            92   
GPR0152            74   
GPR0678            59   
GPR0914            57   
GPR0669            55   
GPR0129            50   
GPR0829            49   
GPR0349            40   
GPR0145            30   
GPR0094            29   

                                                                          subsystems  \
group_id                                                                               
GPR0368                                                         Fatty acid oxidation   
GPR0152                                                         Fatty acid synthesis   
GPR0678                                         Cholesterol metabolism;Miscellaneous   
GPR0914                                         Cholesterol metabolism;Miscellaneous   
GPR0669   Cholesterol metabolism;Fatty acid oxidation;Glycerophospholipid metabolism   
GPR0129                                                         Fatty acid oxidation   
GPR0829                                               Glycerophospholipid metabolism   
GPR0349                                                   Nucleotide interconversion   
GPR0145                       Bile acid synthesis;Fatty acid oxidation;Miscellaneous   
GPR0094                                    Fatty acid oxidation;Fatty acid synthesis   

                                                   genes  n_genes  has_and  
group_id                                                                    
GPR0368                                CPT1A;CPT1B;CPT1C        3    False  
GPR0152      ACSBG1;ACSBG2;ACSL1;ACSL3;ACSL4;ACSL5;ACSL6        7    False  
GPR0678                                             LIPA        1    False  
GPR0914                                            SOAT1        1    False  
GPR0669                                             LCAT        1    False  
GPR0129               ACOT1;ACOT2;ACOT4;ACOT6;ACOT7;BAAT        6    False  
GPR0829   PLA2G12A;PLA2G4A;PLA2G4B;PLA2G4E;PLA2G5;PLA2G6        6    False  
GPR0349                                            CMPK1        1    False  
GPR0145                                      ACOX1;ACOX3        2    False  
GPR0094                                ACAA2;HADHA;HADHB        3    False
```

## Cellule 30 — markdown

## 9. Reference: a fixed AND = min, OR = max score per reaction group

**What happens.** For each cell and each GPR group we evaluate the rule on the cell's (log) expression with a **fixed**
convention: minimum over the subunits of a complex, maximum over alternative enzymes. Example: for `(A and B) or C`, the
value is `max(min(A, B), C)`. The result is a matrix **cells × GPR groups**.

**Why this is only a reference.** min and max are rigid: one missed measurement (dropout) in one subunit sets the whole
complex to 0, and the single most expressed isoenzyme decides an OR alone. Your model replaces these fixed rules with
**learnable** AND/OR operations (section 10). If the model learns a "hard" minimum and puts all weight on the best
isoenzyme, it recovers exactly these numbers, so min/max is a special case of what the model can learn.
This file is a **reference** ("GPR without learning"): used for the sanity check of section 11 and to compare with what the model learns.

**How to interpret it.** A value is *"how well the genes needed for this reaction are expressed in this cell"*.
It is **not** reaction activity and **not** flux.

**Coverage.** Groups that are non-zero in fewer than `MIN_CELL_FRAC_GROUP` of cells are flagged (`passes_coverage = False`):
they are 0 almost everywhere with this fixed rule. Use only covered groups when working with these fixed scores. The network of section 10 keeps
**all** groups: for a large complex (complex I has ~40 subunits) one missed subunit makes the minimum 0, so the fixed rule
wrongly looks "off" in most cells; the learnable soft-minimum is designed to cope with exactly this.

## Cellule 31 — code

```python
X = adata.X if isinstance(adata.X, np.ndarray) else adata.X.toarray()
gidx = {g: i for i, g in enumerate(adata.var_names)}

def eval_tree(node):
    """Evaluate a GPR tree for all cells at once: AND -> min, OR -> max."""
    if isinstance(node, str):
        return X[:, gidx[node]]
    op, args = node
    vals = np.column_stack([eval_tree(a) for a in args])
    return vals.min(axis=1) if op == "and" else vals.max(axis=1)

G = np.column_stack([eval_tree(group_trees[g]) for g in groups.index]).astype(np.float32)

gs = sc.AnnData(X=G, obs=adata.obs.copy(), var=groups.copy())
gs.var["frac_cells_nonzero"] = (G > 0).mean(axis=0)
gs.var["passes_coverage"] = gs.var["frac_cells_nonzero"] >= MIN_CELL_FRAC_GROUP
print(f"GPR groups: {gs.n_vars}, passing coverage: {gs.var['passes_coverage'].sum()}")

gpr_genes = set().union(*(genes_of(t) for t in group_trees.values()))
adata.var["in_gpr"] = adata.var_names.isin(gpr_genes)
print("Genes used in GPR groups:", len(gpr_genes))
```

**Sortie :**
```text
GPR groups: 994, passing coverage: 897
Genes used in GPR groups: 1289
```

## Cellule 32 — markdown

## 10. The GPR network: wiring for your model

This section turns the GPR rules into the **structure of the first layers of your neural network**.

### Step 1: rewrite every rule as "OR of ANDs"
GPR rules can be nested, e.g. `A and (B or C)`. To get a network with always the same two layers, every rule is rewritten
as a list of **alternatives**, where each alternative is a set of genes that must all be present (an AND-term):

| Original rule | Rewritten as OR of AND-terms | Meaning |
|---|---|---|
| `C` | {C} | one enzyme, one gene |
| `CPT1A or CPT1B or CPT1C` | {CPT1A} or {CPT1B} or {CPT1C} | three alternative enzymes |
| `(A and B) or C` | {A, B} or {C} | a complex, or an alternative enzyme |
| `A and (B or C)` | {A, B} or {A, C} | A always needed, with either B or C |
| `(A and B) or A` | {A} | the complex adds nothing: A alone is enough |

This rewriting does not change the meaning of the rule (the code checks it below: min/max on the rewritten form gives exactly
the numbers of section 9). The last line shows a simplification ("absorption"): an alternative that contains another one is
redundant. A few deeply nested rules would expand into hundreds of alternatives; groups above `MAX_TERMS_PER_GROUP` are left out.

### Step 2: the network
```
genes (~1,200)  --G2T-->  AND-terms (complexes or single genes)  --T2R-->  reaction groups (~1,000)
```
- **Term** = one AND-term = one enzyme: either a single gene, or a complex of several genes. Identical terms used by several
  reactions are the same node (the same enzyme serves several reactions).
- **`G2T`** (genes × terms, 0/1): `G2T[g, t] = 1` if gene g is a subunit of term t.
- **`T2R`** (terms × groups, 0/1): `T2R[t, r] = 1` if term t is one of the alternative enzymes of reaction group r.
- **`G2R = G2T · T2R > 0`** (genes × groups): which genes a reaction group depends on. Use it for **masking**: to hide group r,
  hide all genes g with `G2R[g, r] = 1`.

### How your layers use these matrices (conceptually)
- **Soft minimum and soft maximum.** A hard minimum takes only the smallest value: for subunits (5, 4, 0) it gives 0, so one
  missed measurement switches the whole complex off. A **soft minimum** is a weighted average that gives more weight to the
  smaller values: `softmin(x) = sum_g p_g * x_g` with `p = softmax(-x / tau)`. With subunits (5, 4, 0) and `tau = 2` the weights
  are about (0.07, 0.11, 0.82) and the result is about 0.8: still dominated by the weakest subunit, but not forced to 0.
  The **temperature** `tau` controls how extreme it is: small `tau` → true minimum, large `tau` → plain average.
  The **soft maximum** is the mirror image: `p = softmax(+x / tau)`, more weight to the larger values (small `tau` → true maximum).
  Avoid the log-sum-exp form `-tau * log(sum exp(-x/tau))`: it is always *below* the minimum, so it does not help with dropouts.
- **AND layer** (one output per term): soft minimum over the genes of the term (genes with `G2T[g,t] = 1`), with a learnable
  `tau_t > 0` per term and a learnable scale per gene→term edge (genes have different expression ranges).
  A term with one gene simply passes that gene through (scaled).
- **OR layer** (one output per reaction group): soft maximum over its alternative terms (terms with `T2R[t,r] = 1`), with a
  learnable `tau_r` and a learnable bias per alternative, so the model can also learn that one isoenzyme matters more.
  With small `tau` and zero biases this is the fixed max of section 9.
- Then a normal dense encoder (groups → embedding) and a dense decoder (embedding → genes).

### The control: randomly rewired networks
`gpr_net_gene_to_term_permuted_seed*.npz` are the same `G2T` with the **gene identities shuffled** (rows permuted).
Every term keeps its size, every reaction keeps its number of alternatives, the network has exactly the same shape and number
of parameters, but the genes are wrong. Train the same model on it: if it performs as well as the real network, the benefit
does not come from the biology of the GPRs.

## Cellule 33 — code

```python
# All reaction groups enter the network. The min/max coverage filter is NOT used here: for a large complex
# (e.g. complex I, ~40 subunits) one missed subunit makes the minimum 0, so the fixed rule looks "off" in most cells.
# Handling this is exactly the job of the learnable soft-minimum.
covered = gs.var_names.tolist()

big = gs.var[gs.var["n_genes"] >= 10].sort_values("n_genes", ascending=False)
print("Large GPR groups (>= 10 genes): fraction of cells with min/max score > 0")
display(big[["gpr_symbols", "n_genes", "frac_cells_nonzero", "passes_coverage", "subsystems"]].head(10))
dnf, too_complex = {}, []
for g in covered:
    terms = to_dnf(group_trees[g])
    terms = simplify_terms(terms) if terms is not None else None
    if terms is None or len(terms) > MAX_TERMS_PER_GROUP:
        too_complex.append(g)
    else:
        dnf[g] = terms
print(f"Reaction groups: {len(covered)} -> in network: {len(dnf)}, left out (too many alternatives): {len(too_complex)}")
if too_complex:
    display(groups.loc[too_complex, ["gpr_symbols", "n_reactions", "subsystems"]])

net_groups = list(dnf.keys())
net_terms = sorted({t for ts in dnf.values() for t in ts}, key=lambda t: (len(t), sorted(t)))
net_genes = sorted({g for t in net_terms for g in t})
term_idx = {t: i for i, t in enumerate(net_terms)}
gene_idx_net = {g: i for i, g in enumerate(net_genes)}

def binary(rows, cols, shape):
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=shape)

pairs = [(gene_idx_net[g], term_idx[t]) for t in net_terms for g in t]
G2T = binary([p[0] for p in pairs], [p[1] for p in pairs], (len(net_genes), len(net_terms)))
pairs = [(term_idx[t], j) for j, g in enumerate(net_groups) for t in dnf[g]]
T2R = binary([p[0] for p in pairs], [p[1] for p in pairs], (len(net_terms), len(net_groups)))
G2R = ((G2T @ T2R) > 0).astype(np.float32)

term_size = np.asarray(G2T.sum(axis=0)).ravel()
alt_per_group = np.asarray(T2R.sum(axis=0)).ravel()
print(f"\nNetwork: {len(net_genes)} genes -> {len(net_terms)} AND-terms -> {len(net_groups)} reaction groups")
print(f"  single-gene terms: {(term_size == 1).sum()},  complexes (>=2 genes): {(term_size > 1).sum()},  largest complex: {int(term_size.max())} genes")
print(f"  alternatives per group: median {np.median(alt_per_group):.0f}, max {int(alt_per_group.max())}")
print(f"  groups using a single enzyme: {(alt_per_group == 1).sum()}")

# Show a few rewritten rules containing complexes
print("\nExamples (original rule -> OR of AND-terms):")
for g in [g for g in net_groups if groups.loc[g, "has_and"]][:5]:
    alts = " | ".join("{" + ", ".join(sorted(t)) + "}" for t in dnf[g])
    print(f"  {g}: {groups.loc[g, 'gpr_symbols'][:70]}\n      -> {alts[:150]}")
```

**Sortie :**
```text
Large GPR groups (>= 10 genes): fraction of cells with min/max score > 0
```

```text
                                                                                                                      gpr_symbols  \
group_id                                                                                                                            
GPR0241   ALG1L or ALG1L2 or B3GALNT2 or B3GALT1 or B3GALT2 or B3GALT5 or B3GALTL or B3GNT2 or B3GNT4 or B3GNT5 or B3GNT6 or B...   
GPR0055   (NDUFA1 and NDUFA10 and NDUFA11 and NDUFA12 and NDUFA13 and NDUFA2 and NDUFA3 and NDUFA4 and NDUFA5 and NDUFA6 and N...   
GPR0378   CTDSPL2 or DUSP11 or FIG4 or INPP5F or INPPL1 or LPPR5 or MDP1 or MTMR1 or MTMR14 or MTMR2 or MTMR6 or MTMR7 or MTMR...   
GPR0268   ASH1L or DOT1L or EHMT1 or EHMT2 or MLL or MLL3 or MLL5 or NSD1 or SETD1A or SETD1B or SETD2 or SETD7 or SETD8 or SE...   
GPR0181   ADH5 or AKR1B10 or AKR1B15 or AKR1C1 or BDH2 or CBR4 or CTBP1 or DHRS2 or HSD11B1L or HSD11B2 or HSD17B11 or HSD17B1...   
GPR0017   ((ATP5F1 and ATP5G1 and ATP5H and ATP5I and ATP5J and ATP5J2 and ATP5L and NSF) or (ATP5F1 and ATP5G2 and ATP5H and ...   
GPR0386   CYP19A1 or CYP1A2 or CYP1B1 or CYP2A6 or CYP2B6 or CYP2C8 or CYP2D6 or CYP2E1 or CYP2F1 or CYP2J2 or CYP2U1 or CYP3A...   
GPR0387   CYP19A1 or CYP1A2 or CYP1B1 or CYP2A6 or CYP2B6 or CYP2C8 or CYP2D6 or CYP2E1 or CYP2F1 or CYP2J2 or CYP3A4 or CYP3A...   
GPR0787   PDE10A or PDE11A or PDE1A or PDE1B or PDE1C or PDE2A or PDE3A or PDE3B or PDE4A or PDE4B or PDE4C or PDE4D or PDE7A ...   
GPR0526   GALNT1 or GALNT10 or GALNT11 or GALNT12 or GALNT13 or GALNT14 or GALNT15 or GALNT2 or GALNT3 or GALNT4 or GALNT5 or ...   

          n_genes  frac_cells_nonzero  passes_coverage  \
group_id                                                 
GPR0241        45            1.000000             True   
GPR0055        38            0.005246            False   
GPR0378        26            0.999854             True   
GPR0268        23            1.000000             True   
GPR0181        21            0.995046             True   
GPR0017        18            0.011365            False   
GPR0386        17            0.939677             True   
GPR0387        16            0.925834             True   
GPR0787        16            0.998834             True   
GPR0526        15            0.983972             True   

                                                                                               subsystems  
group_id                                                                                                   
GPR0241                                                                           Sphingolipid metabolism  
GPR0055                                                                         Oxidative phosphorylation  
GPR0378                                                                     Inositol phosphate metabolism  
GPR0268                                                                                 Lysine metabolism  
GPR0181                                                                             Propanoate metabolism  
GPR0017                                                                         Oxidative phosphorylation  
GPR0386   Androgen and estrogen synthesis and metabolism;Arachidonic acid metabolism;Linoleate metabolism  
GPR0387                                                    Androgen and estrogen synthesis and metabolism  
GPR0787                                                                        Nucleotide interconversion  
GPR0526                                                                               O-glycan metabolism
```

```text
Reaction groups: 994 -> in network: 994, left out (too many alternatives): 0

Network: 1284 genes -> 1233 AND-terms -> 994 reaction groups
  single-gene terms: 1149,  complexes (>=2 genes): 84,  largest complex: 38 genes
  alternatives per group: median 1, max 45
  groups using a single enzyme: 585

Examples (original rule -> OR of AND-terms):
  GPR0000: ACAA1 and ACOX1 and EHHADH and HSD17B4
      -> {ACAA1, ACOX1, EHHADH, HSD17B4}
  GPR0001: (ACAA1 and ACOX1 and EHHADH) or (ACAA1 and ACOX1 and HSD17B4)
      -> {ACAA1, ACOX1, EHHADH} | {ACAA1, ACOX1, HSD17B4}
  GPR0002: ACAA1 and ACOX3 and EHHADH and HSD17B4
      -> {ACAA1, ACOX3, EHHADH, HSD17B4}
  GPR0003: ACAA1 and EHHADH and HSD17B4
      -> {ACAA1, EHHADH, HSD17B4}
  GPR0004: (ACAA1 and HADHB) or (ACAA2 and HADHB)
      -> {ACAA1, HADHB} | {ACAA2, HADHB}
```

## Cellule 34 — code

```python
# Check: the rewritten network with min (AND) and max (OR) must reproduce section 9 exactly
Xn = X[:, [gidx[g] for g in net_genes]]                      # cells x network genes
term_min = np.column_stack([Xn[:, [gene_idx_net[g] for g in t]].min(axis=1) for t in net_terms])
T2R_csc = T2R.tocsc()
group_max = np.column_stack([term_min[:, T2R_csc[:, j].indices].max(axis=1) for j in range(len(net_groups))])
ref = gs[:, net_groups].X
print("Network (min/max) == section 9 scores:", np.allclose(group_max, ref))
```

**Sortie :**
```text
Network (min/max) == section 9 scores: True
```

## Cellule 35 — code

```python
# Randomly rewired controls: shuffle gene identities (rows of G2T), same shape and sizes
perm_files = []
for seed in (0, 1, 2):
    perm = np.random.default_rng(seed).permutation(G2T.shape[0])
    G2T_perm = G2T[perm, :]
    f = OUT_DIR / f"gpr_net_gene_to_term_permuted_seed{seed}.npz"
    sparse.save_npz(f, G2T_perm.tocsr())
    perm_files.append(f.name)
    same = (G2T_perm != G2T).nnz == 0
    print(f"seed {seed}: term sizes preserved: {np.array_equal(np.asarray(G2T_perm.sum(0)).ravel(), term_size)}, identical to real: {same}")

# Save the real network
sparse.save_npz(OUT_DIR / "gpr_net_gene_to_term.npz", G2T)
sparse.save_npz(OUT_DIR / "gpr_net_term_to_group.npz", T2R)
pd.Series(net_genes, name="gene").to_csv(OUT_DIR / "gpr_net_genes.tsv", sep="\t", index=False)
pd.DataFrame({
    "term_id": [f"T{i:04d}" for i in range(len(net_terms))],
    "genes": [";".join(sorted(t)) for t in net_terms],
    "n_genes": [len(t) for t in net_terms],
    "is_complex": [len(t) > 1 for t in net_terms],
}).to_csv(OUT_DIR / "gpr_net_terms.tsv", sep="\t", index=False)
groups.loc[net_groups].assign(n_alternatives=alt_per_group.astype(int)).to_csv(
    OUT_DIR / "gpr_net_groups.tsv", sep="\t")

adata.var["in_network"] = adata.var_names.isin(set(net_genes))
print("\nSaved network files; genes in network:", int(adata.var["in_network"].sum()))
```

**Sortie :**
```text
seed 0: term sizes preserved: True, identical to real: False
seed 1: term sizes preserved: True, identical to real: False
seed 2: term sizes preserved: True, identical to real: False

Saved network files; genes in network: 1284
```

## Cellule 36 — markdown

## 11. Sanity checks: does the prepared data make biological sense?

Before handing data to a model, check that it behaves as expected. Three checks:

**1. Cells per tumour and state.** Tumours differ a lot in their state composition (the paper links this to genetic drivers
such as EGFR, PDGFRA, CDK4 amplifications). This also warns you about the **patient effect**: cells from the same tumour share
genetics and environment, so any embedding tends to group cells by patient. Many tumours are dominated by one state (almost
only NPC-like, or only AC-like), so **patient and state are partly confounded**: an embedding that simply separates tumours
already gets a decent agreement with the state labels. Therefore also compute metrics **within each tumour** (tumours with at
least two states represented by enough cells) and report patient mixing. Exclude tiny tumours (a handful of cells) from
per-tumour metrics.

**2. Cycling per state.** Proliferation is spread across states (more in NPC/OPC-like). If your clusters match cycling
status much better than states, the embedding mostly captures the cell cycle.

**3. A biological positive control.** MES2-like cells are linked to hypoxia. Under low oxygen cells rely more on glycolysis,
so reaction groups of glycolytic enzymes (and related ones such as lactate dehydrogenase) should be among those most
correlated with the MES2 score. If nothing metabolic appears at the top, something is wrong upstream.

## Cellule 37 — code

```python
print("Cells per tumour and state:")
display(pd.crosstab(adata.obs["patient"], adata.obs["state4"]))

print("Fraction of cycling cells per state:")
display(pd.crosstab(adata.obs["state4"], adata.obs["cycling"], normalize="index").round(2))

# Positive control: reaction groups most correlated with the hypoxia-associated MES2 program
cov = gs[gs.obs["has_state_label"].values, gs.var["passes_coverage"].values]   # labelled cells only (no NaN)
y = cov.obs["score_MES2"].values
r = pd.Series([np.corrcoef(cov.X[:, j], y)[0, 1] for j in range(cov.n_vars)], index=cov.var_names)
top = r.sort_values(ascending=False).head(15)
display(pd.DataFrame({"r_with_MES2": top.round(2),
                      "gpr": cov.var.loc[top.index, "gpr_symbols"],
                      "subsystems": cov.var.loc[top.index, "subsystems"]}))
```

**Sortie :**
```text
Cells per tumour and state:
```

```text
state4    AC  MES  NPC  OPC
patient                    
BT1160     1    4  263   67
BT1187     1    6    1    0
BT749      0    9   99  207
BT771     30  203   71   24
BT786      2   12   31  164
BT830     69  151    0    0
BT920     29  188   63    8
MGH100    69   54   63   23
MGH101   104   47    1    1
MGH102     6    3  122   32
MGH104   244  109    1    1
MGH105   186  172   29    9
MGH106    44   81   11    0
MGH110     9   28  150  114
MGH113   113   36   31   34
MGH115    83   72    3    2
MGH121   157   58   55   22
MGH122     2   24   92   82
MGH124    15   22  210   80
MGH125    15    1  288   28
MGH128    15   60   84    0
MGH129   122   32   34    2
MGH136    14   14   87  114
MGH143   214   27   30    2
MGH151    57    1   48   15
MGH152    52   98   74    4
MGH66    276  102   45   12
```

```text
Fraction of cycling cells per state:
```

```text
cycling  False  True 
state4               
AC        0.86   0.14
MES       0.87   0.13
NPC       0.77   0.23
OPC       0.74   0.26
```

```text
          r_with_MES2                                        gpr  \
group_id                                                           
GPR0735          0.49                                      NAMPT   
GPR0774          0.48                             P4HA1 or P4HA2   
GPR0237          0.44                    ALDOA or ALDOB or ALDOC   
GPR0703          0.43                               MIA3 or PGK1   
GPR0530          0.40                            GAPDH or GAPDHS   
GPR0310          0.37  CA12 or CA13 or CA14 or CA2 or CA3 or CA9   
GPR0473          0.37                       ENO1 or ENO2 or ENO3   
GPR0583          0.37                                        GPI   
GPR0826          0.34                                PKLR or PKM   
GPR0827          0.34                                        PKM   
GPR0794          0.33       PFKFB1 or PFKFB2 or PFKFB3 or PFKFB4   
GPR0311          0.32  CA12 or CA13 or CA14 or CA2 or CA8 or CA9   
GPR0916          0.32                                       SOD2   
GPR0535          0.32                                       GBE1   
GPR0679          0.31                                      LOXL2   

                                                                                                                       subsystems  
group_id                                                                                                                           
GPR0735                                                                                                            NAD metabolism  
GPR0774                                                                                           Arginine and proline metabolism  
GPR0237   Fructose and mannose metabolism;Galactose metabolism;Glycolysis/gluconeogenesis;Glyoxylate and dicarboxylate metabol...  
GPR0703                                                                                                Glycolysis/gluconeogenesis  
GPR0530                                                                                                Glycolysis/gluconeogenesis  
GPR0310                                                                                                             Miscellaneous  
GPR0473                                                                                                Glycolysis/gluconeogenesis  
GPR0583                                                                                                Glycolysis/gluconeogenesis  
GPR0826                                                                                                Glycolysis/gluconeogenesis  
GPR0827                                                                                                      Pyrimidine synthesis  
GPR0794                                                                                           Fructose and mannose metabolism  
GPR0311                                                                                                             Miscellaneous  
GPR0916                                                                                                        ROS detoxification  
GPR0535                                                                                             Starch and sucrose metabolism  
GPR0679                                                                                                      Fatty acid synthesis
```

## Cellule 38 — markdown

## 12. Saving the prepared files

| File | Contents | Typical use |
|---|---|---|
| `neftel_ss2_malignant.h5ad` | **main dataset**: malignant cells × filtered genes, log2(TPM/10+1). `obs`: labels and covariates; `var`: `highly_variable`, `in_gpr`, `in_network` | model input, baselines 1–2 |
| `gpr_net_gene_to_term.npz` | `G2T`, genes × AND-terms (0/1, sparse) | AND layer wiring |
| `gpr_net_term_to_group.npz` | `T2R`, AND-terms × reaction groups (0/1, sparse) | OR layer wiring |
| `gpr_net_genes.tsv` | the order of genes = rows of `G2T` | select model input columns in this order |
| `gpr_net_terms.tsv` | the order of terms = columns of `G2T`: genes, size, complex or not | interpretation |
| `gpr_net_groups.tsv` | the order of groups = columns of `T2R`: rule, genes, reactions, subsystems | interpretation of reaction nodes |
| `gpr_net_gene_to_term_permuted_seed{0,1,2}.npz` | randomly rewired `G2T` | **control experiment** |
| `neftel_ss2_gpr_group_scores.h5ad` | cells × reaction groups with fixed min/max | reference, sanity checks |
| `recon3d_reactions_gpr.tsv` | every Recon3D reaction: rule, group, kept or why not | traceability |
| `recon3d_gpr_groups.tsv`, `recon3d_gpr_group_trees.json` | all groups (also uncovered), with their AND/OR tree | reference |

## Cellule 39 — code

```python
def tree_to_json(node):
    """Convert a GPR tree to a JSON-friendly nested dict."""
    if isinstance(node, str):
        return node
    return {"op": node[0], "args": [tree_to_json(a) for a in node[1]]}

adata.uns["prep"] = dict(source="Neftel et al. 2019, Smart-seq2, malignant cells",
                         expr_scale="log2(TPM/10+1)", pure_margin=PURE_MARGIN,
                         labels_note="state4/state6 are for evaluation only")
adata.write_h5ad(OUT_DIR / "neftel_ss2_malignant.h5ad")
gs.write_h5ad(OUT_DIR / "neftel_ss2_gpr_group_scores.h5ad")
rxn.to_csv(OUT_DIR / "recon3d_reactions_gpr.tsv", sep="\t", index=False)
groups.to_csv(OUT_DIR / "recon3d_gpr_groups.tsv", sep="\t")
with open(OUT_DIR / "recon3d_gpr_group_trees.json", "w") as f:
    json.dump({g: tree_to_json(t) for g, t in group_trees.items()}, f, indent=1)
for p in sorted(OUT_DIR.iterdir()):
    print(f"{p.name:50s} {p.stat().st_size/1e6:8.2f} MB")
```

**Sortie :**
```text
gpr_net_gene_to_term.npz                               0.01 MB
gpr_net_gene_to_term_permuted_seed0.npz                0.01 MB
gpr_net_gene_to_term_permuted_seed1.npz                0.01 MB
gpr_net_gene_to_term_permuted_seed2.npz                0.01 MB
gpr_net_genes.tsv                                      0.01 MB
gpr_net_groups.tsv                                     0.13 MB
gpr_net_term_to_group.npz                              0.01 MB
gpr_net_terms.tsv                                      0.03 MB
neftel_ss2_gpr_group_scores.h5ad                      28.52 MB
neftel_ss2_malignant.h5ad                            487.18 MB
recon3d_gpr_group_trees.json                           0.06 MB
recon3d_gpr_groups.tsv                                 0.13 MB
recon3d_reactions_gpr.tsv                              1.48 MB
```

## Cellule 40 — markdown

## 13. Quick start for students: what you receive and what it looks like

### The main dataset: `neftel_ss2_malignant.h5ad`
A table with **one row per cancer cell** (6,863 cells from 28 tumours) and **one column per gene** (log expression).
Attached to it, per cell (`obs`) and per gene (`var`):

| `obs` column | Meaning | Use |
|---|---|---|
| `patient` | tumour of origin | patient mixing; **never** a model input |
| `age_group` | adult / paediatric | stratify if needed |
| `score_MES1` ... `score_NPC2` | the 6 meta-module scores of the paper | evaluation, interpretation |
| `state4` | MES / AC / OPC / NPC (highest score) | **main evaluation label** |
| `state6` | the 6 meta-modules | finer evaluation label |
| `has_state_label` | cell has scores in the metadata | **evaluate only on `True`** |
| `state4_margin`, `is_pure` | how clear-cut the state is; pure = margin ≥ 0.5 | report metrics also on pure cells |
| `G1S`, `G2M`, `cycling` | cell-cycle scores, dividing or not | check the cell-cycle confounder |

| `var` column | Meaning |
|---|---|
| `highly_variable` | 2,000 most variable genes (optional, standard pipeline) |
| `in_gpr` | gene used in at least one reaction group (**baseline**) |
| `in_network` | gene used in the GPR network (model input) |

### The network: `gpr_net_*`
Genes (rows of `G2T`, order in `gpr_net_genes.tsv`) → AND-terms → reaction groups (columns of `T2R`). Model input for a
cell = its expression of `gpr_net_genes.tsv`, **in that order**.

### Which data for which task
| Task | Data |
|---|---|
| **Baseline** (no GPR at all): PCA + clustering + pathway enrichment | main dataset, genes with `var["in_gpr"] == True`; pathways of each gene in `recon3d_gpr_groups.tsv` |
| **Model**: GPR-wired masked autoencoder | main dataset, genes of `gpr_net_genes.tsv` (in that order) + `G2T`, `T2R` |
| **Control**: same model, rewired network | as the model, with `G2T` replaced by `gpr_net_gene_to_term_permuted_seed*.npz` |
| Evaluation (both) | `obs` only: `state4`, `state6`, `has_state_label`, `is_pure`, `patient`, `cycling` |

The fixed min/max scores (`neftel_ss2_gpr_group_scores.h5ad`) are a reference only, e.g. for the sanity check of section 11.

**Practical pitfall with sparse matrices.** `G2T` and `T2R` are saved in CSR format (fast row access). To get the genes of
term `t` (a column), first convert: `G2T.tocsc()[:, t].indices`. Taking `.indices` of a column slice of a CSR matrix silently
returns the wrong numbers.

The cell below reloads everything and prints the actual shapes.

## Cellule 41 — code

```python
A = sc.read_h5ad(OUT_DIR / "neftel_ss2_malignant.h5ad")
Gs = sc.read_h5ad(OUT_DIR / "neftel_ss2_gpr_group_scores.h5ad")
G2T_l = sparse.load_npz(OUT_DIR / "gpr_net_gene_to_term.npz")
T2R_l = sparse.load_npz(OUT_DIR / "gpr_net_term_to_group.npz")
genes_l = pd.read_csv(OUT_DIR / "gpr_net_genes.tsv", sep="\t")["gene"].tolist()
groups_l = pd.read_csv(OUT_DIR / "gpr_net_groups.tsv", sep="\t", index_col=0)

print("=== Main dataset ===")
print(f"cells x genes: {A.shape}")
print(f"  tumours: {A.obs['patient'].nunique()},  labelled cells: {int(A.obs['has_state_label'].sum())},  "
      f"pure cells: {int(A.obs['is_pure'].sum())},  cycling: {A.obs['cycling'].mean():.1%}")
print("  state4 counts:", A.obs["state4"].value_counts().to_dict())
print(f"  highly_variable: {int(A.var['highly_variable'].sum())},  in_gpr: {int(A.var['in_gpr'].sum())},  "
      f"in_network: {int(A.var['in_network'].sum())}")

print("\n=== GPR network ===")
print(f"G2T (genes x terms):  {G2T_l.shape},  T2R (terms x groups): {T2R_l.shape}")
X_model = A[:, genes_l].X
print(f"model input (cells x network genes): {X_model.shape}")
print(f"all network genes present in the main dataset: {set(genes_l) <= set(A.var_names)}")

print("\n=== Fixed min/max scores (reference) ===")
print(f"cells x groups: {Gs.shape}, covered: {int(Gs.var['passes_coverage'].sum())}")
print(f"same cells, same order as main dataset: {bool((A.obs_names == Gs.obs_names).all())}")
display(A.obs.head())
```

**Sortie :**
```text
=== Main dataset ===
cells x genes: (6863, 17666)
  tumours: 28,  labelled cells: 6576,  pure cells: 4294,  cycling: 17.8%
  state4 counts: {'NPC': 1986, 'AC': 1929, 'MES': 1614, 'OPC': 1047}
  highly_variable: 2000,  in_gpr: 1289,  in_network: 1284

=== GPR network ===
G2T (genes x terms):  (1284, 1233),  T2R (terms x groups): (1233, 994)
model input (cells x network genes): (6863, 1284)
all network genes present in the main dataset: True

=== Fixed min/max scores (reference) ===
cells x groups: (6863, 994), covered: 897
same cells, same order as main dataset: True
```

```text
              patient age_group  score_MES1  score_MES2  score_AC  score_OPC  \
MGH100-P5-A01  MGH100     Adult    0.292177   -0.235211  2.234406   0.410103   
MGH100-P5-A03  MGH100     Adult   -1.253649   -0.646138 -0.647608   0.888222   
MGH100-P5-A04  MGH100     Adult   -0.073999    2.257335 -1.143627  -1.465345   
MGH100-P5-A06  MGH100     Adult   -0.548721   -0.557506 -0.799968   0.448710   
MGH100-P5-A07  MGH100     Adult    0.299334    0.506109 -0.384538  -0.966396   

               score_NPC1  score_NPC2  has_state_label state6 state4  \
MGH100-P5-A01   -0.531071   -0.843401             True     AC     AC   
MGH100-P5-A03    0.812496   -0.188600             True    OPC    OPC   
MGH100-P5-A04   -1.720489   -0.859115             True   MES2    MES   
MGH100-P5-A06    0.418596   -0.143202             True    OPC    OPC   
MGH100-P5-A07   -1.203578   -0.379412             True   MES2    MES   

               state4_margin  is_pure       G1S       G2M  cycling  
MGH100-P5-A01       1.824303     True -0.971653 -0.308114    False  
MGH100-P5-A03       0.075726    False  3.604101  1.571379     True  
MGH100-P5-A04       3.116449     True -0.339477 -0.322820    False  
MGH100-P5-A06       0.030114    False  3.042423  0.881796     True  
MGH100-P5-A07       0.885520     True -1.008384 -0.341582    False
```
