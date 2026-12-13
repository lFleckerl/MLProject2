"""Parsing and rewriting of gene-protein-reaction (GPR) rules.

A GPR rule such as ``(A and B) or C`` is parsed into a tree whose nodes are

    * a gene (``str``),
    * ``("and", [children])``: enzyme complex, all subunits are required,
    * ``("or", [children])``: alternative enzymes (isoenzymes).

The functions below map model gene IDs to the symbols used in the expression data,
simplify the trees and rewrite them as an "OR of ANDs" (disjunctive normal form, DNF),
which is the two-level structure used for the first layers of the network.

Used by ``01_prepare_data.ipynb``.
"""
import re

#: Maximum number of AND-terms a single rule may expand into (larger rules are left out of the network).
DEFAULT_MAX_TERMS = 256

#: Sentinel for genes treated as "always present" (mtDNA subunits missing from the data).
IGNORE = "__ALWAYS_PRESENT__"

# A GPR string is split into tokens: '(', ')', 'and', 'or', and gene IDs
TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")


# --------------------------------------------------------------------------- identifiers
def base_gene_id(gid):
    """Strip the transcript suffix: '26_AT1' (BiGG style) or '26.1' (VMH style) -> '26' (Entrez ID)."""
    return re.sub(r"(_AT\d+|\.\d+)$", "", str(gid))


def met_base(m):
    """Metabolite ID without its compartment suffix: 'glc__D_c' -> 'glc__D', 'glc_D[c]' -> 'glc_D'."""
    return re.sub(r"(\[[^\]]+\]|_[a-z0-9]{1,2})$", "", m.id)


def is_transport(r):
    """True if the cobra reaction ``r`` is a (pure) transport.

    A reaction is a pure transport if it only MOVES metabolites between compartments: after
    ignoring compartments, nothing is chemically converted (e.g. glc_e -> glc_c, or
    glc_e + h_e -> glc_c + h_c). Enzymes that convert metabolites AND pump protons across a membrane
    (respiratory complexes I, III, IV, ATP synthase) are NOT transport.
    Reactions whose subsystem is annotated as transport are also flagged.
    """
    if "transport" in str(r.subsystem or "").lower():
        return True
    if len({m.compartment for m in r.metabolites}) < 2:
        return False
    net = {}
    for m, coef in r.metabolites.items():
        b = met_base(m)
        net[b] = net.get(b, 0.0) + coef
    return all(abs(v) < 1e-9 for v in net.values())


# --------------------------------------------------------------------------- parsing
def parse_gpr(rule):
    """Parse a GPR string into a tree: gene str | ('and', [..]) | ('or', [..]). Empty rule -> None.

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
        t = toks[pos]
        pos += 1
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
    """All genes appearing in a GPR tree (empty set for None)."""
    if node is None:
        return set()
    if isinstance(node, str):
        return {node}
    return set().union(*(genes_of(a) for a in node[1]))


def tree_to_json(node):
    """Convert a GPR tree to a JSON-friendly nested dict."""
    if isinstance(node, str):
        return node
    return {"op": node[0], "args": [tree_to_json(a) for a in node[1]]}


# --------------------------------------------------------------------------- mapping to data genes
def _map_tree(node, mapping, allowed=None, ignore=frozenset()):
    """Rename leaves with ``mapping`` (model ID -> symbol) and simplify the tree.

    Leaves that map to None, or to a symbol not in ``allowed`` (genes present in the data),
    are treated as not expressed (= 0):
      - an AND node with a missing child disappears (min would be 0),
      - an OR node keeps its remaining children (max ignores a 0).
    Nested nodes of the same type are flattened and duplicated children removed,
    so 'X_AT1 or X_AT2' becomes just 'X'.
    Model IDs listed in ``ignore`` are treated as always present: they are removed from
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
    """Public entry point: same as ``_map_tree``, but a rule made only of always-present genes gives None."""
    out = _map_tree(node, mapping, allowed, ignore)
    return None if out == IGNORE else out


# --------------------------------------------------------------------------- OR-of-ANDs rewriting
def to_dnf(node, cap=DEFAULT_MAX_TERMS):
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


def dnf_key(tree, cap=DEFAULT_MAX_TERMS):
    """Canonical text of the simplified OR-of-ANDs form.

    Two rules that mean the same thing get the same key, e.g. '(PFKL and PFKM) or PFKM'
    and 'PFKM' both give 'PFKM'.
    """
    terms = to_dnf(tree, cap)
    if terms is None:                      # too many alternatives: fall back to the tree text
        return "TREE: " + canon(tree)
    terms = simplify_terms(terms)
    return " or ".join(sorted("(" + " and ".join(sorted(t)) + ")" if len(t) > 1 else next(iter(t))
                              for t in terms))


# --------------------------------------------------------------------------- self-test
def selftest(verbose=True):
    """Small assertions on hand-written rules; raises AssertionError if the parsing logic is broken."""
    t = parse_gpr("(1_AT1 and 2_AT1) or 3_AT1 or 3_AT2")
    mapped = map_tree(t, {"1_AT1": "A", "2_AT1": "B", "3_AT1": "C", "3_AT2": "C"})
    assert canon(mapped) == "(A and B) or C", canon(mapped)
    assert dnf_key(parse_gpr("(A and B) or A")) == dnf_key(parse_gpr("A")) == "A"
    assert dnf_key(parse_gpr("A and (B or C)")) == "(A and B) or (A and C)"
    # a missing subunit removes the complex, a missing isoenzyme does not remove the reaction
    assert map_tree(parse_gpr("A and B"), {"A": "A", "B": "B"}, allowed={"A"}) is None
    assert map_tree(parse_gpr("A or B"), {"A": "A", "B": "B"}, allowed={"A"}) == "A"
    # always-present (mtDNA) subunit does not delete the complex
    assert map_tree(parse_gpr("A and M"), {"A": "A"}, allowed={"A"}, ignore=frozenset({"M"})) == "A"
    assert parse_gpr("") is None and genes_of(None) == set()
    if verbose:
        print("gpr_parsing self-test passed")
        print("  parsed tree:", t)
        print("  gene level: ", canon(mapped))
        print("  DNF of 'A and (B or C)':", dnf_key(parse_gpr("A and (B or C)")))


if __name__ == "__main__":
    selftest()
