"""Pure helpers for expand_dataset: type labels, language, length, near-duplicates, rewrite checks.

No I/O, so everything here is unit-tested in tests/test_expand_dataset.py.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

# The 6 types we add rows for (flowchart already has 5,300 and gets nothing new).
ADDED_TYPES = ("sequenceDiagram", "classDiagram", "stateDiagram", "erDiagram", "gantt", "mindmap")
ALL_TYPES = ("flowchart",) + ADDED_TYPES

# Mermaid's own `diagramType` (from mermaid.parse) -> our canonical name.
MERMAID_TYPES = {
    "flowchart-v2": "flowchart", "flowchart": "flowchart", "flowchart-elk": "flowchart",
    "sequence": "sequenceDiagram", "classDiagram": "classDiagram", "class": "classDiagram",
    "stateDiagram": "stateDiagram", "state": "stateDiagram", "er": "erDiagram",
    "gantt": "gantt", "mindmap": "mindmap",
}


def mermaid_type(detected: str | None) -> str | None:
    return MERMAID_TYPES.get(detected or "")


# ---------- type named in the prompt ----------

_PROMPT_TYPE_PATTERNS = {
    "sequenceDiagram": r"\bsequence[ -]?(?:diagram|chart)s?\b|\bsequencediagram\b",
    "classDiagram": r"\bclass[ -]?diagrams?\b|\buml class\b",
    "stateDiagram": r"\bstate[ -]?(?:diagram|machine|chart|transition)s?\b|\bstatediagram",
    "erDiagram": r"\b(?:er|erd)\b|\bentity[ -]relationship\b|\berdiagram\b",
    "gantt": r"\bgantt\b",
    "mindmap": r"\bmind[ -]?maps?\b",
    "flowchart": r"\bflow[ -]?charts?\b|\bflow diagram\b",
}
_PROMPT_TYPE_RE = {t: re.compile(p, re.I) for t, p in _PROMPT_TYPE_PATTERNS.items()}


_NEGATED = re.compile(r"\b(?:rather than|instead of|not)\b[^.,;:]{0,40}", re.I)


def prompt_named_types(prompt: str) -> set[str]:
    """Diagram types the prompt names explicitly (may be empty). Negated mentions
    ("... rather than a generic flowchart") don't count."""
    prompt = _NEGATED.sub(" ", prompt)
    return {t for t, rx in _PROMPT_TYPE_RE.items() if rx.search(prompt)}


def prompt_type_mismatch(prompt: str, code_type: str) -> bool:
    """True if the prompt names some diagram type(s) but not the code's type."""
    named = prompt_named_types(prompt)
    return bool(named) and code_type not in named


# ---------- Dutch filter ----------
# Used by `build.py detect-dutch` to propose the committed list lucas_dutch_ids.txt (which is then
# reviewed by hand); the build itself only reads that list, so it doesn't depend on a local dictionary.

# Words that are common in Dutch and (nearly) never English words.
_NL = set("""een het voor van maak maken wordt worden zijn niet naar bij uit als die dat deze ook nog
kan moet hoe wanneer tussen toon teken geef met door aan op te om naar zonder onder tegen
gebruiker klant bestelling betaling systeem gegevens aanvraag beheer overzicht stappen proces
onderdelen tijdens waar waarom heeft hebben welke alle onze jouw mijn diagram-voor""".split())
_EN = set("""the an and of for with to is are that this from on in by between show create
user customer order payment system data process steps how when where which all our your""".split())


def _label_words(prompt: str, code: str) -> list[str]:
    return re.findall(r"[a-zà-ÿ]+", prompt.lower()) + sorted(code_vocab(code))


def is_dutch(prompt: str, code: str) -> bool:
    """Dutch by function words in the prompt and the diagram's labels (not Mermaid syntax or 1-letter IDs)."""
    words = _label_words(prompt, code)
    nl = sum(w in _NL for w in words)
    en = sum(w in _EN for w in words)
    return nl >= 2 and nl > en


def oov_ratio(prompt: str, code: str, english: set[str]) -> float:
    """Share of distinct prompt/label words (>= 3 letters) not in an English word list."""
    words = list(dict.fromkeys(w for w in _label_words(prompt, code) if len(w) >= 3))

    def known(w: str) -> bool:
        forms = [w] + [w[:-k] for k in (1, 2, 3) if len(w) - k >= 3]
        if w.endswith("ies"):
            forms.append(w[:-3] + "y")
        return any(f in english for f in forms)

    return sum(not known(w) for w in words) / len(words) if words else 0.0


# ---------- lengths ----------

def word_count(text: str) -> int:
    return len(text.split())


# ---------- code normalization and near-duplicates ----------

def code_tokens(code: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]+", code.lower())


def code_key(code: str) -> str:
    """Whitespace- and case-insensitive key for exact-duplicate detection."""
    return " ".join(code_tokens(code))


def shingles(code: str, n: int = 3) -> set[str]:
    toks = code_tokens(code)
    if len(toks) < n:
        return {" ".join(toks)}
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


class ShingleIndex:
    """Inverted index for Jaccard near-duplicate search over code shingles."""

    def __init__(self) -> None:
        self._sets: list[set[str]] = []
        self._keys: list[str] = []
        self._inv: dict[str, list[int]] = defaultdict(list)

    def add(self, key: str, sh: set[str]) -> None:
        i = len(self._sets)
        self._sets.append(sh)
        self._keys.append(key)
        for s in sh:
            self._inv[s].append(i)

    def best(self, sh: set[str]) -> tuple[str | None, float]:
        """Most similar indexed item and its Jaccard similarity."""
        shared: Counter = Counter()
        for s in sh:
            for i in self._inv.get(s, ()):
                shared[i] += 1
        best_key, best_j = None, 0.0
        for i, inter in shared.items():
            j = inter / (len(sh) + len(self._sets[i]) - inter)
            if j > best_j:
                best_key, best_j = self._keys[i], j
        return best_key, best_j


# ---------- rewrite checks ----------

_MERMAID_WORDS = set("""graph flowchart sequencediagram classdiagram statediagram v2 erdiagram gantt mindmap
participant actor note over loop alt else end opt par and rect activate deactivate autonumber
class state direction td lr tb bt rl title section dateformat axisformat excludes done active crit
after root string int float bool boolean void list date datetime public private protected
choice fork join""".split())
_STOP = set("""the a an and or of for with to is are be that this from on in by into as at it its
show shows showing create design draw generate include including illustrate depict diagram diagrams
chart mermaid each their then when where which while also between using use""".split())


def _split_ident(word: str) -> list[str]:
    word = re.sub(r"([a-z])([A-Z])", r"\1 \2", word)
    return [w.lower() for w in re.split(r"[\s_\-]+", word) if w]


def code_vocab(code: str) -> set[str]:
    """Lower-cased words used in the code (identifiers split on camelCase/_), minus Mermaid syntax."""
    out = set()
    for w in re.findall(r"[A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)*", code):
        out.update(_split_ident(w))
    return {w for w in out if w not in _MERMAID_WORDS and len(w) >= 3}


def code_words(code: str) -> set[str]:
    """Every lower-cased word in the code (identifiers split), including keywords and short words."""
    out = set()
    for w in re.findall(r"[A-Za-z][A-Za-z0-9]*", code):
        out.update(_split_ident(w))
    return out


def _stem(w: str) -> str:
    return w[:5] if len(w) > 5 else w


_TYPE_WORDS = set("""graph flowchart sequencediagram classdiagram statediagram v2 erdiagram gantt mindmap
participant actor class state title section dateformat root diagram""".split())


def shared_names(prompt: str, code: str) -> int:
    """How many distinct content words of the prompt also appear (by 5-letter stem) in the code.
    Identifiers are split on camelCase/_ on both sides; diagram-type keywords don't count."""
    vstems = {_stem(v) for v in code_words(code) - _TYPE_WORDS if len(v) >= 3}
    words = set()
    for w in re.findall(r"[A-Za-z][A-Za-z0-9]*", prompt):
        words.update(_split_ident(w))
    return len({w for w in words if len(w) >= 3 and w not in _STOP and w not in _TYPE_WORDS
                and _stem(w) in vstems})


def _ngram_counts(prompts: list[str], n: int) -> Counter:
    c: Counter = Counter()
    for p in prompts:
        w = re.findall(r"[a-z]+", p.lower())
        c.update({" ".join(w[i:i + n]) for i in range(len(w) - n + 1)})
    return c


def template_ngrams(prompts: list[str], n: int = 5, min_count: int = 20,
                    allowed: list[str] | None = None, allowed_max: int = 2) -> set[str]:
    """Word n-grams repeated at least ``min_count`` times: the source's template phrasing.
    N-grams that occur more than ``allowed_max`` times in ``allowed`` (our own prompts) are
    ordinary phrasing ("a state diagram for a"), not template, and are left out."""
    ours = _ngram_counts(allowed or [], n)
    return {g for g, k in _ngram_counts(prompts, n).items() if k >= min_count and ours[g] <= allowed_max}


REWRITE_MIN_WORDS, REWRITE_MAX_WORDS = 14, 40  # accepted range = our prompts' p5..p99 (target 18-35)
_SENTENCE_START_OK = set("""Design Create Draw Generate Build Make Develop Construct Illustrate Show Depict Map
Include Using Use The A An In For This It Each Then Also Add Outline Model Visualize Represent Mermaid
UML ER ERD Gantt""".split())


def rewrite_problems(prompt: str, code: str, code_type: str, templates: set[str]) -> list[str]:
    """Reasons a rewritten prompt fails our checks (empty list = OK)."""
    probs = []
    n = word_count(prompt)
    if not REWRITE_MIN_WORDS <= n <= REWRITE_MAX_WORDS:
        probs.append(f"has {n} words; needs {REWRITE_MIN_WORDS}-{REWRITE_MAX_WORDS}")
    if code_type not in prompt_named_types(prompt):
        probs.append("does not name the diagram type")
    all_words = code_words(code)
    all_stems = {_stem(v) for v in all_words if len(v) >= 3}
    if shared_names(prompt, code) < 2:
        probs.append("mentions fewer than 2 names from the code")
    unknown = []
    for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zA-Z]+)", prompt):
        w = m.group(1)
        if w in _SENTENCE_START_OK:
            continue
        if not all((_stem(p) in all_stems) if len(p) >= 3 else (p in all_words) for p in _split_ident(w)):
            unknown.append(w)
    if unknown:
        probs.append(f"names not in the code: {', '.join(sorted(set(unknown))[:5])}")
    low = " ".join(re.findall(r"[a-z]+", prompt.lower()))
    hit = sorted(g for g in templates if g in low)
    if hit:
        probs.append(f"template phrase: '{hit[0]}'")
    return probs


def needs_rewrite(prompt: str, source: str) -> bool:
    n = word_count(prompt)
    return source == "jeronimo" or n < REWRITE_MIN_WORDS or n > REWRITE_MAX_WORDS
