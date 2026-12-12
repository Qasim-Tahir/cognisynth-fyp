"""Required-fact plan for the summary writer, and its coverage check (FYP-131). No LLM, no ground truth.

The generation checks ask whether an answer's numbers are supported, not whether the supported key
facts survived: the DeepSeek architecture answer skipped "380M = 80M SAM-base + 300M CLIP-large"
although its CHECKLIST listed it, and the training cap cut the implementation settings.

- `build_plan(field, evidence)`: the evidence sentences that state a quantity and meet one of the
  field's requirements (`FIELD_REQUIREMENTS`), as `PlannedFact`s: evidence id, requirement,
  priority (required / optional), stage (the sentence's section), subject terms and `Quantity`s
  (value, scale, unit).
- `check_fact(fact, sentences)`: which of a fact's quantities an answer states with their unit,
  their subject, their stage and the fact's own [E#] (provenance).
- `coverage_report(plan, draft, fitted, final)`: each fact as kept / partial / trimmed /
  misattributed / never written, required apart from optional.
- `plan_prompt(plan)`: the FACT PLAN block of the writer prompt.

A fact is either a set of quantities or, when its sentence has none (FYP-133), a `Claim` checked by
named terms and cue words: a connection between components, a component's role, the benchmarks and
metrics an evaluation names, a breakdown or qualitative study it reports, or (2026-11-15) a statement:
the point a sentence makes (a limitation, the core idea, how a mechanism is computed, an outcome, what a
variant changes), checked by its key words.

Pure text functions on the evidence string `summarize_v2.build_evidence` makes. Design:
docs/design/fact_plan.md.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal, DecimalException
from itertools import chain, zip_longest

from doc_utils import join_digit_groups

PLAN_SCHEMA = "fact-plan/4"
CLAIMS_PLAN_SCHEMA = "fact-plan/5"  # `V2_FACT_CLAIMS=on` (FYP-203): value facts also carry their key terms
CLAIMS_VERSION = "claims/1"
DEFAULT_CLAIMS = "on"  # since Step 2.1 (2026-12-06); `V2_FACT_CLAIMS=off` restores fact-plan/4
COVERAGE_SCHEMA = "fact-coverage/1"
PLAN_MAX_REQUIRED = 12
PLAN_MAX_OPTIONAL = 6
PLAN_STAGE_SLOTS = PLAN_MAX_REQUIRED // 2  # required slots a `per_stage` requirement fills one stage at a time
# A field whose plan holds only statements (problem, approach, results, comparisons) gets at most this many
# required facts: one per sentence of the 3-5 sentence answer FIELD_SYSTEM asks for.
STATEMENT_MAX_REQUIRED = 5
STATEMENT_KEYWORDS = 6  # key words a statement fact keeps: its rarest in the evidence (`statement_keywords`)
STATEMENT_NEED = 2 / 3  # the share of them an answer sentence must state
FACT_TEXT_CHARS = 260
PROMPT_TEXT_CHARS = 140
BIND_CHARS = 25  # a unit-less number takes a subject term at most this far away
ANSWER_BIND_CHARS = 60  # in an answer, which may phrase it more loosely ("SAM-base, with 80M parameters")
CLAIM_MAX_ANCHORS = 4  # named terms a claim fact lists
ROLE_REACH_CHARS = 40  # a role verb takes the component at most this far before it
CLAIM_MAX_KEYWORDS = 4  # content words a role / topic claim keeps

_HYPHENS = re.compile(r"[‐‑‒–−]")
_CITE_GROUP = re.compile(r"\[([EG]\d+(?:\s*,\s*[EG]?\d+)*)\]")


def normalise(text: str) -> str:
    """Unicode hyphens and minus signs to "-", thin and no-break spaces to " " (gpt-oss writes "5e\u20115"),
    except between digit groups: "1\u202f853" is "1,853" (FYP-130). Every offset is kept."""
    return re.sub(r"[\u00a0\u202f\u2009]", " ", _HYPHENS.sub("-", join_digit_groups(text, plain=False, sep=",")))


# ── Requirements ────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Requirement:
    name: str
    priority: str  # "required" | "optional"
    pattern: re.Pattern[str]  # the sentence must match it (and state a quantity)
    sizes: bool = False  # instead of `pattern`: the sentence states a size quantity
    claim: str = ""  # "connection" | "role" | "names" | "topic" | "statement": a quantity-less fact (see `Claim`);
    # "methods": the named training methods of the sentence, besides its quantities or without any
    per_stage: bool = False  # its facts are taken one stage at a time, ahead of the other requirements' rest
    # The sections it reads instead of the field's own (not related-work-like, not another field's): those
    # whose heading matches `sections` (never the front matter, references or acknowledgements).
    sections: re.Pattern[str] | None = None
    self_ref: bool = False  # only a sentence about the paper's own work (`_SELF_REFERENCE`, or the system's name)


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)


_NEVER = re.compile(r"(?!x)x")
# Cues of the quantity-less facts (FYP-133). Generic English / ML vocabulary, no paper terms.
_ROLE_CUE = _rx(
    r"\b(?:serves? as|acts? as|functions? as|(?:is|are) (?:responsible for|in charge of|used (?:to|for|as)|"
    r"designed (?:to|for)|employed (?:to|for))|responsible for|(?:handles?|performs?|extracts?|encodes?|decodes?|"
    r"compress(?:es)?|reduces?|projects?|fuses?|generates?|predicts?|maps?|converts?|aggregates?|processes|"
    r"produces?|captures?|embeds?|transforms?|downsamples?|upsamples?|refines?|selects?|retrieves?|ranks?|"
    r"attends?))\b"
)
_METRIC_WORDS = (
    r"accuracy|precision|recall|F1(?:-score)?|BLEU|ROUGE(?:-[L\d])?|METEOR|CIDEr|edit distance|perplexity|mAP|"
    r"AUC|WER|CER|FID|PSNR|SSIM|LPIPS|error rate|exact match|IoU|success rate|win rate|pass@\d+"
)
_METRIC_HIT = _rx(rf"(?<![\w-])(?:{_METRIC_WORDS})(?![\w-])")
_METRIC_CUE = _rx(rf"\b(?:metrics?|measured (?:by|with|using)|{_METRIC_WORDS})\b")
_BENCHMARK_CUE = _rx(
    r"\b(?:benchmarks?|data ?sets?|test sets?|test split|validation set|evaluat\w+ (?:on|with|using|against)|"
    r"tested (?:on|with)|testbed)\b"
)
TOPIC_CUES = {
    "breakdowns": _rx(
        r"\b(?:breakdowns?|broken down|break(?:s|ing)? down|"
        r"(?:by|per|across|for each) (?:[a-z]+ )?(?:categor\w+|domains?|languages?|tasks?|types?|"
        r"class(?:es)?|resolutions?|modes?|difficulty|lengths?|subsets?|"
        r"splits?|settings?|scenarios?)|category-wise|fine-grained (?:results|analysis))\b"
    ),
    "qualitative": _rx(
        r"\b(?:qualitative\w*|case stud(?:y|ies)|user stud(?:y|ies)|human (?:evaluation|study|rating|judg\w+)|"
        r"visuali[sz]ations?|error analysis|failure cases?|(?:sample|example) outputs?)\b"
    ),
    # How predictions are produced and scored, and what is held out (2026-11-12): a test set named as a
    # benchmark stays a benchmark fact.
    "protocol": _rx(
        r"\b(?:test-time augment\w*|flip(?:s|ped|ping)?|reflect(?:ed|ion)s?|"
        r"averag\w+ (?:(?:the|their|its) )?(?:\w+ )?(?:predictions?|checkpoints?|outputs?|judg\w+|scores? over)|"
        r"beam search|beam size|greedy decoding|cross-?validat\w+|k-?fold|\d+-fold|held-?out|leave-one-out|"
        r"stratifi\w+|(?:randomly )?split (?:into|in)\b|"
        r"trained on\b[^.;]{1,80}\b(?:tested|evaluated|validated) on|pairwise comparisons?|proxy audience)"
    ),
}
# Statements (2026-11-15): the point a sentence makes, for the fields whose reference facts are claims, not
# numbers. On Attention 8 of 11 fields had no plan, and the writer left out evidence-held claims (why
# recurrence blocks parallelism, the constant path length, what Table 3's variants change); the architecture
# plan, chosen by sizes, connections and roles, missed how attention is computed. Generic cue words, no
# paper terms; see docs/design/fact_plan.md "Statements".
STATEMENT_CUES = {
    "limitations": _rx(
        r"\b(?:limits|limiting|limitations?|preclud\w*|bottlenecks?|constrain\w*|difficult\w*|challeng\w*|suffer\w*|"
        r"inefficien\w*|expensive|costly|prohibitive\w*|fails?|failed|failing|lacks?|lacking|inherently|cannot|"
        r"unable|hard to|struggl\w*|drawbacks?|shortcomings?|sequential (?:nature|computation)|"
        r"(?:grows?|increases?|scales?) (?:linearly|quadratically|exponentially|logarithmically))\b"
    ),
    "ideas": _rx(
        r"\b(?:we propose|key (?:idea|insight)|core idea|main idea|rel(?:y|ies|ying) (?:solely|entirely|only) on|"
        r"based (?:solely|entirely|only) on|dispens\w+|instead of|rather than|unlike|in contrast|eschew\w*|"
        r"replac\w+|allows?|allowing|enabl\w+|reduc\w+|constant number|in parallel|paralleli[sz]\w+|"
        r"path length|complexity|without (?:any |the )?(?:need|recurrence|convolution|retraining|labels?))\b"
        r"|(?<![\w])O\([^)]{1,20}\)"
    ),
    "mechanism": _rx(
        r"\b(?:we|our model|the model)\s+(?:\w+\s+){0,2}?(?:compute|apply|add|employ|scale|project|concatenate|"
        r"inject|combine|mask|normali[sz]e|found it beneficial)\w*\b"
        r"|\b(?:is|are) (?:computed|obtained|calculated|defined) (?:as|by)\b|\bcomputed as\b"
    ),
    "outcomes": _rx(
        r"\b(?:achiev\w+|outperform\w*|surpass\w*|exceed\w*|state[- ]of[- ]the[- ]art|new (?:best|record)|"
        r"improv\w+|better|worse|beats?|fraction of|establish\w*|best (?:results?|scores?|models?|performance))\b"
    ),
    "variants": _rx(
        r"\b(?:outperform\w*|surpass\w*|better|worse|hurts?|drops?|degrad\w+|helps?|helpful|improv\w+|"
        r"identical|similar(?:ly)?|on par|competitive|ablat\w+|vary|varying|varied|variants?|variations?|"
        r"without|remov\w+|replac\w+)\b"
    ),
}
# Where a statement requirement looks, by section heading: the motivation of a problem, the experiments of an
# outcome or a variant (not the abstract's restatement, nor a method section's aside).
_ANY = re.compile(r"")
_MOTIVATION = _rx(r"\b(?:abstract|introduction|background|related\s*works?|motivation|prior work|preliminar\w*)\b")
_EXPERIMENTS = _rx(
    r"\b(?:results?|experiments?|experimental|evaluations?|analys[ie]s|ablations?|comparisons?|discussion|"
    r"benchmarks?|studies|study|variations?)\b"
)
# Generic, no paper terms. Listed in plan order (the order the writer should keep them in); a sentence
# takes the first requirement of `CLASSIFY_ORDER` it meets.
FIELD_REQUIREMENTS: dict[str, tuple[Requirement, ...]] = {
    "training": (
        Requirement(
            "stages",
            "required",
            _rx(
                r"\b(?:stages?|phases?|fine-?tun\w*|frozen|freez\w*|unfrozen|continu\w* training|"
                r"pre-?train(?:ed|ing)? (?:on|with|for)|trained (?:independently|jointly|end-to-end|from scratch))\b"
            ),
        ),
        Requirement(
            "data",
            "required",
            _rx(r"\b(?:data(?:sets?)?|corpus|corpora|collect\w*|sampl\w*|annotat\w*|mixture|proportions?|ratio)\b"),
        ),
        Requirement(
            "implementation",
            "required",
            _rx(
                r"\b(?:optimi[sz]er|AdamW?|SGD|learning rate|lr|batch size|batch(?:es|ed)?|epochs?|steps?|iterations?|"
                r"warm-?up|"
                r"weight decay|schedul\w*|GPUs?|TPUs?|nodes?|parallelism|sequence length|context length|"
                r"mixed precision|bf16|fp16|hardware)\b"
            ),
            claim="methods",
            per_stage=True,
        ),
        Requirement(
            "regularization",
            "required",
            _rx(r"\b(?:dropout|p_?drop|label.smoothing|regulari[sz]\w+|weight.decay)\b"),
            claim="methods",
        ),
        Requirement(
            "throughput",
            "optional",
            _rx(r"tokens?\s*/\s*(?:day|hour|s)\b|\bper (?:day|hour|second)\b|\bspeed\b|\bthroughput\b"),
        ),
    ),
    "architecture": (
        Requirement("sizes", "required", _NEVER, sizes=True),
        Requirement(
            "connections",
            "required",
            _rx(
                r"\b(?:in series|in parallel|between|followed by|feeds? (?:into|to)|fed (?:into|to)|consists? of|"
                r"consisting of|composed of|comprising|connected)\b"
            ),
            claim="connection",
        ),
        Requirement("roles", "required", _ROLE_CUE, claim="role"),
        Requirement(
            "details",
            "optional",
            _rx(r"\b(?:kernel|stride|padding|patch[- ]size|channels?|dropout|activation function)\b"),
        ),
        Requirement("mechanism", "required", STATEMENT_CUES["mechanism"], claim="statement"),
    ),
    "evaluation": (
        Requirement("benchmarks", "required", _BENCHMARK_CUE, claim="names"),
        Requirement("metrics", "required", _METRIC_CUE, claim="names"),
        Requirement("protocol", "required", TOPIC_CUES["protocol"], claim="topic"),
        Requirement("breakdowns", "required", TOPIC_CUES["breakdowns"], claim="topic"),
        Requirement("qualitative", "required", TOPIC_CUES["qualitative"], claim="topic"),
    ),
    "problem": (
        Requirement("limitations", "required", STATEMENT_CUES["limitations"], claim="statement", sections=_MOTIVATION),
    ),
    "approach": (
        Requirement("ideas", "required", STATEMENT_CUES["ideas"], claim="statement", sections=_ANY, self_ref=True),
    ),
    "results": (
        Requirement("outcomes", "required", STATEMENT_CUES["outcomes"], claim="statement", sections=_EXPERIMENTS),
    ),
    "comparisons": (
        Requirement("variants", "required", STATEMENT_CUES["variants"], claim="statement", sections=_EXPERIMENTS),
    ),
}
CLASSIFY_ORDER = {
    "training": ("throughput", "regularization", "implementation", "data", "stages"),
    "architecture": ("details", "sizes", "connections", "roles", "mechanism"),
    "evaluation": ("qualitative", "breakdowns", "protocol", "metrics", "benchmarks"),
    "problem": ("limitations",),
    "approach": ("ideas",),
    "results": ("outcomes",),
    "comparisons": ("variants",),
}
# Never read by a requirement with `sections`: not the paper's content.
_NEVER_SECTIONS = _rx(r"\b(?:acknowledg\w*|references|bibliography|front matter)\b")
# A sentence about the paper's own work, in a section that is not its own (introduction, background).
_SELF_REFERENCE = _rx(r"\b(?:we|our|this (?:work|paper)|the proposed|in this work)\b")
# Sections whose sentences describe other work, not the paper's own system.
_OTHER_WORK = _rx(
    r"\b(?:related\s*works?|background|prior work|introduction|conclusions?|limitations?|"
    r"acknowledg\w*|references)\b"
)
# Sections that belong to another field's question (architecture sizes are not training facts).
_FIELD_OTHER_SECTIONS = {
    "training": _rx(r"\barchitecture\b"),
    "architecture": _rx(r"\b(?:training|data|experiments?|results?|evaluation)\b"),
    "evaluation": _rx(r"\b(?:architecture|training|implementation details?)\b"),
}
# An author note (contribution statement, affiliation footnote): about the authors, not the paper's content.
# The parser can file it under the abstract it shares page 1 with.
_AUTHOR_NOTE = _rx(
    r"\b(?:equal(?:ly)? contribut\w*|contributed equally|listing order is random|"
    r"work (?:was )?(?:performed|done) while|corresponding author)\b"
)
# A worked example or derivation ("Assuming a 1024×1024 image ... 4096/16=256") is optional.
_EXAMPLE = _rx(r"\d\s*/\s*\d|\bassum\w+\b|\bfor example\b|\be\.g\.")
# A statement is an example only by its words: a fraction is a result there ("at less than 1/4 the training
# cost"), not a worked calculation.
_EXAMPLE_WORDS = _rx(r"\bassum\w+\b|\bfor example\b|\be\.g\.")


# ── Quantities ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Quantity:
    value: str  # "30", "5e-5", "1024x1024"
    scale: str  # "", "K", "M", "B"
    unit: str  # unit class ("page", "item", "batch size", "%", "x"...); "" when none is named
    text: str  # as written
    subject: str = ""  # for a unit-less quantity: the nearest subject term ("80M" → "SAM-base")

    @property
    def label(self) -> str:
        return f"{self.text} ({self.subject})" if self.subject else self.text


SETTINGS = {
    "batch size": "batch size",
    "learning rate": "learning rate",
    "lr": "learning rate",
    "sequence length": "sequence length",
    "context length": "sequence length",
    "data parallelism": "data parallelism",
    "dp": "data parallelism",
    "weight decay": "weight decay",
    "warmup steps": "warmup steps",
    "warm-up steps": "warmup steps",
    "warmup_steps": "warmup steps",
    "warm-up_steps": "warmup steps",
    "dropout": "dropout",
    "pdrop": "dropout",
    "label smoothing": "label smoothing",
    "patch size": "patch size",
    "patch-size": "patch size",
}
# Settings whose value differs per training stage: their stage is checked (5e-5 in stage 1, 3e-5 in stage 2).
STAGE_BOUND = {
    "batch size",
    "learning rate",
    "sequence length",
    "data parallelism",
    "weight decay",
    "warmup steps",
    "epoch",
    "step",
    "dropout",
    "label smoothing",
}
SIZE_UNITS = {"parameter", "layer", "head", "expert", "block", "dimension", "token", "x", "resolution"}
_UNITS = {
    "page": "page",
    "sample": "item",
    "example": "item",
    "instance": "item",
    "image": "item",
    "pair": "item",
    "data": "item",
    "document": "item",
    "record": "item",
    "token": "token",
    "language": "language",
    "epoch": "epoch",
    "step": "step",
    "iteration": "step",
    "node": "node",
    "gpu": "gpu",
    "tpu": "gpu",
    "device": "gpu",
    "layer": "layer",
    "head": "head",
    "block": "block",
    "expert": "expert",
    "parameter": "parameter",
    "param": "parameter",
    "dimension": "dimension",
    "channel": "channel",
    "part": "part",
    "stage": "stage",
    "phase": "stage",
    "component": "component",
    "tile": "tile",
    "second": "second",
    "minute": "minute",
    "hour": "hour",
    "day": "day",
    "resolution": "resolution",
}
_WORD_NUMBERS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}
_SCALES = {"k": "K", "m": "M", "b": "B", "thousand": "K", "million": "M", "billion": "B"}
_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?(?:[eE]-?\d+)?"
_RESOLUTION = re.compile(r"(?<![\w./])(\d+)\s*[×x]\s*(\d+)(?![\w./])")
_SETTING = re.compile(
    r"\b(batch size|learning rate|lr|sequence length|context length|data parallelism|DP|weight decay|"
    r"warm-?up[ _]steps|dropout|Pdrop|P_\{(?:\\text\{)?drop\}\}?|label smoothing|patch[- ]size)(?:\b|(?<=\}))"
    # up to 30 characters, enough for a LaTeX symbol ("of value $\epsilon_{ls} = 0.1$")
    r"(?:\s*\([A-Za-z]+\))?[^\d.;\[]{0,30}?"
    rf"(?<![\w.\-])({_NUM})(?:\s*(to|and|-)\s*({_NUM})(?!\w))?",
    re.I,
)
# Case-sensitive scale: glued, it may run into a name ("3MWord" is 3M); after a space it must stand alone
# ("3 B MoE" is 3B, "12 BERT layers" and "100 MB" are not). Number and scale words in any case.
_NUMBER = re.compile(
    rf"(?<![\w.\-/\[])({_NUM}|(?i:{'|'.join(_WORD_NUMBERS)})\b)"
    r"(?:([KMB])(?![a-z])|\s([KMB])(?![A-Za-z])|\s((?i:thousand|million|billion))\b)?"
)
_HARDWARE = re.compile(rf"\b({_NUM})\s+(?:(?:NVIDIA|AMD|Intel|Google)\s+)?([A-Z][A-Za-z]*\d[\w-]*)\s+(GPUs?|TPUs?)\b")


def _is_range(text: str, m: re.Match[str]) -> bool:
    """The second number after a setting is its value too: "from 5e-5 to 3e-5", "between 32 and 64",
    "5e-5-3e-5"; not "512 and 2 epochs" (a bare "and") or "4096 and 8192 tokens" (it has its own unit)."""
    if m.group(3).lower() == "and" and "between" not in text[m.start() : m.start(2)].lower():
        return False
    nxt = re.match(r"\s*(\S+)", text[m.end(4) :])
    return not (nxt and _unit_of(nxt.group(1)))


def _norm_value(raw: str) -> str:
    v = _WORD_NUMBERS.get(raw.lower(), raw).replace(",", "").lower()
    if "." in v and "e" not in v:
        v = v.rstrip("0").rstrip(".")
    return v


def _unit_of(token: str) -> str:
    t = token.strip("()[],;:.").lower()
    first, _, per = t.partition("/")
    first = first.lstrip("-")
    cls = _UNITS.get(first) or _UNITS.get(first[:-1] if first.endswith("s") else "", "")
    if cls and per:
        return f"{cls}/{per}"
    return cls


def quantities(text: str) -> list[tuple[Quantity, int]]:
    """Quantities a text states, each with its character offset: a WxH resolution, a named setting
    ("batch size of 1280"), a number with a scale ("30M", "600 K") or with a unit within the next two
    words ("2 epochs", "8 A100 GPUs", "16×", "20%"). A bare number (a year, a section, a citation) is
    not a quantity; nor is a number word without a unit."""
    text = normalise(text)
    found: list[tuple[Quantity, int]] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    for m in _HARDWARE.finditer(text):
        found.append((Quantity(_norm_value(m.group(1)), "", "gpu", m.group(0)), m.start()))
        taken.append(m.span())
    for m in _RESOLUTION.finditer(text):
        found.append((Quantity(f"{m.group(1)}x{m.group(2)}", "", "resolution", m.group(0)), m.start()))
        taken.append(m.span())
    for m in _SETTING.finditer(text):
        if free(*m.span(2)):
            key = re.sub(r"\s+", " ", m.group(1).lower())
            name = "dropout" if key.startswith("p_{") else SETTINGS[key]  # LaTeX P_{drop}, P_{\text{drop}}
            ranged = bool(m.group(4)) and _is_range(text, m)
            # a unit right after a single value is part of the setting ("a sequence length of 8192 tokens")
            nxt = None if ranged else re.match(r"\s*([A-Za-z][\w/-]*)", text[m.end(2) :])
            end = m.end(2) + nxt.end() if nxt and _unit_of(nxt.group(1)) else m.end(2)
            found.append((Quantity(_norm_value(m.group(2)), "", name, _tidy(text[m.start() : end])), m.start(2)))
            if ranged:  # "a learning rate from 5e-5 to 3e-5": both are the setting's
                found.append((Quantity(_norm_value(m.group(4)), "", name, f"{m.group(1)} {m.group(4)}"), m.start(4)))
                taken.append(m.span())
            else:  # "a batch size of 512 and 2 epochs": the second number is not the setting's
                taken.append((m.start(), end))
    for m in _NUMBER.finditer(text):
        if not free(*m.span()):
            continue
        raw, scale = m.group(1), _SCALES.get((m.group(2) or m.group(3) or m.group(4) or "").lower(), "")
        rest = text[m.end() :]
        if rest[:1] in ("×", "x") and not rest[1:2].isalnum():
            unit, end = "x", m.end() + 1
        elif rest[:1] == "%":
            unit, end = "%", m.end() + 1
        else:
            unit, end = "", m.end()
            for w in list(re.finditer(r"\S+", rest[:60]))[:2]:  # the next two words
                tok = w.group(0)
                if tok[0].isdigit():
                    break
                unit = _unit_of(tok)
                if unit:
                    end = m.end() + w.end()
                    break
                if re.search(r"[,;.:]$", tok):
                    break
        is_word = raw.lower() in _WORD_NUMBERS
        if (is_word and not unit) or not (scale or unit):
            continue
        # A version or a reference, not a count: "OCR 1.0 data", "and 2.0 data" (counts are whole),
        # "Figure 5 images", "Table 2 rows".
        before = (re.findall(r"\S+", text[: m.start()])[-1:] or [""])[0].lower().rstrip(".")
        if not scale and (("." in raw and unit in _COUNT_UNITS) or before in _REFERENCE_WORDS):
            continue
        found.append((Quantity(_norm_value(raw), scale, unit, _tidy(text[m.start() : end])), m.start()))
    out: list[tuple[Quantity, int]] = []
    for q, pos in sorted(found, key=lambda qp: qp[1]):
        if all((q.value, q.scale, q.unit) != (o.value, o.scale, o.unit) for o, _ in out):
            out.append((q, pos))
    return out


_REFERENCE_WORDS = {
    "figure",
    "fig",
    "figs",
    "table",
    "tab",
    "section",
    "sec",
    "eq",
    "equation",
    "appendix",
    "version",
    "v",
    "step",
}
_COUNT_UNITS = {"item", "page", "token", "language", "node", "gpu", "layer", "head", "expert", "block", "part"}


def _tidy(text: str) -> str:
    text = text.strip()
    return text if "(" in text else text.rstrip(",;:.)")


def carried_unit(q: Quantity) -> str:
    """The plain unit a named setting's own text ends with ("sequence length of 8192 tokens" → "token");
    "" for a setting without one, or for a quantity that is not a setting."""
    if q.unit not in SETTINGS.values():
        return ""
    return _unit_of(q.text.split()[-1]) if q.text.split() else ""


def same_quantity(evidence_q: Quantity, answer_q: Quantity) -> bool:
    """Same value and scale; a named setting must be named the same, and two named units must agree. A
    setting whose own text carries a unit ("sequence length of 8192 tokens") is that unit to a quantity
    that names no setting ("8192 tokens"); a bare number ("8192") still names neither."""
    if (evidence_q.value, evidence_q.scale) != (answer_q.value, answer_q.scale):
        return False
    settings = set(SETTINGS.values())
    if evidence_q.unit in settings and answer_q.unit in settings:
        return evidence_q.unit == answer_q.unit
    if evidence_q.unit in settings or answer_q.unit in settings:
        setting, other = (evidence_q, answer_q) if evidence_q.unit in settings else (answer_q, evidence_q)
        return bool(other.unit) and carried_unit(setting) == other.unit
    return not (evidence_q.unit and answer_q.unit) or evidence_q.unit == answer_q.unit


# ── Subjects and stages ─────────────────────────────────────────────────────
_STOP = {
    "we",
    "our",
    "in",
    "for",
    "the",
    "this",
    "these",
    "that",
    "it",
    "its",
    "note",
    "all",
    "after",
    "during",
    "since",
    "each",
    "between",
    "following",
    "assuming",
    "before",
    "although",
    "however",
    "therefore",
    "while",
    "with",
    "as",
    "to",
    "of",
    "and",
    "a",
    "an",
    "figure",
    "fig",
    "table",
    "section",
    "eq",
    "appendix",
    "then",
    "first",
    "second",
    "finally",
    "here",
    "there",
    "when",
    "if",
    "by",
    "on",
    "at",
    "from",
    "both",
    "such",
    "using",
    "additionally",
    "moreover",
    "furthermore",
    "also",
    "thus",
    "hence",
    "unlike",
    "gpu",
    "gpus",
    "tpu",
    "tpus",
    "is",
    "are",
    "k",
    "m",
    "b",
}
# Heading words that name a kind of section, not a stage of its own.
_GENERIC_HEADING = {
    "training",
    "train",
    "data",
    "dataset",
    "datasets",
    "pipeline",
    "pipelines",
    "stage",
    "stages",
    "implementation",
    "details",
    "setup",
    "settings",
    "experiments",
    "experimental",
    "method",
    "methods",
    "methodology",
    "architecture",
    "model",
    "overview",
    "engine",
}
_TERM = re.compile(r"(?<![\w-])[A-Za-z][\w]*(?:[-.][\w]+)*")  # not inside "80M-parameter" or "5e-5"


def subject_terms(text: str) -> list[tuple[str, int]]:
    """Named terms ("DeepEncoder", "SAM-base", "A100-40G", "LAION") with their offsets: a word with an
    upper-case letter or a digit, other than capitalised function words and units."""
    text = normalise(text)
    out = []
    for m in _TERM.finditer(text):
        t = m.group(0).rstrip(".")
        if t.lower() in _STOP or not re.search(r"[A-Z0-9]", t) or len(re.findall(r"[A-Za-z]", t)) < 2:
            continue
        out.append((t, m.start()))
    return out


# A dash between two letters. `_names` also matches with these removed, as "talking-head" and the heading's
# "Talkinghead" name the same thing (docs/design/writer_underwrite_review.md, fix B2).
_INNER_HYPHEN = re.compile(r"(?<=[^\W\d_])-(?=[^\W\d_])")


def _names(sentence: str, term: str) -> bool:
    """The sentence names the term as a whole word, ignoring case and any dash between two letters."""
    text = normalise(sentence)
    if re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text, re.I):
        return True
    joined = _INNER_HYPHEN.sub("", term)
    return re.search(rf"(?<![\w-]){re.escape(joined)}(?![\w-])", _INNER_HYPHEN.sub("", text), re.I) is not None


def _stage_terms(heading: str) -> tuple[str, ...]:
    return tuple(t for t, _ in subject_terms(heading) if t.lower() not in _GENERIC_HEADING)


# ── Quantity-less facts (FYP-133) ───────────────────────────────────────────
# A sentence without a number can still be a fact the answer must keep: how components connect, what a
# component does, which benchmarks and metrics an evaluation names, that it reports a breakdown or a
# qualitative study. A `Claim` is checked deterministically by named terms and cue words, never by a model.
COMPONENT_NOUNS = (
    "encoder",
    "decoder",
    "backbone",
    "projector",
    "compressor",
    "tokenizer",
    "generator",
    "discriminator",
    "retriever",
    "reranker",
    "classifier",
    "detector",
    "renderer",
    "planner",
)
_NOUN = re.compile(rf"(?<!\w)({'|'.join(COMPONENT_NOUNS)})s?(?!\w)", re.I)
# Cue classes of a connection, in priority order. An answer must use a cue of the evidence's class; a
# plain link ("connected") accepts any class.
CUE_CLASSES = {
    "sequence": _rx(
        r"\b(?:in series|in sequence|sequential(?:ly)?|followed by|precedes?|cascad\w+|stacked|on top of|"
        r"outputs? of|input (?:to|of)|then|"
        r"feeds?|fed|(?:pass(?:es|ed)?|sends?|sent|routed?) [^.;,]{0,40}?(?:into|to|through))\b"
    ),
    "parallel": _rx(r"\b(?:in parallel|parallel|side[- ]by[- ]side|alongside|concurrently|branches)\b"),
    "composition": _rx(
        r"\b(?:consists? of|consisting of|composed of|comprises?|comprising|made (?:up )?of|contains?|includes?|"
        r"built (?:from|on|with)|combines?|combining)\b"
    ),
    "link": _rx(r"\b(?:connect\w*|link\w*|attach\w*|joins?|joined|couple[sd]?)\b"),
}
_KEYWORD_STOP = frozenset(
    {
        "about",
        "above",
        "after",
        "again",
        "against",
        "also",
        "among",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "can",
        "could",
        "does",
        "each",
        "either",
        "else",
        "every",
        "first",
        "from",
        "have",
        "having",
        "here",
        "however",
        "into",
        "its",
        "itself",
        "just",
        "like",
        "made",
        "make",
        "many",
        "more",
        "most",
        "much",
        "must",
        "only",
        "other",
        "over",
        "same",
        "several",
        "should",
        "since",
        "some",
        "such",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "thus",
        "under",
        "until",
        "upon",
        "used",
        "uses",
        "using",
        "very",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "within",
        "without",
        "would",
        "your",
    }
)
_WORD = re.compile(r"[A-Za-z][A-Za-z-]{3,}")


@dataclass(frozen=True)
class Claim:
    kind: str  # "connection" | "role" | "names" | "topic" | "statement" | "methods" | "fact"
    anchors: tuple[str, ...] = ()  # named terms / component nouns that must appear
    cue: str = ""  # connection: cue class; topic / statement: the requirement name
    keywords: tuple[
        str, ...
    ] = ()  # role / topic / statement: content words of the evidence clause; methods: "kind:key"
    need: int = 0  # how many of the keywords an answer sentence must share (by 5-letter stem)

    @property
    def parts(self) -> tuple[str, ...]:
        if self.kind in ("names", "methods") or (self.kind == "fact" and self.anchors):
            return self.anchors
        if self.kind == "connection":
            return (f"{' + '.join(self.anchors)} ({self.cue})",)
        words = " ".join(self.keywords)
        if self.kind == "role":
            return (f"{self.anchors[0]}: {words}",)
        return (f"{self.cue}: {words}" if words else self.cue,)

    @property
    def keys(self) -> frozenset:
        """What a repeat of this claim in a neighbouring chunk repeats."""
        if self.kind == "names":
            return frozenset(("claim", "names", a.lower()) for a in self.anchors)
        if self.kind == "connection":
            return frozenset(("claim", "connection", a.lower()) for a in self.anchors)
        if self.kind == "methods":
            return frozenset(("claim", "methods", k) for k in self.keywords)
        return frozenset(("claim", self.kind, (self.anchors or ("",))[0].lower(), k) for k in self.keywords or ("",))


def _named(text: str) -> list[tuple[str, int]]:
    """`subject_terms` without a plain capitalised word that merely opens the sentence ("Specifically")."""
    text = normalise(text)
    return [
        (t, p) for t, p in subject_terms(text) if not (t.isalpha() and t[1:].islower() and not text[:p].strip(" \"'(["))
    ]


# A lower-case word glued to a name by a dash ("metrics-Meta Similarity", a parsing artefact). The word is
# not part of the name, and no writer writes "metrics-Meta" (writer_underwrite_review.md, fix B3).
_GLUED_PREFIX = re.compile(r"^[a-z]{4,}-(?=[A-Z])")


def anchor_terms(text: str, nouns: bool = True, metrics: bool = False) -> list[tuple[str, int]]:
    """Named terms with their offsets, plus component nouns ("encoder") and metric words ("edit
    distance") when asked; a repeated term (any case) is listed once. A lower-case word glued to a name
    by a dash is cut off ("metrics-Meta" → "Meta")."""
    text = normalise(text)
    found = [(t[m.end() :], p + m.end()) if (m := _GLUED_PREFIX.match(t)) else (t, p) for t, p in _named(text)]
    if nouns:
        found += [(m.group(1).lower(), m.start()) for m in _NOUN.finditer(text)]
    if metrics:
        found += [(m.group(0).lower(), m.start()) for m in _METRIC_HIT.finditer(text)]
    out: list[tuple[str, int]] = []
    for t, p in sorted(found, key=lambda tp: tp[1]):
        if all(t.lower() != o.lower() for o, _ in out):
            out.append((t, p))
    return out


def model_names(text: str) -> list[str]:
    """The model, method and benchmark names a text states: named terms with a digit, a second capital or a
    dash ("Hallo2", "FantasyTalking", "BLEU", "GPT-4.1"), not a plain capitalised word ("Table", "Talk")."""
    text = re.sub(r"\[[EG]?\d[^\]]*\]", " ", text)
    out: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        for t, _ in anchor_terms(sent, nouns=False):
            if not (t.isalpha() and t[1:].islower()) and all(t.lower() != o.lower() for o in out):
                out.append(t)
    return out


def names_term(text: str, term: str) -> bool:
    """`text` names `term` (`_names`: a whole word, any case, a dash between letters optional)."""
    return _names(text, term)


def _anchor_in(sentence: str, anchor: str) -> bool:
    text = normalise(sentence)
    if anchor.isalpha() and anchor.islower():  # a noun or metric word: plural and "encoder-decoder" are fine
        return re.search(rf"(?<!\w){re.escape(anchor)}s?(?!\w)", text, re.I) is not None
    return _names(text, anchor)


def cue_classes(sentence: str) -> set[str]:
    return {name for name, rx in CUE_CLASSES.items() if rx.search(sentence)}


def _keywords(text: str, skip: Sequence[str] = (), limit: int = CLAIM_MAX_KEYWORDS) -> tuple[str, ...]:
    """The content words of a clause: not function words, not the given terms; the longest `limit`, in order."""
    text = re.sub(r"\[[EG]?\d[^\]]*\]", " ", normalise(text))
    barred = {t.lower() for t in skip}
    words: list[str] = []
    for m in _WORD.finditer(text):
        w = m.group(0).lower().strip("-")
        if w not in _KEYWORD_STOP and w not in _STOP and w not in barred and w not in words:
            words.append(w)
    top = sorted(words, key=lambda w: -len(w))[:limit]
    return tuple(w for w in words if w in top)


def _stem(word: str) -> str:
    return word.lower()[:5]


def word_rarity(texts: Sequence[str]) -> dict[str, int]:
    """In how many of `texts` each word stem (`_shares`' first five letters) occurs."""
    counts: dict[str, int] = {}
    for text in texts:
        for st in {_stem(m.group(0)) for m in _WORD.finditer(normalise(text))}:
            counts[st] = counts.get(st, 0) + 1
    return counts


# How a finding is reported, not what it is: never a statement's key word.
_REPORTING = frozenset(
    {
        "previously",
        "reported",
        "report",
        "reports",
        "shows",
        "showing",
        "shown",
        "observe",
        "observed",
        "observes",
        "further",
        "found",
        "finds",
        "existing",
        "results",
        "result",
        "performance",
        "demonstrate",
        "demonstrates",
        "demonstrated",
        "table",
        "figure",
        "section",
        "respectively",
        "additionally",
        "moreover",
        "however",
        "including",
        "notably",
    }
)


def statement_keywords(
    sentence: str, rarity: Mapping[str, int], cue: re.Pattern[str] | None = None, limit: int = STATEMENT_KEYWORDS
) -> tuple[str, ...]:
    """A statement's key words, in sentence order: its `STATEMENT_KEYWORDS` content words that occur in the
    fewest evidence items (`rarity`), longer first on ties. The words every passage shares (the system's name,
    "attention", "model") would let any answer sentence on the topic pass as stating the point; the rare ones
    are what this sentence adds ("reduced effective resolution", "counteract"). The words of its `cue` (which
    chose the sentence: "outperforms", "establishing") and reporting words (`_REPORTING`) are left out: an
    answer states the same finding with other verbs."""
    text = _CITATION.sub(" ", normalise(sentence))
    cued = {w.lower() for m in (cue.finditer(text) if cue else ()) for w in _WORD.findall(m.group(0))}
    words = [w for w in _keywords(text, limit=10**6) if w not in cued and w not in _REPORTING]
    top = sorted(words, key=lambda w: (rarity.get(_stem(w), 0), -len(w)))[:limit]
    return tuple(w for w in words if w in top)


def _shares(sentence: str, keywords: Sequence[str]) -> int:
    low = normalise(sentence).lower()
    return sum(re.search(rf"(?<![a-z]){re.escape(k[:5])}", low) is not None for k in keywords)


# Named training methods: an optimizer, a learning-rate schedule, a kind of parallelism. Generic ML
# vocabulary, no paper terms. Optimizer names are case-sensitive ("Lion", not "lion").
_OPTIMIZER_NAMES = r"Adam[A-Za-z]*|SGD|RMS[Pp]rop|Adafactor|Adagrad|Adadelta|LAMB|LARS|Lion|Muon|Sophia|Shampoo"
METHOD_KINDS = {
    "hardware": re.compile(r"\b(?P<kind>[A-Z][A-Za-z]*\d[\w-]*)\s+(?:GPUs?|TPUs?)\b"),
    "regularization": _rx(r"\b(?P<kind>dropout|label[- ]smoothing|weight[- ]decay)\b"),
    "optimizer": re.compile(
        rf"(?<![\w-])(?:(?P<known>{_OPTIMIZER_NAMES})(?![\w-])|"
        r"(?P<named>[A-Z][\w-]*)(?=(?:\s*\[[^\]]*\])?\s+(?i:optimi[sz]er)\b))"
    ),
    "scheduler": _rx(
        r"\b(?P<kind>cosine|linear|step(?:-based|-wise|wise)?|multi-?step|exponential|polynomial|constant|"
        r"inverse[- ]square[- ]root|one-?cycle|piecewise)(?:[- ](?:annealing|decay))?(?:\s*\[[^\]]*\])?"
        r"\s+(?:(?:learning[- ]rate|lr)\s+)?(?:schedul\w*|annealing|decay)\b"
    ),
    "parallelism": _rx(
        r"\b(?P<kind>pipeline|data|tensor|model|sequence|context|expert|fully[- ]sharded(?: data)?)"
        r"[- ]parallel(?:ism)?\b"
        r"|(?-i:\b(?P<acronym>FSDP|ZeRO(?:-\d)?)\b)"
    ),
}


def training_methods(text: str) -> list[tuple[str, str, str]]:
    """(kind, key, label) for each named training method a text states, in order: "AdamW [23] optimizer"
    → ("optimizer", "adamw", "AdamW optimizer"), "a step-based scheduler" → ("scheduler", "step",
    "step-based scheduler"), "pipeline parallelism (PP)" → ("parallelism", "pipeline", "pipeline
    parallelism"). The key is what an answer must repeat; a method named twice is listed once."""
    text = normalise(text)
    found: list[tuple[int, str, str, str]] = []
    for kind, rx in METHOD_KINDS.items():
        for m in rx.finditer(text):
            if kind == "optimizer":
                name = m.group("known") or m.group("named")
                if name.lower() in _STOP:
                    continue
                key, label = name.lower(), f"{name} optimizer"
            else:
                word = (m.groupdict().get("acronym") or m.group("kind")).lower()
                key = re.sub(r"-?(?:based|wise)$", "", re.sub(r"[\s-]+", "-", word)).replace("multi-", "multi")
                label = re.sub(r"\s+", " ", _CITATION.sub("", m.group(0))).strip()
            found.append((m.start(), kind, key, label))
    out: list[tuple[str, str, str]] = []
    for _, kind, key, label in sorted(found):
        if all((kind, key) != (k, y) for k, y, _ in out):
            out.append((kind, key, label))
    return out


def make_claim(req: Requirement, sentence: str, rarity: Mapping[str, int] | None = None) -> Claim | None:
    """The claim a quantity-less sentence makes for a requirement, or None when nothing in it can be
    checked (fewer than two components for a connection, no cue word, no named term). `rarity`: in how many
    evidence items each word stem occurs (`word_rarity`), for a statement's key words."""
    text = normalise(sentence)
    if req.claim == "connection":
        classes = cue_classes(text)
        cue = next((c for c in CUE_CLASSES if c in classes), "")
        names = [t for t, _ in anchor_terms(text)][:CLAIM_MAX_ANCHORS]
        return Claim("connection", tuple(names), cue) if cue and len(names) >= 2 else None
    if req.claim == "role":
        terms = anchor_terms(text)
        for m in _ROLE_CUE.finditer(text):  # the first role cue that a component stands before
            before = [(t, p) for t, p in terms if p + len(t) <= m.start()]
            if before and m.start() - (before[-1][1] + len(before[-1][0])) <= ROLE_REACH_CHARS:
                who = before[-1][0]
                kw = _keywords(text[m.end() :], skip=[who])
                return Claim("role", (who,), "", kw, (len(kw) + 1) // 2) if kw else None
        return None
    if req.claim == "names":
        names = [t for t, _ in anchor_terms(text, nouns=False, metrics=True)][:CLAIM_MAX_ANCHORS]
        return Claim("names", tuple(names)) if names else None
    if req.claim == "methods":
        found = training_methods(text)
        if not found:
            return None
        return Claim("methods", tuple(lb for *_, lb in found), "", tuple(f"{k}:{y}" for k, y, _ in found))
    if req.claim == "topic":
        cue_hit = req.pattern.search(text)
        if not cue_hit:
            return None
        kw = _keywords(text[: cue_hit.start()] + " " + text[cue_hit.end() :])
        return Claim("topic", (), req.name, kw, (len(kw) + 1) // 2)
    if req.claim == "statement":
        # the cue only selects the sentence; the answer is checked on the sentence's key words, which a
        # paraphrase keeps ("precludes parallelization within training examples")
        if not req.pattern.search(text):
            return None
        kw = statement_keywords(text, rarity or {}, req.pattern)
        return Claim("statement", (), req.name, kw, -(-len(kw) * 2 // 3)) if len(kw) >= 3 else None
    return None


# ── Paper facts (fact_inventory.py): a verified sentence, checked on its values and names ────────────────
PAPER_FACT = "paper"  # the requirement name of a fact that comes from the paper-wide inventory
PAPER_MAX_VALUES, PAPER_MAX_NAMES = 8, 5
_POINTER_NUM = rf"[A-Z]?\.?{_NUM}"
_REFERENCE_NUMBER = re.compile(
    # a plural pointer takes every number of its list: "Sections 5 and 6", "Tables 2, 3 and 4"
    rf"\b(?:Tables|Figures|Figs\.|Sections|Eqs\.|Equations|Appendices|Algorithms|Chapters)\s*{_POINTER_NUM}"
    rf"(?:\s*(?:,\s*and|,|and|&|to|-)\s*{_POINTER_NUM})*"
    rf"|\b(?:Table|Tab\.|Figure|Fig\.|Section|Sec\.|Appendix|Eq\.|Equation|Algorithm|Chapter)\s*{_POINTER_NUM}"
    rf"(?:\s*-\s*{_POINTER_NUM})?"
    # a numbered step of a procedure ("Step 2"), not a step count ("step 100,000")
    r"|\bSteps?\s*\d{1,2}(?!\d|[,.]\d)",
    re.I,
)
# A hyphen between two numbers joins a range ("85-90", "5e-5-3e-5"): both ends are values. A hyphen inside a
# name is left alone ("GPT-2", "ImageNet-21k", "Wan2.2-14B"), so the number after it stays out.
_RANGE_END = re.compile(rf"(?<![\w.\-/\[])({_NUM}\s?%?)-(?=\d)")
# A minus sign: the value is read as its magnitude ("drops by -0.5" and "a drop of 0.5" are one value).
_MINUS = re.compile(r"(?:(?<=[\s(=:,;])|^)-(?=\.?\d)")
_SCALE_FACTOR = {"": 1, "K": 10**3, "M": 10**6, "B": 10**9}


def _value_matches(text: str, words: bool = False) -> Iterator[tuple[str, Decimal]]:
    """(as written, numeric value) for each number a text states in digits, a scale applied ("65 million" and
    "65M" are 65000000). A table, figure or section number is a pointer, not a value. `words`: number words
    count too ("six layers" states 6)."""
    plain = _REFERENCE_NUMBER.sub(" ", normalise(text))
    for _ in range(2):  # "2020-11-17": the second pass reaches the second hyphen
        plain = _RANGE_END.sub(r"\1 ", plain)
    for m in _NUMBER.finditer(_MINUS.sub(" ", plain)):
        raw = m.group(1)
        if not (words or raw[0].isdigit()):
            continue
        scale = _SCALES.get((m.group(2) or m.group(3) or m.group(4) or "").lower(), "")
        try:
            yield m.group(0).strip(), Decimal(_norm_value(raw)) * _SCALE_FACTOR[scale]
        except DecimalException:  # not a number, or an exponent past Decimal's range ("1e9999999")
            continue


def number_values(text: str, words: bool = False) -> set[Decimal]:
    return {v for _, v in _value_matches(text, words)}


def pointer_numbers(text: str) -> set[str]:
    """The table, figure, section and step numbers a text points at ("table 2"), which are not values."""
    return {" ".join(m.group(0).lower().split()) for m in _REFERENCE_NUMBER.finditer(normalise(text))}


def paper_claim(text: str, rarity: Mapping[str, int] | None = None) -> Claim:
    """The claim of a paper fact: its values and its named terms, one part each, and the key words that say
    what the sentence is about. An answer sentence on the same point (`need` of the key words) states the
    parts it holds, so a fact given without its baseline or its condition is `partial`. With no value and no
    name the fact is one part, stated like a statement (two thirds of the key words)."""
    values = list(dict.fromkeys(raw for raw, _ in _value_matches(text)))[:PAPER_MAX_VALUES]
    names = [t for t in dict.fromkeys(t for t, _ in _named(text)) if not number_values(t)][:PAPER_MAX_NAMES]
    kw = statement_keywords(text, rarity or {})
    need = -(-len(kw) // 3) if values or names else -(-len(kw) * 2 // 3)
    return Claim("fact", (*values, *names), "", kw, need)


def _states_anchor(sentence: str, anchor: str, stated: set[Decimal]) -> bool:
    values = number_values(anchor)
    return values <= stated if values else _anchor_in(sentence, anchor)


def claim_hits(claim: Claim, sentence: str) -> list[int]:
    """Indices into `claim.parts` an answer sentence states (before the provenance check)."""
    if claim.kind == "fact":
        if not (claim.anchors or claim.keywords) or _shares(sentence, claim.keywords) < claim.need:
            return []  # a fact with no value, name or key word is stated by nothing
        values = number_values(sentence)
        return [i for i, a in enumerate(claim.anchors) if _states_anchor(sentence, a, values)] if claim.anchors else [0]
    if claim.kind == "names":
        return [i for i, a in enumerate(claim.anchors) if _anchor_in(sentence, a)]
    if claim.kind == "methods":
        stated = {f"{k}:{y}" for k, y, _ in training_methods(sentence)}
        return [i for i, key in enumerate(claim.keywords) if key in stated]
    if claim.kind == "connection":
        classes = cue_classes(sentence)
        cue_ok = claim.cue in classes or (claim.cue == "link" and bool(classes))
        return [0] if cue_ok and all(_anchor_in(sentence, a) for a in claim.anchors) else []
    if claim.kind == "role":
        ok = _anchor_in(sentence, claim.anchors[0]) and _shares(sentence, claim.keywords) >= claim.need
        return [0] if ok else []
    if claim.kind == "statement":
        return [0] if _shares(sentence, claim.keywords) >= claim.need else []
    topic_ok = TOPIC_CUES[claim.cue].search(normalise(sentence)) is not None
    return [0] if topic_ok and _shares(sentence, claim.keywords) >= claim.need else []


# ── Claim terms (FYP-203, `V2_FACT_CLAIMS=on`) ──────────────────────────────
# A value fact used to be checked on its values alone, so "Adam with warmup_steps = 4000" counted as the
# learning-rate fact although it drops the schedule's shape, and "36M sentences" as the data fact although
# it drops the 32000-token vocabulary. Under `claims/1` such a fact also carries the key terms of its
# sentence (what the values mean: the mechanism, condition, comparison, formula or structure), and the
# values no quantity binds; an answer states it only with both. Generic cue words, no paper terms.
CLAIM_TERMS = 4  # key terms a value fact keeps: the rarest content words of its sentence not already a part
CLAIM_TERMS_NEED = 1 / 2  # the share of them an answer sentence citing the fact must state
CLAIM_MAX_VALUES = 3  # unbound values a value fact keeps as parts of its own
# How a sentence reports its values, not what they mean: never a key term ("we trained ... consisting of").
_CLAIM_FILLER = frozenset(
    {
        "train",
        "trained",
        "training",
        "trains",
        "used",
        "using",
        "uses",
        "employ",
        "employed",
        "employs",
        "contain",
        "contained",
        "containing",
        "contains",
        "consisting",
        "consist",
        "consists",
        "described",
        "describe",
        "throughout",
        "paper",
        "took",
        "take",
        "takes",
        "taken",
        "total",
        "standard",
        "approximately",
        "around",
        "roughly",
        "about",
        "given",
        "gives",
        "provide",
        "provided",
        "provides",
        "achieve",
        "achieves",
        "achieved",
        "obtain",
        "obtained",
        "obtains",
        "reach",
        "reaches",
        "reached",
        "setup",
        "experiments",
    }
)
# A year: a 4-digit 19xx / 20xx number after a capitalised name or month ("WMT 2014", "December 2018", "Hutter,
# 2017"), an "et al." or an opening parenthesis ("(2017)"). Not a bare 2048 ("a sequence length of 2048").
_YEAR = re.compile(r"(?:\b[A-Z][\w-]*,?\s+|\bal\.,?\s*|\()((?:19|20)\d\d)[a-z]?\b")
QUALIFIER_CUES = {
    "formula": re.compile(r"\$[^$]*[=^_\\][^$]*\$|\b[A-Za-z]+\([^()]*\)\s*=|[√∑∏]|\bformula\b|\bproportional", re.I),
    "comparison": _rx(
        r"\b(?:than|compared (?:to|with)|versus|vs\.?|outperform\w*|surpass\w*|better|worse|higher|lower|fewer|"
        r"fraction of|relative to|improv\w+|reduc\w+|gains?|drops?)\b"
    ),
    "condition": _rx(
        r"\b(?:when|if|unless|under|without|only|except|during|before|after|at (?:test|inference|"
        r"training) time|for (?:the )?(?:base|big|large|small|default)\b)\b"
    ),
    "mechanism": _rx(
        r"\b(?:by|via|through|so that|in order to|allows?|enables?|computes?|computed|maps?|projects?|"
        r"applies|applied|instead of|replac\w+|counteract\w*|because|due to|thereby|according to)\b"
    ),
    "structure": _rx(
        r"\b(?:consists? of|composed of|compris\w+|stack of|made up of|in between|followed by|sub-?layers?)\b"
    ),
}


def claims_version() -> str:
    """`claims/1` unless `V2_FACT_CLAIMS=off` (`fact-plan/4`, values-only checks). An empty value is unset."""
    value = (os.getenv("V2_FACT_CLAIMS") or DEFAULT_CLAIMS).strip().lower()
    if value not in ("on", "off"):
        raise ValueError("V2_FACT_CLAIMS must be on or off")
    return CLAIMS_VERSION if value == "on" else "off"


def plan_schema() -> str:
    return CLAIMS_PLAN_SCHEMA if claims_version() != "off" else PLAN_SCHEMA


def qualifier_kinds(sentence: str) -> tuple[str, ...]:
    """The kinds of qualifier a sentence attaches to its values, in `QUALIFIER_CUES` order."""
    text = _CITATION.sub(" ", normalise(sentence))
    return tuple(kind for kind, rx in QUALIFIER_CUES.items() if rx.search(text))


def claim_terms(
    sentence: str, rarity: Mapping[str, int], skip: Sequence[str] = (), limit: int = CLAIM_TERMS
) -> tuple[str, ...]:
    """A value fact's key terms, in sentence order: its rarest content words (`statement_keywords`) that are
    not one of the `skip` phrases' words (its subject terms, quantity texts, method names): what the values
    mean, which an answer that copies the values alone leaves out."""
    barred = {_stem(w.strip("-")) for phrase in skip for w in _WORD.findall(normalise(phrase))}
    words = [
        w
        for w in statement_keywords(sentence, rarity, limit=10**6)
        if _stem(w) not in barred and w not in _CLAIM_FILLER
    ]
    top = sorted(words, key=lambda w: (rarity.get(_stem(w), 0), -len(w)))[:limit]
    return tuple(w for w in words if w in top)


def unbound_values(sentence: str, qs: Sequence[Quantity], limit: int = CLAIM_MAX_VALUES) -> tuple[str, ...]:
    """The numbers a sentence states (as written) that none of its quantities `qs` holds, nor a small count
    (an integer of at most 12, as in "two sub-layers") or a year ("WMT 2014"): "32000" in "36M sentences ... a
    32000 word-piece vocabulary", whose unit no quantity knows."""
    held = set().union(*(number_values(q.text) for q in qs)) if qs else set()
    plain = _CITATION.sub(" ", normalise(sentence))  # "[31, 26]" points at references
    years = {m.group(1) for m in _YEAR.finditer(plain)}
    out: list[str] = []
    for raw, value in _value_matches(plain):
        whole = value == value.to_integral_value()
        if value in held or (whole and abs(value) <= 12) or raw in years or raw in out:
            continue
        out.append(raw)
    return tuple(out[:limit])


# ── The plan ────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class PlannedFact:
    id: str  # "F1"
    requirement: str
    priority: str  # "required" | "optional"
    eid: str  # the evidence item it comes from ("E6")
    stage: str  # the last segment of its section ("Training DeepEncoder")
    section: str  # the full section path
    subjects: tuple[str, ...]
    quantities: tuple[Quantity, ...]
    text: str
    also: tuple[str, ...] = ()  # other evidence items that repeat it (chunks overlap by a sentence)
    claim: Claim | None = None  # a quantity-less fact (`quantities` empty), or the methods a quantity fact names
    conditions: tuple[str, ...] = ()
    # `claims/1` (FYP-203): a value fact's key terms and the share of them an answer must state, the values no
    # quantity binds, and the kinds of qualifier its sentence gives (`qualifier_kinds`). Empty otherwise.
    terms: tuple[str, ...] = ()
    need: int = 0
    values: tuple[str, ...] = ()
    qualifiers: tuple[str, ...] = ()

    @property
    def eids(self) -> tuple[str, ...]:
        return (self.eid, *self.also)

    @property
    def extra_parts(self) -> tuple[str, ...]:
        """The `claims/1` parts, after the quantities and the claim: each unbound value, then the key terms."""
        kinds = f" ({', '.join(self.qualifiers)})" if self.qualifiers else ""
        return tuple(f"value {v}" for v in self.values) + (
            (f"key terms{kinds}: {', '.join(self.terms)}",) if self.terms else ()
        )

    @property
    def parts(self) -> tuple[str, ...]:
        """What the fact asks an answer to state, one label per checkable part: its quantities, then the
        parts of its claim, then (`claims/1`) its unbound values and key terms."""
        return tuple(q.label for q in self.quantities) + (self.claim.parts if self.claim else ()) + self.extra_parts

    def as_dict(self) -> dict:
        """The debug record; the `claims/1` fields only when set, so a `fact-plan/4` record is unchanged."""
        out = asdict(self)
        for key in ("terms", "need", "values", "qualifiers"):
            if not out[key]:
                del out[key]
        return out


def _evidence_items(evidence: str) -> Iterator[tuple[str, str, str, str]]:
    """(E id, kind, section, body) for each [E#] item; kind is "", "figure" or "table"."""
    for part in re.split(r"(?m)^(?=\[[EG]\d+\])", evidence):
        # meta is "(section, p.N)", "(section)" or "(p.N)"; a heading may hold one "(Stage 2)"
        m = re.match(r"\[(E\d+)\]( figure| table)?(?: \(((?:[^()\n]|\([^()\n]*\))*)\))?\s*", part)
        if m:
            meta = m.group(3) or ""
            section = re.sub(r",\s*p\.[\d\s,\-–]+$", "", meta).strip()
            yield m.group(1), (m.group(2) or "").strip(), section, part[m.end() :]


def _sentences(body: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+(?=[A-Z0-9])", body.replace("\n", " ")) if s.strip()]


def _classify(
    field_name: str,
    sentence: str,
    qs: Sequence[Quantity],
    section: str = "",
    system: str = "",
    rarity: Mapping[str, int] | None = None,
) -> tuple[Requirement, Claim | None] | None:
    """The first requirement (in `CLASSIFY_ORDER`) the sentence meets, with its claim when the fact is
    quantity-less. A requirement without a claim needs a quantity. A "connection" sentence with a quantity
    stays a quantity fact; one without is judged by its cue words alone. A "role" sentence with a quantity
    is a size or a setting, not a role. A "names" / "topic" sentence is a claim even with numbers: the
    numbers there are results, and results have their own field. A "methods" sentence keeps its quantities
    and adds the training methods it names; without a quantity, the methods alone make the fact. A
    "statement" is a claim even with numbers, too. `section`: the sentence's section; a requirement with
    `sections` reads the sections it names, the others the field's own (`_own_section`). A `self_ref`
    requirement takes only a sentence about the paper's own work (`system`: the main system's name)."""
    reqs = {r.name: r for r in FIELD_REQUIREMENTS[field_name]}
    for name in CLASSIFY_ORDER[field_name]:
        r = reqs[name]
        if not _reads(field_name, r, section) or (r.self_ref and not _about_own_work(sentence, system)):
            continue
        if r.sizes:
            if any(q.unit in SIZE_UNITS for q in qs):
                return r, None
        elif r.pattern.search(sentence) or (r.claim == "connection" and not qs):
            if r.claim == "methods":
                claim = _methods_claim(r, sentence, qs)
                if qs or claim:
                    return r, claim
            elif not r.claim:
                if qs:
                    return r, None
            elif r.claim == "connection" and qs:
                return r, None
            elif r.claim != "role" or not qs:
                claim = make_claim(r, sentence, rarity)
                if claim:
                    return r, claim
    return None


def _own_section(field_name: str, section: str) -> bool:
    """A section of the field's own: not related-work-like, not another field's (`_FIELD_OTHER_SECTIONS`)."""
    other = _FIELD_OTHER_SECTIONS.get(field_name)
    return not (_OTHER_WORK.search(section) or (other and other.search(section)))


def _reads(field_name: str, req: Requirement, section: str) -> bool:
    if req.sections is None:
        return _own_section(field_name, section)
    return not _NEVER_SECTIONS.search(section) and bool(req.sections.search(section))


def _about_own_work(sentence: str, system: str = "") -> bool:
    """The sentence speaks of the paper's own work: "we", "our", "this work", or the main system's name."""
    return bool(_SELF_REFERENCE.search(sentence)) or bool(system and _names(sentence, system))


def _methods_claim(req: Requirement, sentence: str, qs: Sequence[Quantity]) -> Claim | None:
    """The training methods a sentence names, less one that is a setting of its own quantities ("data
    parallelism (DP) of 40" is the setting, not a separate method)."""
    claim = make_claim(req, sentence)
    settings = {q.unit for q in qs}
    keep = [i for i, label in enumerate(claim.anchors) if label.lower() not in settings] if claim else []
    if not claim or not keep:
        return None
    return Claim("methods", tuple(claim.anchors[i] for i in keep), "", tuple(claim.keywords[i] for i in keep))


def _connection_claim(field_name: str, sentence: str) -> tuple[Requirement, Claim] | None:
    """The connection a sentence states, if the field has a "connection" requirement and the sentence
    names two or more components with a cue word (whether or not it also states quantities)."""
    for r in FIELD_REQUIREMENTS[field_name]:
        if r.claim == "connection":
            claim = make_claim(r, sentence)
            return (r, claim) if claim else None
    return None


def _bind_subjects(sentence: str, qs: list[tuple[Quantity, int]]) -> tuple[Quantity, ...]:
    """Give each unit-less quantity its subject term when a sentence has two or more of them ("an 80M
    SAM-base and a 300M CLIP-large", "SAM-base (80M) and CLIP-large (300M)"): that is where a number
    can change owner. See `_assign`; no binding when it finds no consistent one."""
    unitless = [i for i, (q, _) in enumerate(qs) if not q.unit]
    out = [q for q, _ in qs]
    if len(unitless) >= 2:
        text = normalise(sentence)
        spans = [(qs[i][1], qs[i][1] + len(qs[i][0].text)) for i in unitless]
        terms = _assign(subject_terms(text), text, spans, BIND_CHARS)
        for i, term in zip(unitless, terms, strict=True) if terms else ():
            q = qs[i][0]
            out[i] = Quantity(q.value, q.scale, q.unit, q.text, term)
    return tuple(out)


_CITATION = re.compile(r"\[[EG]?\d+(?:\s*,\s*[EG]?\d+)*\]")


def _assign(
    terms: Sequence[tuple[str, int]], text: str, spans: Sequence[tuple[int, int]], limit: int
) -> list[str] | None:
    """The subject term of each quantity span, all taken on the same side: the nearest term after each
    number ("80M SAM-base") or the nearest before it ("SAM-base (80M)", "SAM-base [17] has 80M"). A side
    is valid when every span finds a term within `limit` characters (citations not counted) and, for
    two or more spans, the terms differ. Of two valid sides the closer wins; None when neither is."""
    best: tuple[int, list[str]] | None = None
    for side in ("after", "before"):
        picked: list[str] = []
        total = 0
        for a, b in spans:
            if side == "after":
                after = [(t, p) for t, p in terms if p >= b]
                pick = min(after, key=lambda tp: tp[1]) if after else None
                gap = text[b : pick[1]] if pick else ""
            else:
                before = [(t, p) for t, p in terms if p + len(t) <= a]
                pick = max(before, key=lambda tp: tp[1]) if before else None
                gap = text[pick[1] + len(pick[0]) : a] if pick else ""
            dist = len(_CITATION.sub("", gap).strip())
            if pick is None or dist > limit:
                break
            picked.append(pick[0])
            total += dist
        else:
            if len(set(picked)) == len(picked) and (best is None or total < best[0]):
                best = (total, picked)
    return best[1] if best else None


@dataclass(frozen=True)
class _Candidate:
    req: Requirement
    eid: str
    stage: str
    section: str
    quantities: tuple[Quantity, ...]
    text: str
    example: bool
    claim: Claim | None = None
    also: list[str] = field(default_factory=list)

    @property
    def keys(self) -> frozenset:
        return _keys(self.claim, self.quantities) | frozenset(("condition", c) for c in condition_terms(self.text))


def condition_terms(text: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            c.lower()
            for c in re.findall(r"\b(base|big|small|large|tiny|default)\s+(?:model|configuration)\b", text, re.I)
        )
    )


def _keys(claim: Claim | None, qs: Sequence[Quantity]) -> frozenset:
    """What a repeat of a fact repeats: its quantities and its claim."""
    return frozenset((q.value, q.scale, q.unit) for q in qs) | (claim.keys if claim else frozenset())


def build_plan(field_name: str, evidence: str, system: str = "", claims: bool | None = None) -> list[PlannedFact]:
    """The plan for a field with requirements (else []). A sentence with no quantity is a fact only when it
    makes a checkable claim (`make_claim`). Text items only (figure descriptions are VLM
    output, table rows go through the row CHECKLIST); sentences in related-work-like sections are
    skipped. A sentence whose quantities all appear in an earlier fact is a repeat: it is skipped, and
    its item joins that fact's provenance (`also`), since chunks overlap by a sentence.
    Required facts are interleaved by requirement, in plan order, evidence order within each, and chosen
    by `_select_required` up to `PLAN_MAX_REQUIRED`; the rest become optional, up to `PLAN_MAX_OPTIONAL`.
    An author note (`_AUTHOR_NOTE`) gives no facts. Every other text item with a sentence that states the
    whole fact (`_states`) joins its provenance too, so an answer citing either item cites the fact.
    A requirement with `sections` reads those sections instead of the field's own (`_reads`; `system`: the
    main system's name, for `self_ref`). A statement is never a chunk-edge fragment (`statement_fragment`), and
    one restating an earlier statement (`_restates`) joins its provenance. Statement facts are taken one
    evidence item at a time (`_spread`); a field with only statement requirements keeps
    `STATEMENT_MAX_REQUIRED`.
    `claims` (default: `V2_FACT_CLAIMS`, on unless set to off; FYP-203): a fact checked by its values or
    method names alone also gets its sentence's key terms (`claim_terms`), its unbound values
    (`unbound_values`) and qualifier kinds; which facts are chosen does not change."""
    if field_name not in FIELD_REQUIREMENTS:
        return []
    if claims is None:
        claims = claims_version() != "off"
    rarity = word_rarity([body for _, kind, _, body in _evidence_items(evidence) if not kind])
    raw: list[_Candidate] = []
    texts: list[tuple[str, list[str]]] = []
    for eid, kind, section, body in _evidence_items(evidence):
        if kind or _AUTHOR_NOTE.search(body):
            continue
        texts.append((eid, _sentences(body)))
        own = _own_section(field_name, section)
        if not any(_reads(field_name, r, section) for r in FIELD_REQUIREMENTS[field_name]):
            continue
        for sent in _sentences(body):
            found = quantities(sent)
            hits = [h for h in (_classify(field_name, sent, [q for q, _ in found], section, system, rarity),) if h]
            if statement_fragment(sent):  # a chunk edge ("of the values, where ..."), not a whole point
                hits = [h for h in hits if not (h[1] and h[1].kind == "statement")]
            if own and found and not any(c and c.kind != "methods" for _, c in hits):
                # a sentence with numbers can also state how components connect: that is a fact of its own
                hits += [h for h in (_connection_claim(field_name, sent),) if h]
            for req, claim in hits:
                with_numbers = not claim or claim.kind == "methods"
                keys = _keys(claim, [q for q, _ in found] if with_numbers else [])
                keys |= frozenset(("condition", c) for c in condition_terms(sent))
                # a repeat: the same quantities in the same section, or in the neighbouring item (chunks
                # overlap by a sentence); a later stage restating a value keeps its own fact
                repeated = [
                    c
                    for c in raw
                    if (keys <= c.keys and (c.section == section or abs(int(c.eid[1:]) - int(eid[1:])) == 1))
                    or _restates(claim, c.claim)
                ]
                if repeated:
                    if eid != repeated[0].eid and eid not in repeated[0].also:
                        repeated[0].also.append(eid)
                    continue
                stage = re.sub(r"^\s*[\d.]+\s*", "", section.split(">")[-1]).strip() if section else ""
                raw.append(
                    _Candidate(
                        req,
                        eid,
                        stage,
                        section,
                        _bind_subjects(sent, found) if with_numbers else (),
                        normalise(sent)[:FACT_TEXT_CHARS],
                        bool((_EXAMPLE_WORDS if claim and claim.kind == "statement" else _EXAMPLE).search(sent)),
                        claim,
                    )
                )
    order = [r.name for r in FIELD_REQUIREMENTS[field_name]]
    queues = {
        name: _spread([c for c in raw if c.req.name == name and c.req.priority == "required" and not c.example])
        for name in order
    }
    interleaved: list[_Candidate] = []
    while any(queues.values()):
        for name in order:
            if queues[name]:
                interleaved.append(queues[name].pop(0))
    statements_only = all(r.claim == "statement" for r in FIELD_REQUIREMENTS[field_name])
    cap = STATEMENT_MAX_REQUIRED if statements_only else PLAN_MAX_REQUIRED
    chosen = {id(c) for c in _select_required(FIELD_REQUIREMENTS[field_name], interleaved, cap)}
    required = [c for c in interleaved if id(c) in chosen]
    optional = [c for c in interleaved if id(c) not in chosen] + [c for c in raw if c not in interleaved]
    plan: list[PlannedFact] = []
    for priority, group in (("required", required), ("optional", optional[: min(PLAN_MAX_OPTIONAL, cap)])):
        for c in group:
            subjects = tuple(dict.fromkeys(t for t, _ in subject_terms(c.text)))
            also = [*c.also, *(e for e, sents in texts if e != c.eid and e not in c.also and _states(c, sents))]
            extra = _claim_extra(c, subjects, rarity) if claims else {}
            plan.append(
                PlannedFact(
                    f"F{len(plan) + 1}",
                    c.req.name,
                    priority,
                    c.eid,
                    c.stage,
                    c.section,
                    subjects,
                    c.quantities,
                    c.text,
                    tuple(also),
                    c.claim,
                    condition_terms(c.text),
                    **extra,
                )
            )
    return plan


def _claim_extra(c: _Candidate, subjects: Sequence[str], rarity: Mapping[str, int]) -> dict:
    """The `claims/1` fields of a fact: for one checked by values or method names alone (a quantity fact, or a
    methods claim) its key terms and unbound values; for a claim checked on its words or named parts
    (statement, role, topic, connection, names) only the values its sentence states, which that check never
    asked for ("41.0 BLEU ... at less than 1/4 the training cost"). Never for an inventory fact, whose claim
    holds its values already."""
    # `c.text` is cut at FACT_TEXT_CHARS: a cut word or number ("32000" → "320") is no part of the fact
    text = c.text.rsplit(" ", 1)[0] if len(c.text) >= FACT_TEXT_CHARS else c.text
    values = unbound_values(text, c.quantities)
    if c.claim and c.claim.kind == "fact":
        return {}
    if c.claim and c.claim.kind != "methods":
        return {"values": values, "qualifiers": qualifier_kinds(text)} if values else {}
    skip = [*subjects, *(q.text for q in c.quantities), *(c.claim.anchors if c.claim else ())]
    skip += [q.subject for q in c.quantities if q.subject] + [u for q in c.quantities for u in (q.unit,) if u]
    terms = claim_terms(text, rarity, skip)
    if not (terms or values):
        return {}
    return {
        "terms": terms,
        "need": math.ceil(len(terms) * CLAIM_TERMS_NEED) if terms else 0,
        "values": values,
        "qualifiers": qualifier_kinds(text),
    }


def _states(c: _Candidate, sentences: Sequence[str]) -> bool:
    """One of `sentences` states the whole fact: every quantity (with its bound subject term) and every
    part of its claim."""
    for sent in sentences:
        stated = [q for q, _ in quantities(sent)]
        if not all(any(same_quantity(q, a) for a in stated) for q in c.quantities):
            continue
        if any(q.subject and not _names(sent, q.subject) for q in c.quantities):
            continue
        if c.claim and len(set(claim_hits(c.claim, sent))) < len(c.claim.parts):
            continue
        if c.quantities or c.claim:
            return True
    return False


_FRAGMENT_END = re.compile(r"[.!?:]\W*$")


_POINTER = _rx(
    r"^\W*(?:as (?:shown|seen|reported) in\s+)?(?:tables?|figures?|figs?\.?)\s*\w+\s*"
    r"(?:shows?|reports?|presents?|lists?|summari[sz]es|gives?|contains?)\b"
)
POINTER_MAX_WORDS = 15


def statement_fragment(sentence: str) -> bool:
    """Not a whole point: a piece of a sentence that a chunk boundary cut (it opens in lower case or ends
    without a full stop), or a short pointer to a table or figure ("Table 1 shows results for RAG along with
    state-of-the-art models.")."""
    text = _CITATION.sub("", normalise(sentence)).strip()
    if not text or text[0].islower() or not _FRAGMENT_END.search(text):
        return True
    return bool(_POINTER.search(text)) and len(text.split()) <= POINTER_MAX_WORDS


def _restates(claim: Claim | None, earlier: Claim | None) -> bool:
    """Two statements that share at least two thirds of the shorter one's key words (by `_shares` stem) say
    the same thing ("we employ a residual connection ... followed by layer normalization", once per stack)."""
    if not (claim and earlier and claim.kind == earlier.kind == "statement"):
        return False
    short, long_ = sorted((claim.keywords, earlier.keywords), key=len)
    return 3 * _shares(" ".join(long_), short) >= 2 * len(short)


# A decimal that is a measured value, not a heading or label number ("Section 3.2", "Table 3.1", "Eq. 2.1").
_DECIMAL_VALUE = re.compile(r"(?<!\bSection )(?<!\bTable )(?<!\bFigure )(?<!\bEq\. )(?<![\w.\[])\d+\.\d+(?![.\d])")


def carries_value(text: str) -> bool:
    """The sentence states a measured value: a quantity written in digits (`quantities`: "40K sentences", not
    "the two components") or a decimal ("28.4 BLEU", "0.9 BLEU worse"), not only a heading, table or citation
    number."""
    plain = _CITATION.sub(" ", text)
    return any(re.search(r"\d", q.text) for q, _ in quantities(plain)) or bool(_DECIMAL_VALUE.search(plain))


def _spread(cands: list[_Candidate]) -> list[_Candidate]:
    """Statement facts one evidence item at a time (each item's best, then its second...): a passage with many
    cue words must not fill the plan while the next passage's point is left out. Within an item the sentence
    with more cue words comes first ("outperforming ... achieves superior performance" before "rank the
    videos (1 worse - 5 best)"), then evidence order. Statements that carry a value (`carries_value`) come
    before those that carry none, each spread the same way: the plan of a results field must not leave a
    headline score optional for a sentence with no number ("despite the lack of task-specific tuning ...").
    Other facts keep evidence order."""
    if not cands or any(not c.claim or c.claim.kind != "statement" for c in cands):
        return cands

    def spread(group: list[_Candidate]) -> list[_Candidate]:
        by_item: dict[str, list[_Candidate]] = {}
        for c in sorted(group, key=lambda c: -len(c.req.pattern.findall(c.text))):
            by_item.setdefault(c.eid, []).append(c)
        by_item = {e: by_item[e] for e in dict.fromkeys(c.eid for c in group)}
        return [c for c in chain.from_iterable(zip_longest(*by_item.values())) if c is not None]

    valued = [c for c in cands if carries_value(c.text)]
    return spread(valued) + spread([c for c in cands if not carries_value(c.text)])


def _select_required(
    reqs: Sequence[Requirement], interleaved: Sequence[_Candidate], cap: int = PLAN_MAX_REQUIRED
) -> list[_Candidate]:
    """The required facts, at most `cap`, taken in three passes:
    1. the first fact of each requirement;
    2. for a `per_stage` requirement (training `implementation`), its facts one stage (section) at a time,
       the first of each stage, then the second..., until it holds `PLAN_STAGE_SLOTS`: every stage's
       optimizer, rate and hardware come before a further data count;
    3. the rest in interleaved order.
    With the cap at 12, the stage-2 settings of a two-stage paper are no longer cut for a fourth count of
    one dataset."""
    picked: list[_Candidate] = []

    def take(c: _Candidate) -> None:
        if len(picked) < cap and all(c is not p for p in picked):
            picked.append(c)

    for r in reqs:
        first = next((c for c in interleaved if c.req.name == r.name), None)
        if first:
            take(first)
    for r in reqs:
        if not r.per_stage:
            continue
        by_stage: dict[str, list[_Candidate]] = {}
        for c in interleaved:
            if c.req.name == r.name:
                by_stage.setdefault(c.section, []).append(c)
        for c in chain.from_iterable(zip_longest(*by_stage.values())):
            if sum(p.req.name == r.name for p in picked) >= PLAN_STAGE_SLOTS:
                break
            if c is not None:
                take(c)
    for c in interleaved:
        take(c)
    return picked


# The plan's closing rule. `VALUES_RULE` is the `fact-plan/4` wording; `CLAIMS_RULE` (`claims/1`, FYP-203) replaces
# it when a fact carries key terms: the writer kept "N = 6" and "warmup_steps = 4000" and dropped the encoder's
# two sub-layers and the schedule's shape, because the rule asked for numbers and "one dense clause".
# `VALUES_RULE` asked the first call to "join related facts into one dense clause and leave out optional facts":
# 23 of 42 lost reference facts sat in fields whose draft used at most 75% of its word limit, and the writer
# stopped where the plan ended (writer_underwrite_review.md, cause 1 and fix C). Compression is now the
# over-limit rewrite's instruction only (`_rewrite_to_fit`), and `FLOOR_RULE` follows the values rule.
VALUES_RULE = (
    "State every required fact with its subject and stage, and each number with its unit exactly "
    "as the evidence gives it; cite the fact's evidence id. Leave out restatements and remarks "
    "about what the excerpts do not cover."
)
FLOOR_RULE = (
    "The required facts are a floor, not the whole answer: when they leave words unused, add the optional "
    "facts, then answer the rest of the question from the evidence."
)
CLAIMS_RULE = (
    "State every required fact whole: its subject and stage, each value with its unit exactly as the evidence "
    "gives it, and its key terms, which say what the values mean: the mechanism (how or why), the condition "
    "(when, for which setting or split), the comparison (against what) or the formula the fact gives. A sentence "
    "that lists a fact's values without its key terms does not state the fact. Cite the fact's evidence id. To "
    "stay within the word limit, leave out optional facts, restatements and remarks about what the excerpts do "
    "not cover; join two facts in one clause only when each keeps its key terms."
)


def plan_prompt(plan: Sequence[PlannedFact]) -> str:
    """The FACT PLAN block for the writer prompt ("" for an empty plan)."""
    if not plan:
        return ""

    def line(f: PlannedFact) -> str:
        if f.claim and f.claim.kind == "fact":  # a verified sentence: shown whole, its parts are in it
            return f"- {f.id} [{f.eid}] {f.stage + ': ' if f.stage else ''}{f.text}"
        stage = f", {f.stage}" if f.stage else ""
        # `claims/1`: the sentence whole (at most FACT_TEXT_CHARS), as its key terms may sit past the cut
        chars = FACT_TEXT_CHARS if f.terms or f.values else PROMPT_TEXT_CHARS
        text = f.text if len(f.text) <= chars else f.text[:chars].rsplit(" ", 1)[0] + " ..."
        return f"- {f.id} [{f.eid}] {f.requirement}{stage}: " + "; ".join(f.parts) + f' ("{text}")'

    req = [line(f) for f in plan if f.priority == "required"]
    opt = [line(f) for f in plan if f.priority == "optional"]
    parts = ["FACT PLAN (the supported facts this answer must keep, most important first)"]
    if req:
        parts += ["Required:", *req]
    if opt:
        parts += ["Optional, only if words remain:", *opt]
    paper_facts = any(f.claim and f.claim.kind == "fact" for f in plan)
    claims = any(f.terms for f in plan)
    parts.append(CLAIMS_RULE if claims else VALUES_RULE)
    if not (claims or paper_facts):  # a plan of paper facts says it in its own block below
        parts.append(FLOOR_RULE)
    if paper_facts:
        parts.append(
            "Each fact above is a sentence checked against its passage. State it completely: every value with "
            "its unit, every name, and the condition or baseline it gives. Never shorten a fact to its topic. "
            "The required facts are a floor: when they leave words unused, answer the rest of the question from "
            "the evidence."
        )
    if any(f.claim and f.claim.kind == "methods" for f in plan):
        parts.append(
            "Name every training method a fact lists (optimizer, learning-rate schedule, parallelism) as the "
            "evidence names it, in the clause with that stage's settings."
        )
    if any(f.claim and f.claim.kind == "statement" for f in plan):
        parts.append(
            "A statement fact is a point the evidence makes (a limitation, the core idea, how something is "
            "computed, an outcome, what a variant changes) with its key words: state that point in a clause of "
            "its own, with those terms, and cite its evidence id; keep its detail (what is compared, which "
            "condition, why), not just its topic."
        )
    if any(f.claim and f.claim.kind not in ("methods", "statement", "fact") for f in plan):
        parts.append(
            "A fact without a number lists the terms to name: for a connection, name the parts and how they "
            "join (in series, in parallel, composed of); for a role, say what the part does; for a benchmark, "
            "metric, breakdown or qualitative study, name it and say what it covers."
        )
    return "\n".join(parts)


# ── Coverage ────────────────────────────────────────────────────────────────
@dataclass
class FactCheck:
    status: str  # "written" | "partial" | "misattributed" | "missing"
    matched: list[int] = field(default_factory=list)  # indices into fact.parts, with all checks passed
    issues: list[str] = field(default_factory=list)


def cited_ids(sentence: str) -> set[str]:
    return {
        i if i[0] in "EG" else f"E{i}" for g in _CITE_GROUP.finditer(sentence) for i in re.split(r"\s*,\s*", g.group(1))
    }


def _stage_issue(fact: PlannedFact, sentence: str, plan_stages: dict[str, tuple[str, ...]]) -> str:
    """A stage-bound setting attributed to a sibling stage: the sentence names a sibling section's
    distinctive term and none of the fact's own ("In the DeepEncoder stage ... 3e-5" for a stage-2 rate)."""
    parent = fact.section.rpartition(">")[0].strip()
    own = set(_stage_terms(fact.stage))
    if not parent or not own:
        return ""
    others = {
        t
        for sec, terms in plan_stages.items()
        if sec != fact.section and sec.rpartition(">")[0].strip() == parent
        for t in terms
        if t not in own
    }
    if any(_names(sentence, t) for t in own):
        return ""
    named = sorted(t for t in others if _names(sentence, t))
    return f"stage: names {', '.join(named)}, not {', '.join(sorted(own))}" if named else ""


def check_fact(
    fact: PlannedFact, sentences: Sequence[str], plan_stages: dict[str, tuple[str, ...]] | None = None
) -> FactCheck:
    """Which of the fact's quantities the answer sentences state with all of: the same value, scale
    and unit; the bound subject term, if any, as the term nearest the number; no sibling stage in
    place of its own (stage-bound settings); and the fact's own [E#] cited in that sentence.
    "written": all of them; "partial": some; "misattributed": some are stated but fail a check
    (the reasons are in `issues`)."""
    plan_stages = plan_stages or {fact.section: _stage_terms(fact.stage)}
    if fact.claim and not fact.quantities:
        return _check_claim(fact, fact.claim, sentences)
    ok: set[int] = set()
    bad: set[int] = set()
    issues: list[str] = []
    for sent in sentences:
        stated = quantities(sent)
        norm = normalise(sent)
        cites = cited_ids(sent)
        bound = _answer_subjects(fact, stated, norm)
        for i, q in enumerate(fact.quantities):
            if i in ok or not any(same_quantity(q, a) for a, _ in stated):
                continue
            problems = []
            if not cites & set(fact.eids):
                problems.append(
                    f"provenance: {q.text} cites {', '.join(sorted(cites)) or 'nothing'}, not {'/'.join(fact.eids)}"
                )
            if q.subject and bound.get(i, "").lower() != q.subject.lower():
                problems.append(f"subject: {q.text} without {q.subject}")
            if fact.conditions and not all(_names(sent, c) for c in fact.conditions):
                problems.append(f"condition: {q.text} without {'/'.join(fact.conditions)}")
            if q.unit in STAGE_BOUND:
                issue = _stage_issue(fact, sent, plan_stages)
                if issue:
                    problems.append(issue)
            if problems:
                bad.add(i)
                issues += problems
            else:
                ok.add(i)
    if fact.claim:  # the training methods the fact names, as parts after its quantities
        c_ok, c_bad, c_issues = _claim_parts(fact, fact.claim, sentences)
        n = len(fact.quantities)
        ok |= {n + i for i in c_ok}
        bad |= {n + i for i in c_bad}
        issues += c_issues
    e_ok, e_bad, e_issues = _extra_parts(fact, sentences)
    ok |= e_ok
    bad |= e_bad - ok
    issues += e_issues
    if len(ok) == len(fact.parts):
        status = "written"
    elif ok:
        status = "partial"
    elif bad:
        status = "misattributed"
    else:
        status = "missing"
    return FactCheck(status, sorted(ok), list(dict.fromkeys(issues)))


def _check_claim(fact: PlannedFact, claim: Claim, sentences: Sequence[str]) -> FactCheck:
    """`check_fact` for a quantity-less fact: the sentence states the claim's parts (named terms and cue
    words, `claim_hits`) and cites the fact's own [E#]."""
    ok, bad, issues = _claim_parts(fact, claim, sentences)
    e_ok, e_bad, e_issues = _extra_parts(fact, sentences)
    ok, bad, issues = ok | e_ok, (bad | e_bad) - ok - e_ok, issues + e_issues
    size = len(fact.parts)
    status = "written" if len(ok) == size else "partial" if ok else "misattributed" if bad else "missing"
    return FactCheck(status, sorted(ok), list(dict.fromkeys(issues)))


def _claim_parts(fact: PlannedFact, claim: Claim, sentences: Sequence[str]) -> tuple[set[int], set[int], list[str]]:
    """The claim parts the sentences state with the fact's own [E#] (`ok`), those stated with another
    (`bad`), and the provenance issues."""
    ok: set[int] = set()
    bad: set[int] = set()
    issues: list[str] = []
    for sent in sentences:
        hits = [i for i in claim_hits(claim, sent) if i not in ok]
        cites = cited_ids(sent)
        for i in hits:
            if cites & set(fact.eids):
                ok.add(i)
            else:
                bad.add(i)
                issues.append(
                    f"provenance: {claim.parts[i]} cites {', '.join(sorted(cites)) or 'nothing'}, "
                    f"not {'/'.join(fact.eids)}"
                )
    return ok, bad - ok, issues


def _extra_parts(fact: PlannedFact, sentences: Sequence[str]) -> tuple[set[int], set[int], list[str]]:
    """The `claims/1` parts (indices into `fact.parts`) the sentences state: an unbound value when a sentence
    states that number, the key terms when a sentence shares `fact.need` of them (by 5-letter stem), either
    with the fact's own [E#] (`ok`) or another (`bad`); and the provenance issues."""
    offset = len(fact.quantities) + (len(fact.claim.parts) if fact.claim else 0)
    labels = fact.extra_parts
    wanted = [number_values(v) for v in fact.values]
    ok: set[int] = set()
    bad: set[int] = set()
    issues: list[str] = []
    for sent in sentences:
        stated = number_values(sent)
        hits = [i for i, v in enumerate(wanted) if v and v <= stated]
        if fact.terms and _term_hits(sent, fact.terms) >= fact.need and _anchors_value(fact, sent, stated):
            hits.append(len(wanted))
        own = bool(cited_ids(sent) & set(fact.eids))
        for i in hits:
            if offset + i in ok:
                continue
            if own:
                ok.add(offset + i)
            else:
                bad.add(offset + i)
                issues.append(
                    f"provenance: {labels[i]} cites {', '.join(sorted(cited_ids(sent))) or 'nothing'}, "
                    f"not {'/'.join(fact.eids)}"
                )
    return ok, bad - ok, issues


def _term_hits(sentence: str, terms: Sequence[str]) -> int:
    """How many key terms a sentence states: by 5-letter stem (`_shares`), but a term shorter than that as a
    whole word ("base" is not "baseline", "rate" not "rated")."""
    low = normalise(sentence).lower()
    return sum(
        re.search(rf"(?<![a-z]){re.escape(t[:5])}" + (r"s?(?![a-z])" if len(t) < 5 else ""), low) is not None
        for t in terms
    )


def _anchors_value(fact: PlannedFact, sentence: str, stated: set[Decimal]) -> bool:
    """The key terms count only in a sentence that states one of the fact's values or method names, so a
    numbers-only sentence is not completed by a neighbour that cites the same passage."""
    if not (fact.quantities or fact.values or (fact.claim and fact.claim.kind == "methods")):
        return True
    if any(same_quantity(q, a) for q in fact.quantities for a, _ in quantities(sentence)):
        return True
    if any(v and v <= stated for v in map(number_values, fact.values)):
        return True
    return bool(fact.claim and fact.claim.kind == "methods" and claim_hits(fact.claim, sentence))


def _answer_subjects(fact: PlannedFact, stated: Sequence[tuple[Quantity, int]], text: str) -> dict[int, str]:
    """For the fact's bound quantities that an answer sentence states, the term each is bound to there,
    by the same rule as in the evidence (`_assign`, with the looser `ANSWER_BIND_CHARS`)."""
    spans: dict[int, tuple[int, int]] = {}
    for i, q in enumerate(fact.quantities):
        hit = next(((pos, pos + len(a.text)) for a, pos in stated if same_quantity(q, a)), None) if q.subject else None
        if hit:
            spans[i] = hit
    terms = _assign(subject_terms(text), text, list(spans.values()), ANSWER_BIND_CHARS) if spans else None
    return dict(zip(spans, terms, strict=True)) if terms else {}


def plan_stages(plan: Sequence[PlannedFact]) -> dict[str, tuple[str, ...]]:
    return {f.section: _stage_terms(f.stage) for f in plan}


def coverage_report(
    plan: Sequence[PlannedFact], draft: Sequence[str], fitted: Sequence[str], final: Sequence[str]
) -> dict:
    """Each planned fact against the last writer call's pre-trim `draft`, the `fitted` (trimmed) answer
    and the `final` answer (after the citation cap), all as sentence lists:
    - kept: every quantity written, with subject, stage and provenance;
    - trimmed: the draft had quantities the trim removed;
    - misattributed: written, but with the wrong evidence id, subject or stage;
    - partial: some quantities written, none lost to the trim;
    - never_written: not in the draft.
    Required and optional facts are counted apart."""
    stages = plan_stages(plan)
    keys = ("kept", "partial", "trimmed", "misattributed", "never_written")
    out: dict = {
        "schema": COVERAGE_SCHEMA,
        "plan_schema": CLAIMS_PLAN_SCHEMA if any(f.terms or f.values for f in plan) else PLAN_SCHEMA,
        "required": {k: [] for k in keys},
        "optional": {k: [] for k in keys},
        "facts": {},
    }
    for f in plan:
        d, t, k = (check_fact(f, s, stages) for s in (draft, fitted, final))
        lost = sorted(set(d.matched) - set(t.matched))
        if k.status == "written":
            status = "kept"
        elif lost:
            status = "trimmed"
        elif k.status == "misattributed" or (k.issues and k.status != "written"):
            status = "misattributed"
        elif k.status == "partial":
            status = "partial"
        else:
            status = "never_written" if d.status == "missing" else "misattributed"
        out[f.priority][status].append(f.id)
        out["facts"][f.id] = {
            "status": status,
            "draft": d.status,
            "final": k.status,
            "missing": [label for i, label in enumerate(f.parts) if i not in k.matched],
            "trimmed": [f.parts[i] for i in lost],
            **({"issues": k.issues} if k.issues else {}),
        }
    return out


def required_written(plan: Sequence[PlannedFact], sentences: Sequence[str]) -> int:
    """How many required facts the sentences state in full (the rewrite's acceptance test)."""
    stages = plan_stages(plan)
    return sum(check_fact(f, sentences, stages).status == "written" for f in plan if f.priority == "required")
