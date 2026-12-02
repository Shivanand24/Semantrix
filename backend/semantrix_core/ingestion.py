"""Streaming Stack Exchange XML parser, text cleaner, and component-disjoint ground-truth builder."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
import random
import re
from typing import Iterator, Literal
from xml.etree import ElementTree as ET

from bs4 import BeautifulSoup


CodeBlockMode = Literal["keep", "truncate_blocks", "strip_blocks"]


@dataclass(slots=True)
class QuestionRecord:
    """Cleaned Stack Exchange question record."""

    id: str
    title: str
    body: str
    clean_text: str
    tags: list[str]
    creation_date: str


@dataclass(slots=True)
class DuplicateLink:
    """Raw LinkTypeId=3 duplicate relationship from PostLinks.xml."""

    source_post_id: str
    target_post_id: str
    creation_date: str


@dataclass(slots=True)
class LabeledPair:
    """Labeled pair for duplicate detection evaluation."""

    post_a_id: str
    post_b_id: str
    label: int  # 1 = duplicate, 0 = non-duplicate
    pair_type: str  # "duplicate", "hard_negative", "random_negative"
    flags: list[str] = field(default_factory=list)


_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_OPPOSITE_TERM_PAIRS: tuple[tuple[str, str], ...] = (
    ("enable", "disable"),
    ("allow", "prevent"),
    ("include", "exclude"),
    ("client", "server"),
    ("sync", "async"),
    ("synchronous", "asynchronous"),
    ("mutable", "immutable"),
    ("public", "private"),
    ("abstract", "interface"),
    ("inheritance", "composition"),
    ("sql", "nosql"),
    ("unit", "integration"),
    ("push", "pull"),
    ("encode", "decode"),
    ("serialize", "deserialize"),
    ("monolith", "microservice"),
    ("microservices", "monolith"),
)

_STOPWORDS = frozenset(
    {
        "the", "a", "an", "in", "on", "of", "for", "to", "is", "are", "was", "were",
        "be", "been", "with", "and", "or", "how", "do", "i", "what", "why", "when",
        "which", "that", "this", "it", "can", "should", "vs", "between", "from", "into",
    }
)


def clean_html_text(
    raw_html: str,
    code_mode: CodeBlockMode = "truncate_blocks",
    max_code_chars: int = 240,
) -> str:
    """Strip HTML tags cleanly while handling <pre><code> blocks explicitly."""
    if not raw_html:
        return ""

    soup = BeautifulSoup(raw_html, "lxml")

    if code_mode == "strip_blocks":
        for tag in soup.find_all("pre"):
            tag.replace_with(" [CODE_BLOCK] ")
    elif code_mode == "truncate_blocks":
        for tag in soup.find_all("pre"):
            code_text = _WHITESPACE_RE.sub(" ", tag.get_text(" ", strip=True))
            if len(code_text) > max_code_chars:
                code_text = code_text[:max_code_chars].rstrip() + "..."
            tag.replace_with(f" {code_text} ")

    text = soup.get_text(separator=" ", strip=True)
    return _WHITESPACE_RE.sub(" ", text).strip()


def parse_tags(raw_tags: str | None) -> list[str]:
    """Parse Stack Exchange <tag1><tag2> or |tag1|tag2| tag strings."""
    if not raw_tags:
        return []
    if "<" in raw_tags:
        return [t for t in raw_tags.replace("><", "|").strip("<>").split("|") if t]
    return [t for t in raw_tags.strip("|").split("|") if t]


def iter_questions(
    posts_xml_path: Path,
    code_mode: CodeBlockMode = "truncate_blocks",
) -> Iterator[QuestionRecord]:
    """Stream Posts.xml with iterparse + elem.clear(), yielding questions (PostTypeId='1') only."""
    context = ET.iterparse(posts_xml_path, events=("end",))
    for _event, elem in context:
        if elem.tag != "row":
            continue
        if elem.attrib.get("PostTypeId") != "1":
            elem.clear()
            continue

        post_id = elem.attrib.get("Id", "").strip()
        title = _WHITESPACE_RE.sub(" ", elem.attrib.get("Title", "")).strip()
        raw_body = elem.attrib.get("Body", "")
        body_clean = clean_html_text(raw_body, code_mode=code_mode)
        clean_text = f"{title}\n\n{body_clean}".strip() if body_clean else title
        tags = parse_tags(elem.attrib.get("Tags"))
        creation_date = elem.attrib.get("CreationDate", "")

        if post_id and title:
            yield QuestionRecord(
                id=post_id,
                title=title,
                body=body_clean,
                clean_text=clean_text,
                tags=tags,
                creation_date=creation_date,
            )
        elem.clear()


def iter_duplicate_links(post_links_xml_path: Path) -> Iterator[DuplicateLink]:
    """Stream PostLinks.xml with iterparse + elem.clear(), yielding LinkTypeId='3' duplicate links."""
    context = ET.iterparse(post_links_xml_path, events=("end",))
    for _event, elem in context:
        if elem.tag != "row":
            continue
        if elem.attrib.get("LinkTypeId") == "3":
            src = elem.attrib.get("PostId", "").strip()
            dst = elem.attrib.get("RelatedPostId", "").strip()
            if src and dst and src != dst:
                yield DuplicateLink(
                    source_post_id=src,
                    target_post_id=dst,
                    creation_date=elem.attrib.get("CreationDate", ""),
                )
        elem.clear()


class UnionFind:
    """Disjoint-set structure for resolving transitive duplicate chains (A -> B -> C)."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item
            return item
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            nxt = self.parent[item]
            self.parent[item] = root
            item = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _component_pairs(members: list[str]) -> list[tuple[str, str]]:
    """Return sorted canonical undirected pairs for a duplicate component."""
    sorted_members = sorted(members)
    pairs: list[tuple[str, str]] = []
    for i in range(len(sorted_members)):
        for j in range(i + 1, len(sorted_members)):
            pairs.append((sorted_members[i], sorted_members[j]))
    return pairs


def build_duplicate_components(
    valid_post_ids: set[str],
    links: list[DuplicateLink],
) -> tuple[dict[str, list[str]], set[tuple[str, str]], dict[str, int]]:
    """Resolve valid duplicate links into connected components and canonical undirected pairs."""
    uf = UnionFind()
    kept_links = 0
    dropped_missing = 0

    for link in links:
        if link.source_post_id not in valid_post_ids or link.target_post_id not in valid_post_ids:
            dropped_missing += 1
            continue
        uf.union(link.source_post_id, link.target_post_id)
        kept_links += 1

    components: dict[str, list[str]] = defaultdict(list)
    for pid in uf.parent:
        components[uf.find(pid)].append(pid)

    canonical_pairs: set[tuple[str, str]] = set()
    multi_link_components = 0
    for root, members in components.items():
        components[root] = sorted(members)
        if len(members) >= 3:
            multi_link_components += 1
        canonical_pairs.update(_component_pairs(components[root]))

    stats = {
        "raw_links": len(links),
        "kept_links": kept_links,
        "dropped_missing_post": dropped_missing,
        "duplicate_components": len(components),
        "multi_node_chain_components": multi_link_components,
        "resolved_duplicate_pairs": len(canonical_pairs),
    }
    return dict(components), canonical_pairs, stats


def split_components_disjoint(
    components: dict[str, list[str]],
    target_eval_positives: int = 120,
    target_dev_positives: int = 120,
    max_pairs_per_component: int = 2,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]], set[str]]:
    """Partition duplicate components disjointly into eval, dev, and working positives.

    Splitting by connected component guarantees zero transitive pair/post leakage
    across held-out eval, dev threshold-tuning, and working splits. Capping
    sampled pairs per component prevents mega-hub components from dominating eval.
    """
    rng = random.Random(seed)
    comp_items = []
    for root, members in components.items():
        all_comp_pairs = _component_pairs(members)
        rng.shuffle(all_comp_pairs)
        sampled_pairs = all_comp_pairs[:max_pairs_per_component] if max_pairs_per_component > 0 else all_comp_pairs
        comp_items.append((root, sampled_pairs, all_comp_pairs, set(members)))
    rng.shuffle(comp_items)

    eval_pos: list[tuple[str, str]] = []
    dev_pos: list[tuple[str, str]] = []
    working_pos: list[tuple[str, str]] = []
    reserved_eval_posts: set[str] = set()
    reserved_dev_posts: set[str] = set()

    for _root, sampled_pairs, all_comp_pairs, member_ids in comp_items:
        if len(eval_pos) < target_eval_positives:
            needed = target_eval_positives - len(eval_pos)
            eval_pos.extend(sampled_pairs[:needed])
            reserved_eval_posts.update(member_ids)
        elif len(dev_pos) < target_dev_positives:
            needed = target_dev_positives - len(dev_pos)
            dev_pos.extend(sampled_pairs[:needed])
            reserved_dev_posts.update(member_ids)
        else:
            working_pos.extend(all_comp_pairs)

    return eval_pos, dev_pos, working_pos, reserved_eval_posts | reserved_dev_posts


def _title_tokens(title: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(title.lower()) if tok not in _STOPWORDS and len(tok) > 1}


def _has_opposite_intent(tokens_a: set[str], tokens_b: set[str]) -> bool:
    for term_1, term_2 in _OPPOSITE_TERM_PAIRS:
        if (term_1 in tokens_a and term_2 in tokens_b) or (term_2 in tokens_a and term_1 in tokens_b):
            return True
    return False


def _pair_flags(qa: QuestionRecord, qb: QuestionRecord, extra: list[str] | None = None) -> list[str]:
    flags = list(extra or [])
    if len(qa.clean_text) < 160 or len(qb.clean_text) < 160:
        flags.append("short_post")
    toks_a = _title_tokens(qa.title)
    toks_b = _title_tokens(qb.title)
    if _has_opposite_intent(toks_a, toks_b):
        flags.append("opposite_intent")
    return sorted(set(flags))


def build_split_pairs(
    questions: dict[str, QuestionRecord],
    all_duplicate_pairs: set[tuple[str, str]],
    positive_pairs: list[tuple[str, str]],
    candidate_pool_ids: list[str],
    target_hard_negatives: int = 90,
    target_random_negatives: int = 90,
    seed: int = 42,
) -> list[LabeledPair]:
    """Build balanced positive, hard-negative, and random-negative pairs within a disjoint pool."""
    rng = random.Random(seed)
    pool_set = set(candidate_pool_ids)

    def _pair_key(a: str, b: str) -> tuple[str, str]:
        return (a, b) if a < b else (b, a)

    # Precompute tag index & title tokens inside candidate_pool_ids
    by_tag: dict[str, list[str]] = defaultdict(list)
    tokens_by_id: dict[str, set[str]] = {}
    for qid in candidate_pool_ids:
        q = questions[qid]
        tokens_by_id[qid] = _title_tokens(q.title)
        for tag in q.tags:
            by_tag[tag].append(qid)

    hard_neg_candidates: list[tuple[tuple[str, str], list[str]]] = []
    seen_candidates: set[tuple[str, str]] = set()
    tag_keys = [t for t, ids in by_tag.items() if len(ids) >= 2]
    rng.shuffle(tag_keys)

    # Sample same-tag pairs and prioritize opposite-intent + high lexical overlap hard negatives
    max_probe = max(target_hard_negatives * 60, 2000)
    probed = 0
    while probed < max_probe and tag_keys:
        probed += 1
        tag = rng.choice(tag_keys)
        pool = by_tag[tag]
        a, b = rng.sample(pool, 2)
        key = _pair_key(a, b)
        if key in all_duplicate_pairs or key in seen_candidates:
            continue
        toks_a, toks_b = tokens_by_id[a], tokens_by_id[b]
        union = toks_a | toks_b
        jaccard = (len(toks_a & toks_b) / len(union)) if union else 0.0
        opposite = _has_opposite_intent(toks_a, toks_b)

        if opposite or jaccard >= 0.25:
            extra = ["same_tag"]
            if jaccard >= 0.25:
                extra.append("high_lexical_overlap")
            seen_candidates.add(key)
            hard_neg_candidates.append((key, extra))

    # Sort so opposite-intent and high-overlap pairs are guaranteed representation
    hard_neg_candidates.sort(
        key=lambda item: (
            "opposite_intent" in _pair_flags(questions[item[0][0]], questions[item[0][1]], item[1]),
            "short_post" in _pair_flags(questions[item[0][0]], questions[item[0][1]], item[1]),
            "high_lexical_overlap" in item[1],
        ),
        reverse=True,
    )

    selected_hard: list[tuple[tuple[str, str], list[str]]] = hard_neg_candidates[:target_hard_negatives]
    selected_hard_keys = {k for k, _ in selected_hard}

    # Backfill remaining hard negatives from same-tag pairs if needed
    backfill_attempts = 0
    while len(selected_hard) < target_hard_negatives and backfill_attempts < target_hard_negatives * 40 and tag_keys:
        backfill_attempts += 1
        tag = rng.choice(tag_keys)
        a, b = rng.sample(by_tag[tag], 2)
        key = _pair_key(a, b)
        if key not in all_duplicate_pairs and key not in selected_hard_keys:
            selected_hard_keys.add(key)
            selected_hard.append((key, ["same_tag"]))

    # Include at least one guaranteed short-post random/hard negative if none hit yet
    short_ids = [qid for qid in candidate_pool_ids if len(questions[qid].clean_text) < 160]
    random_negs: set[tuple[str, str]] = set()
    if short_ids and len(pool_set) >= 2:
        for _ in range(50):
            sa = rng.choice(short_ids)
            sb = rng.choice(candidate_pool_ids)
            if sa == sb:
                continue
            key = _pair_key(sa, sb)
            if key not in all_duplicate_pairs and key not in selected_hard_keys:
                random_negs.add(key)
                break

    attempts = 0
    while len(random_negs) < target_random_negatives and attempts < target_random_negatives * 40 and len(candidate_pool_ids) >= 2:
        attempts += 1
        a, b = rng.sample(candidate_pool_ids, 2)
        key = _pair_key(a, b)
        if key not in all_duplicate_pairs and key not in selected_hard_keys and key not in random_negs:
            random_negs.add(key)

    labeled = (
        [
            LabeledPair(a, b, 1, "duplicate", _pair_flags(questions[a], questions[b]))
            for a, b in positive_pairs
        ]
        + [
            LabeledPair(k[0], k[1], 0, "hard_negative", _pair_flags(questions[k[0]], questions[k[1]], extra))
            for k, extra in selected_hard
        ]
        + [
            LabeledPair(a, b, 0, "random_negative", _pair_flags(questions[a], questions[b]))
            for a, b in sorted(random_negs)
        ]
    )
    rng.shuffle(labeled)
    return labeled


def pair_to_dict(pair: LabeledPair, questions: dict[str, QuestionRecord]) -> dict:
    """Serialize a labeled pair with its question metadata for versioned eval output."""
    qa = questions[pair.post_a_id]
    qb = questions[pair.post_b_id]
    return {
        **asdict(pair),
        "post_a": {
            "id": qa.id,
            "title": qa.title,
            "clean_text": qa.clean_text,
            "tags": qa.tags,
            "creation_date": qa.creation_date,
        },
        "post_b": {
            "id": qb.id,
            "title": qb.title,
            "clean_text": qb.clean_text,
            "tags": qb.tags,
            "creation_date": qb.creation_date,
        },
    }
