"""Unit tests for Stack Exchange streaming XML parser and component-disjoint ground-truth splitting."""

from pathlib import Path

from semantrix_core.ingestion import (
    build_duplicate_components,
    build_split_pairs,
    clean_html_text,
    iter_duplicate_links,
    iter_questions,
    split_components_disjoint,
)


SAMPLE_POSTS_XML = """<?xml version="1.0" encoding="utf-8"?>
<posts>
  <row Id="1" PostTypeId="1" CreationDate="2024-01-01T10:00:00.000" Title="How to enable dark mode?" Body="&lt;p&gt;Step 1: open settings.&lt;/p&gt;" Tags="&lt;ui&gt;&lt;settings&gt;" />
  <row Id="2" PostTypeId="2" CreationDate="2024-01-01T10:05:00.000" ParentId="1" Body="&lt;p&gt;This is an answer and must be skipped.&lt;/p&gt;" />
  <row Id="3" PostTypeId="1" CreationDate="2024-01-02T10:00:00.000" Title="How can I turn on dark theme?" Body="&lt;p&gt;Looking for dark mode toggle.&lt;/p&gt;&lt;pre&gt;&lt;code&gt;const x = 1;&lt;/code&gt;&lt;/pre&gt;" Tags="&lt;ui&gt;&lt;theme&gt;" />
  <row Id="4" PostTypeId="1" CreationDate="2024-01-03T10:00:00.000" Title="How to disable dark mode?" Body="&lt;p&gt;Want light theme back.&lt;/p&gt;" Tags="&lt;ui&gt;&lt;settings&gt;" />
  <row Id="5" PostTypeId="1" CreationDate="2024-01-04T10:00:00.000" Title="Dark theme activation steps" Body="&lt;p&gt;Where is dark mode?&lt;/p&gt;" Tags="&lt;ui&gt;" />
  <row Id="6" PostTypeId="1" CreationDate="2024-01-05T10:00:00.000" Title="Python virtual environment error" Body="&lt;p&gt;venv fails on Windows.&lt;/p&gt;" Tags="&lt;python&gt;&lt;windows&gt;" />
  <row Id="7" PostTypeId="1" CreationDate="2024-01-06T10:00:00.000" Title="Fixing Python venv activation on Windows" Body="&lt;p&gt;Cannot activate venv script.&lt;/p&gt;" Tags="&lt;python&gt;&lt;windows&gt;" />
  <row Id="8" PostTypeId="1" CreationDate="2024-01-07T10:00:00.000" Title="Short?" Body="&lt;p&gt;Why?&lt;/p&gt;" Tags="&lt;misc&gt;" />
</posts>
"""

SAMPLE_POSTLINKS_XML = """<?xml version="1.0" encoding="utf-8"?>
<postlinks>
  <row Id="10" CreationDate="2024-01-02T12:00:00.000" PostId="3" RelatedPostId="1" LinkTypeId="3" />
  <row Id="11" CreationDate="2024-01-04T12:00:00.000" PostId="5" RelatedPostId="3" LinkTypeId="3" />
  <row Id="12" CreationDate="2024-01-05T12:00:00.000" PostId="4" RelatedPostId="1" LinkTypeId="1" />
  <row Id="13" CreationDate="2024-01-06T12:00:00.000" PostId="999" RelatedPostId="1" LinkTypeId="3" />
  <row Id="14" CreationDate="2024-01-06T12:30:00.000" PostId="7" RelatedPostId="6" LinkTypeId="3" />
</postlinks>
"""


def test_clean_html_text_handles_code_blocks() -> None:
    html = "<p>Hello &amp; world</p><pre><code>" + ("a" * 300) + "</code></pre>"
    truncated = clean_html_text(html, code_mode="truncate_blocks", max_code_chars=20)
    assert "Hello & world" in truncated
    assert "..." in truncated
    assert len(truncated) < 60

    stripped = clean_html_text(html, code_mode="strip_blocks")
    assert "[CODE_BLOCK]" in stripped


def test_iter_questions_filters_post_type_1_only(tmp_path: Path) -> None:
    posts_path = tmp_path / "Posts.xml"
    posts_path.write_text(SAMPLE_POSTS_XML, encoding="utf-8")

    questions = list(iter_questions(posts_path))
    assert [q.id for q in questions] == ["1", "3", "4", "5", "6", "7", "8"]
    assert questions[1].tags == ["ui", "theme"]
    assert "const x = 1;" in questions[1].body


def test_component_disjoint_split_and_hard_negative_flags(tmp_path: Path) -> None:
    posts_path = tmp_path / "Posts.xml"
    links_path = tmp_path / "PostLinks.xml"
    posts_path.write_text(SAMPLE_POSTS_XML, encoding="utf-8")
    links_path.write_text(SAMPLE_POSTLINKS_XML, encoding="utf-8")

    questions = {q.id: q for q in iter_questions(posts_path)}
    links = list(iter_duplicate_links(links_path))

    # Only LinkTypeId=3 should be yielded (Id=12 is LinkTypeId=1 and skipped)
    assert len(links) == 4

    components, all_pairs, stats = build_duplicate_components(set(questions.keys()), links)
    assert stats["kept_links"] == 3
    assert stats["dropped_missing_post"] == 1
    assert stats["duplicate_components"] == 2
    assert stats["multi_node_chain_components"] == 1
    assert all_pairs == {("1", "3"), ("1", "5"), ("3", "5"), ("6", "7")}

    eval_pos, dev_pos, working_pos, _reserved = split_components_disjoint(
        components=components,
        target_eval_positives=1,
        target_dev_positives=1,
        max_pairs_per_component=1,
        seed=7,
    )
    eval_posts = {pid for pair in eval_pos for pid in pair}
    dev_posts = {pid for pair in dev_pos for pid in pair}
    assert eval_pos and dev_pos
    assert eval_posts.isdisjoint(dev_posts)
    assert working_pos == []

    all_ids = sorted(questions.keys())
    pairs = build_split_pairs(
        questions=questions,
        all_duplicate_pairs=all_pairs,
        positive_pairs=eval_pos,
        candidate_pool_ids=all_ids,
        target_hard_negatives=2,
        target_random_negatives=2,
        seed=7,
    )
    assert any("opposite_intent" in p.flags for p in pairs if p.pair_type == "hard_negative")
    assert any("short_post" in p.flags for p in pairs)
