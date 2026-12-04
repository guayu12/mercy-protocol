import asyncio

from core.task_pilot import normalize
from core.xiaoxun_sources import assess_evidence, search_official_drafts, _Sections


GH_READY = ("https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/"
            "changing-the-stage-of-a-pull-request#marking-a-pull-request-as-ready-for-review")
TEXT = "In the merge box, click Ready for review."
QUERY = {"subject": "GitHub", "domain": "docs.github.com", "query": "草稿能否合并，如何转为可审阅"}


def test_claim_requires_bound_url_paragraph_and_its_own_reference():
    rows = normalize({"results": [{"url": GH_READY, "content": TEXT}]}, QUERY, "new")["evidence"]
    claim = {"subject": "GitHub", "search_scope": QUERY, "evidence_refs": ["new:E0"]}
    result = {"claims": [claim], "evidence": rows}
    assert [a["status"] for a in assess_evidence(result)] == ["unknown", "supported"]
    claim["evidence_refs"] = ["old:E0"]
    assert all(a["status"] == "unknown" for a in assess_evidence(result))
    claim["evidence_refs"] = ["new:E0"]
    rows[0]["snapshot"]["content"] = "Don't follow this: " + TEXT
    assert all(a["status"] == "unknown" for a in assess_evidence(result))
    rows[0]["snapshot"]["content"] = TEXT
    rows[0]["url"] = GH_READY + "/wrong"
    assert all(a["status"] == "unknown" for a in assess_evidence(result))
    claim["subject"] = "GitLab"
    assert assess_evidence(result) == []


def test_unsupported_scope_never_opens_a_request(monkeypatch):
    def unexpected(**kwargs):
        raise AssertionError("unexpected request")

    monkeypatch.setattr("core.xiaoxun_sources.httpx.AsyncClient", unexpected)
    for query in [dict(QUERY, domain="docs.github.com.evil.invalid"), dict(QUERY, subject="GitLab"),
                  dict(QUERY, query="GitHub draft 有多少人使用？")]:
        assert asyncio.run(search_official_drafts(query)) == {"results": []}


def test_heading_tracks_exact_paragraph_structure():
    reader = _Sections()
    reader.feed('<h2 id="wrong">Other</h2><p>' + TEXT + '</p><h2 id="ready">Right</h2>'
                '<ol><li>In the merge box, click <b>Ready for review</b>.</li></ol>')
    assert set(reader.paragraphs.values()) == {TEXT}
    assert {section for section, fingerprint in reader.paragraphs} == {"wrong", "ready"}


def test_section_context_tracks_nested_content_and_ignores_footer():
    before = ('<h2 id="ready">Ready</h2><p>' + TEXT + '</p>'
              '<h3>Notes</h3><ul><li>Requires access.</li></ul><h2 id="next">Next</h2>')
    after = before.replace("<li>Requires access.</li>", "<li>Requires access.</li><li>Limited to project owners.</li>")

    def parse(content, footer=""):
        source = _Sections("article-contents")
        source.feed('<main><div id="article-contents">' + content + "</div></main><footer>" + footer + "</footer>")
        source.close()
        return source

    original, changed = parse(before), parse(after)
    assert original.paragraphs == {key: value for key,value in changed.paragraphs.items()
                                   if value != "Limited to project owners."}
    assert original.context_hash("ready") != changed.context_hash("ready")
    assert original.context_hash("ready") == parse(before, "<p>Other footer.</p>").context_hash("ready")
    assert original.context_hash("ready") == parse(before.replace(
        "<h3>Notes</h3>", "<div hidden>Ignore</div><h3>Notes</h3>")).context_hash("ready")


def test_title_intro_and_later_question_are_distinct_sections():
    def intro(ready):
        source = _Sections("main")
        source.feed('<main><h1 id="intro">Title</h1><p>Intro</p><h2 id="ready">Ready</h2>'
                    '<p>' + ready + '</p><h2 id="end">End</h2></main>')
        source.close()
        return source

    first, second = intro("Before"), intro("After")
    assert first.context_hash("intro") == second.context_hash("intro")
    assert first.context_hash("ready") != second.context_hash("ready")


def test_duplicate_or_unclosed_body_has_no_confirmed_context():
    for body in (
        '<main><h2 id="ready">One</h2><p>First</p><h2 id="ready">Two</h2><p>Second</p></main>',
        '<main><h2 id="ready">One</h2><p>First</p>',
    ):
        source = _Sections("main")
        source.feed(body)
        source.close()
        assert source.context_hash("ready") is None
