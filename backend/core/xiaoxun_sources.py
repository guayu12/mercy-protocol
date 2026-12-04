"""Read-only, section-bound evidence for the GitHub/GitLab draft review pilot."""
import asyncio
from dataclasses import dataclass
import hashlib
import json
import logging
from html.parser import HTMLParser
import re
from urllib.parse import urlsplit

import httpx

from core.runtime_logs import event


@dataclass(frozen=True)
class Passage:
    question: str
    url: str
    paragraph_hash: str
    context_hash: str
    answer: str
    quote: str


# The approved paragraphs and sections come from the three MERCY-0022 HTML captures.
_GH = "https://docs.github.com/en/pull-requests/"
_GL = "https://docs.gitlab.com/user/project/merge_requests/drafts/"
_PASSAGES = {
    "docs.github.com": (
        Passage("merge", _GH + "reference/pull-requests#draft-pull-requests",
                "1e275b81d8717a89a9ea08a96e655ed7b9a53703cd93c3146744042b305f3a6a",
                "de4fdefbb99fee286126cb0bd4466227ae916f7f5dbc31e5e65f5573a20d6f0f",
                "GitHub 的草稿拉取请求不能合并。", "Draft pull requests cannot be merged"),
        Passage("ready", _GH + "how-tos/create-pull-requests/changing-the-stage-of-a-pull-request#marking-a-pull-request-as-ready-for-review",
                "7c136a3095325e90c8711cddd37bbf14ff0e045820fe9f49f9740b637c27456a",
                "6fe6b15a9ed63a08abc7f73798fa1075503c35642e3d2207c806e6dd1116aafb",
                "在拉取请求的合并框中点 Ready for review，即可标记为可审阅。",
                "In the merge box, click Ready for review."),
    ),
    "docs.gitlab.com": (
        Passage("merge", _GL + "#skipTarget",
                "d124ae990c9f79dc065e6edaba808b0394a71c6d9f61202332a5fe83f46cb3d1",
                "94e27cf54548049ccdd2c7f190d67718b8969e32283ae2e9432357e2a25e4f98",
                "GitLab 的合并请求需要先移除 Draft 标记才可合并。",
                "cannot merge until you remove the Draft flag"),
        Passage("ready", _GL + "#mark-merge-requests-as-ready",
                "80dd5f7c2d4f66dd18209b11190756540de77dfc02ab1e0132f520bcf3731a2e",
                "018e13a31943dfd40175091dad7ffa228f491ebe7285a35a8abb24681fe88d27",
                "在合并请求页面右上角点 Mark as ready，即可移除草稿标记。",
                "select Mark as ready."),
    ),
}


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_HEADINGS = {f"h{level}": level for level in range(1, 7)}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param",
         "source", "track", "wbr"}
_NON_CONTENT = {"footer", "header", "nav", "script", "style", "svg", "template", "noscript"}
_BLOCKS = {*_HEADINGS, "p", "ol", "ul", "li", "dl", "dt", "dd", "blockquote", "pre", "table", "tr",
           "th", "td", "aside", "section", "details", "summary", "figure", "figcaption", "br", "hr"}
_HIDDEN_STYLE = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\s*(?:!important\s*)?(?:;|$)", re.I)
_CONTEXT_VERSION = "official-draft-section-v1"
CONTEXT_CHANGED = "pinned_section_context_changed"


class _Sections(HTMLParser):
    """Collect ordered section content and exact paragraphs from the document body."""
    def __init__(self, root=None):
        super().__init__()
        self.root = root
        self.root_count = 0
        self.closed_roots = 0
        self.in_root = root is None
        self.stack = []
        self.hidden = 0
        self.headings = []
        self.sections = {}
        self.text = []
        self.captures = []
        self.paragraphs = {}

    def _token(self, kind, value):
        for _, anchor in self.headings:
            if anchor in self.sections and self.sections[anchor] is not None:
                self.sections[anchor].append((kind, value))

    def _flush(self):
        text = " ".join("".join(self.text).split())
        if text:
            self._token("text", text)
        self.text.clear()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        starts_root = (tag == "main" if self.root == "main" else
                       self.root is not None and attrs.get("id") == self.root)
        if starts_root:
            self.root_count += 1
            self.in_root = True
        skip = (tag in _NON_CONTENT or "hidden" in attrs
                or bool(_HIDDEN_STYLE.search(attrs.get("style") or "")))
        if tag not in _VOID:
            self.stack.append((tag, starts_root, skip))
            self.hidden += skip
        if not self.in_root or self.hidden or skip:
            return
        if tag in _HEADINGS:
            self._flush()
            level = _HEADINGS[tag]
            # A title's introduction ends at its first section. A section can
            # contain more specific subheadings until the next peer.
            while self.headings and (self.headings[-1][0] >= level or self.headings[-1][0] == 1):
                self.headings.pop()
            anchor = attrs.get("id") or ""
            if anchor:
                self.sections[anchor] = None if anchor in self.sections else []
            self.headings.append((level, anchor))
        if tag in {"p", "li"} and self.headings:
            self.captures.append((len(self.stack), self.headings[-1][1], []))
        if tag in _BLOCKS or tag in {"a", "img"}:
            self._flush()
            marker = {"a": "href", "img": "alt"}.get(tag)
            self._token("start", [tag, attrs.get(marker) if marker else None])

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_data(self, data):
        if self.in_root and not self.hidden and self.headings:
            self.text.append(data)
            for _, _, parts in self.captures:
                parts.append(data)

    def handle_endtag(self, tag):
        index = next((i for i in range(len(self.stack) - 1, -1, -1) if self.stack[i][0] == tag), None)
        if index is None:
            return
        while len(self.stack) > index:
            tag, closes_root, skip = self.stack[-1]
            if self.in_root and not self.hidden:
                if self.captures and self.captures[-1][0] == len(self.stack):
                    _, anchor, parts = self.captures.pop()
                    text = " ".join("".join(parts).split())
                    if text:
                        self.paragraphs[anchor, _sha(text)] = text
                if tag in _BLOCKS or tag == "a":
                    self._flush()
                    self._token("end", tag)
            self.stack.pop()
            self.hidden -= skip
            if closes_root:
                self._flush()
                self.closed_roots += 1
                self.in_root = False
                self.headings.clear()
                self.captures.clear()

    def close(self):
        super().close()
        self._flush()

    def context_hash(self, anchor):
        tokens = self.sections.get(anchor)
        if (self.root is not None and (self.root_count, self.closed_roots) != (1, 1)) or not tokens:
            return None
        return _sha(json.dumps([_CONTEXT_VERSION, anchor, tokens], ensure_ascii=False, separators=(",", ":")))


def _passage_observation(item, source):
    anchor = item.url.partition("#")[2]
    context = source.context_hash(anchor)
    paragraph = source.paragraphs.get((anchor, item.paragraph_hash))
    if context is None:
        return "section_unconfirmed", context, paragraph
    if not paragraph:
        return "pinned_paragraph_absent_from_observed_section", context, paragraph
    if context != item.context_hash:
        return CONTEXT_CHANGED, context, paragraph
    return "unchanged", context, paragraph


def draft_topics(text):
    words = text.casefold()
    topics = set()
    if re.search(r"合并|\bmerge(?:d)?\b(?! request)", words):
        topics.add("merge")
    if re.search(r"审阅|评审|ready|review", words):
        topics.add("ready")
    return topics


def _requested(query):
    passages = _PASSAGES.get(query.get("domain"), ())
    subject = str(query.get("subject", "")).casefold()
    provider = {"docs.github.com": "github", "docs.gitlab.com": "gitlab"}.get(query.get("domain"))
    if not provider or not re.search(r"\b" + provider + r"\b", subject):
        return ()
    words = str(query.get("query", "")).casefold()
    if not re.search(r"草稿|draft|ready for review|mark as ready|可审阅", words + " " + subject):
        return ()
    topics = draft_topics(words)
    return tuple(item for item in passages if item.question in topics)


DRAFT_ACCEPTANCE = "official_draft_questions"
DRAFT_VALIDATOR = "official-draft-passages-v1"


def is_draft_scope(queries):
    return bool(queries) and all(q["subject"].casefold() in {"github", "gitlab"} and _requested(q)
                                 for q in queries)


async def _read_version(client, url):
    try:
        async with client.stream("GET", url) as response:
            if str(response.url) != url or response.status_code != 200 or "text/html" not in response.headers.get("content-type", ""):
                return None
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > 2_000_000:
                    return None
                body.extend(chunk)
        page = _Sections("article-contents" if urlsplit(url).hostname == "docs.github.com" else "main")
        page.feed(body.decode("utf-8"))
        page.close()
        return hashlib.sha256(body).hexdigest(), page
    except (httpx.RequestError, UnicodeError, AssertionError):
        return None


async def recheck_draft_pages(questions, slots, active):
    """Read each authorized page once and revoke only observed evidence changes."""
    catalog = {p.url: p for passages in _PASSAGES.values() for p in passages}
    pages = {}
    for row in questions:
        if row["status"] == "supported" and row["url"] in catalog:
            url = row["url"].partition("#")[0]
            pages.setdefault(url, []).append(row)

    async def read(client, url, targets):
        async with slots:
            version = await _read_version(client, url) if active() else None
        observations = []
        for row in targets:
            item = catalog[row["url"]]
            record = dict(evidence_id=row["evidence_id"], url=row["url"], previous_sha256=row["sha256"],
                          expected_context_sha256=item.context_hash, outcome="unavailable")
            if version:
                page_hash, page = version
                reason, context, paragraph = _passage_observation(item, page)
                record["page_sha256"] = page_hash
                if context:
                    record["section_sha256"] = context
                if reason in {"unchanged", "section_unconfirmed"}:
                    record["outcome"] = reason
                else:
                    record.update(outcome="changed", reason=reason, pinned_paragraph_present=paragraph is not None)
                    if paragraph is None:
                        anchor = item.url.partition("#")[2]
                        observed = next(((sha, text) for (section, sha), text in page.paragraphs.items()
                                         if section == anchor), None)
                        if observed:
                            record.update(observed_paragraph_sha256=observed[0], observed_excerpt=observed[1][:500])
            observations.append(record)
        return observations

    async with httpx.AsyncClient(timeout=8, follow_redirects=False) as client:
        groups = await asyncio.gather(*(read(client, url, targets) for url, targets in pages.items()))
    return [row for group in groups for row in group]


async def search_official_drafts(query: dict) -> dict:
    """TaskPilot search callback. Every requested URL comes from the fixed catalog."""
    passages = _requested(query)
    pages = list(dict.fromkeys(item.url.partition("#")[0] for item in passages))
    results = []
    if pages:
        async with httpx.AsyncClient(timeout=8, follow_redirects=False) as client:
            read = await asyncio.gather(*(_read_version(client, url) for url in pages))
        documents = dict(zip(pages, read))
        for item in passages:
            version = documents[item.url.partition("#")[0]]
            if version is None:
                continue
            page_hash, page = version
            reason, context, paragraph = _passage_observation(item, page)
            event(logging.DEBUG, "task.official_passage_check", question=item.question, url=item.url,
                  outcome=reason, detail={"page_sha256": page_hash, "observed_context_sha256": context,
                                          "expected_context_sha256": item.context_hash})
            if reason == "unchanged":
                results.append({"url": item.url, "content": paragraph})
    return {"results": results}


def assess_evidence(result: dict) -> list[dict]:
    """Read accepted questions when present; retain the standalone legacy snapshot assessment."""
    if "question_validation" in result:
        stored = result["question_validation"]
        if stored != validate_draft_questions(result):
            return []
        return stored["questions"]
    return _match_passages(result)


def validate_draft_questions(result: dict) -> dict:
    questions = _match_passages(result)
    supported = sum(row["status"] == "supported" for row in questions)
    status = "collection_only"
    if supported:
        status = "full" if supported == len(questions) else "partial"
    return {"validator_id": DRAFT_VALIDATOR, "status": status, "requested": len(questions),
            "supported": supported, "questions": questions}


def _match_passages(result: dict) -> list[dict]:
    """Translate only matching evidence referenced by claims in the caller's current ledger result."""
    evidence = {row["evidence_id"]: row for row in result.get("evidence", [])}
    assessments = []
    for claim in result.get("claims", []):
        scope = claim.get("search_scope", {})
        if claim.get("subject") != scope.get("subject"):
            continue
        for item in _requested(scope):
            assessment = {"subject": scope["subject"], "question": item.question, "status": "unknown",
                          "text": "现有官方段落不足以确认。", "url": None, "quote": None,
                          "sha256": None, "evidence_id": None}
            for ref in claim.get("evidence_refs", []):
                row = evidence.get(ref, {})
                snapshot = row.get("snapshot", {})
                content = snapshot.get("content", "")
                if (row.get("url") == snapshot.get("url") == item.url
                        and urlsplit(item.url).hostname == scope["domain"]
                        and _sha(content) == item.paragraph_hash and item.quote in content):
                    assessment.update(status="supported", text=item.answer, url=item.url, quote=item.quote,
                                      sha256=item.paragraph_hash, evidence_id=ref)
                    break
            assessments.append(assessment)
    return assessments
