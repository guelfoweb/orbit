"""Message-bound display links for exact current-turn observations.

This module does not change inference text, citation eligibility or tool choices.
A saved map describes the historical observation; it grants no future evidence.
"""
import hashlib
import re
from urllib.parse import urlsplit

ID_PATTERN = r'ev_[0-9a-f]{12}_[0-9a-f]{16}'
MAX_SOURCES = 8


def safe_source_url(value):
    if (not isinstance(value, str) or len(value) > 2048 or '\\' in value
            or any(c.isspace() or ord(c) <= 32 or ord(c) == 127 for c in value)):
        return None
    try:
        parts = urlsplit(value)
        if (parts.scheme not in ('http', 'https') or not parts.hostname
                or parts.username is not None or parts.password is not None):
            return None
        parts.port  # Reject malformed port declarations too.
    except ValueError:
        return None
    return value


def _links(tool, raw):
    if tool == 'fetch_url':
        header = raw.split('\ntext:\n', 1)[0]
        fields = dict(line.split(': ', 1) for line in header.splitlines() if ': ' in line)
        if fields.get('url_fetch') != 'true' or fields.get('status') != 'ok':
            return []
        url = safe_source_url(fields.get('final_url') or fields.get('url'))
        return [dict(url=url, title=fields.get('title', 'Source')[:240])] if url else []
    if tool == 'web_search' and raw.startswith('web_search_results: true\n') and '\nresults:\n' in raw:
        rows = raw.split('\nresults:\n', 1)[1].splitlines()
        links = []
        for i, line in enumerate(rows[:-1]):
            title = re.fullmatch(r'[1-3]\. title: (.*)', line)
            if title and rows[i+1].startswith('   url: '):
                url = safe_source_url(rows[i+1][8:])
                if url and all(x['url'] != url for x in links):
                    links.append(dict(url=url, title=title.group(1)[:240]))
        return links[:3]
    return []


def clean_search_results(value):
    """Validate display links separately from model citations."""
    if not isinstance(value, list):
        return []
    results = {}
    for item in value[:MAX_SOURCES]:
        if not isinstance(item, dict):
            continue
        url = safe_source_url(item.get('url'))
        title = item.get('title')
        if url and isinstance(title, str) and title.strip():
            results.setdefault(url, dict(url=url, title=' '.join(title.split())[:240]))
    return list(results.values())


def search_result_links(content):
    return clean_search_results(_links('web_search', content)) if isinstance(content, str) else []


def clean_source_links(value):
    """Validate a persisted display map without regranting its old evidence."""
    if not isinstance(value, dict) or len(value) > MAX_SOURCES:
        return {}
    result = {}
    for evidence_id, row in value.items():
        if not isinstance(evidence_id, str) or not re.fullmatch(ID_PATTERN, evidence_id) or not isinstance(row, dict):
            continue
        digest, tool, links = row.get('raw_sha256'), row.get('tool'), row.get('links')
        if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest) or not isinstance(tool, str) or len(tool) > 80:
            continue
        if not isinstance(links, list) or len(links) > 3 or (links and tool not in ('fetch_url', 'web_search')):
            continue
        clean = []
        for link in links:
            if not isinstance(link, dict) or not safe_source_url(link.get('url')) or not isinstance(link.get('title'), str):
                continue
            clean.append(dict(url=link['url'], title=link['title'][:240]))
        # Invalid URL fields must never turn into a misleading observation note.
        if len(clean) != len(links):
            continue
        result[evidence_id] = dict(raw_sha256=digest, tool=tool, links=clean)
    return result


def current_source_links(runtime, content):
    from orbit.runtime.evidence import citable_evidence_ids
    store, turn = getattr(runtime, 'evidence_store', None), getattr(runtime, 'current_user_turn_id', None)
    if store is None or not turn or not isinstance(content, str):
        return {}
    eligible = frozenset(citable_evidence_ids(store, user_turn_id=turn))
    result = {}
    for evidence_id in dict.fromkeys(re.findall(r'\b'+ID_PATTERN+r'\b', content)):
        if evidence_id not in eligible or len(result) >= MAX_SOURCES:
            continue
        record = store.records.get(evidence_id)
        raw = store.reattest_exact(evidence_id)
        if record is None or record.user_turn_id != turn or raw is None or hashlib.sha256(raw.encode()).hexdigest() != record.raw_sha256:
            continue
        result[evidence_id] = dict(raw_sha256=record.raw_sha256, tool=record.tool_name,
                                   links=_links(record.tool_name, raw))
    return clean_source_links(result)
