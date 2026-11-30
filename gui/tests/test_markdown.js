"use strict";
const assert = require('node:assert/strict');
const {renderMarkdown} = require('../static/markdown.js');
const malicious = '<img src=x onerror="window.injected=true">';
assert(!renderMarkdown(malicious).includes('<img'));
assert(!renderMarkdown('[click](javascript:alert(1))').includes('<a'));
assert(renderMarkdown('[docs](https://example.com/?a="x")').includes('&quot;'));
assert(renderMarkdown('```html\n'+malicious+'\n```').includes('&lt;img'));
assert(!renderMarkdown('```text\nhello\n```').includes('<p><pre>'));
const table = renderMarkdown('| Name | Value |\n| --- | --- |\n| <script> | `42` |');
assert(table.includes('<table>'));
assert(table.includes('&lt;script&gt;'));
assert(!table.includes('<script>'));
assert(renderMarkdown('**bold** and *italic*').includes('<strong>bold</strong>'));
const ref = 'ev_4828ce36e84b_fa5cdaa18cf55a23';
for (const gap of ['', ' ', '\t']) {
  const citation = renderMarkdown('File contents (evidence:' + gap + ref + ').');
  assert(citation.includes('class="evidence-ref"'));
  assert(citation.includes('>Source</span>'));
  assert(!citation.includes('>evidence:'));
}
assert(!renderMarkdown('`evidence: ' + ref + '`').includes('class="evidence-ref"'));
assert(!renderMarkdown('```text\nevidence: ' + ref + '\n```').includes('class="evidence-ref"'));
console.log('Markdown: escaping, safe links, code blocks and tables PASS');
const sourceMap = {[ref]:{raw_sha256:'a'.repeat(64),tool:'web_search',links:[{url:'https://example.org/source',title:'<Source "title">'}]}};
for (const citation of ['['+ref+']',ref,'evidence:'+ref]) {
  const html=renderMarkdown(citation,sourceMap);
  assert(html.includes('href="https://example.org/source"'));
  assert(html.includes('rel="noopener noreferrer"'));
  assert(!html.includes('>'+ref));
  assert(html.includes('&lt;Source &quot;title&quot;&gt;'));
}
for (const citation of ['`'+ref+'`','```text\n'+ref+'\n```']) {
  assert(!renderMarkdown(citation,sourceMap).includes('<a'));
  assert(renderMarkdown(citation,sourceMap).includes(ref));
}
const unknown='ev_111111111111_1111111111111111';
assert(renderMarkdown('['+unknown+']',sourceMap).includes('['+unknown+']'));
assert(!renderMarkdown('prefix'+ref,sourceMap).includes('<a'));
for (const text of ['> ['+ref+']','- ['+ref+']','## ['+ref+']','| Source |\n| --- |\n| ['+ref+'] |']) {
 assert(renderMarkdown(text,sourceMap).includes('href="https://example.org/source"'));
}
const unsafeMap = {[ref]:{links:[{url:'javascript:alert(1)',title:'bad'}]}};
assert(!renderMarkdown('['+ref+']',unsafeMap).includes('<a'));
console.log('Owned source links: code exclusions, unknown IDs, safe links and Markdown contexts PASS');

assert(renderMarkdown('url: https://example.org/source').includes('href="https://example.org/source"'));
assert(!renderMarkdown('`https://example.org/source`').includes('<a'));
assert(!renderMarkdown('```text\nhttps://example.org/source\n```').includes('<a'));
assert(!renderMarkdown('https://example.org/<img src=x>').includes('<img'));

// Nested inline formatting must preserve safe links and literal code boundaries.
for (const text of ['**https://www.esa.int/**', '*https://www.esa.int/*', '**[ESA](https://www.esa.int/)**']) {
  const html = renderMarkdown(text);
  assert(html.includes('href="https://www.esa.int/"'));
  assert(html.includes('rel="noopener noreferrer"'));
}
assert(renderMarkdown('**https://www.esa.int/**').includes('<strong><a'));
assert(renderMarkdown('*https://www.esa.int/*').includes('<em><a'));
assert(!renderMarkdown('`**https://www.esa.int/**`').includes('<a'));
assert(!renderMarkdown('**`https://www.esa.int/`**').includes('<a'));
assert(!renderMarkdown('```text\n**https://www.esa.int/**\n```').includes('<a'));
assert(!renderMarkdown('**[bad](javascript:alert(1))**').includes('<a'));
assert(!renderMarkdown('**<img src=x onerror=alert(1)>**').includes('<img'));
assert(renderMarkdown('**['+ref+']**',sourceMap).includes('href="https://example.org/source"'));

// Parenthesized prose must not change the actual destination.
assert(renderMarkdown('(https://www.python.org/downloads/),').includes('href="https://www.python.org/downloads/"'));
assert(renderMarkdown('(https://www.python.org/downloads/),').includes('</a>),'));
assert(renderMarkdown('https://example.org/a_(b)').includes('href="https://example.org/a_(b)"'));
assert(renderMarkdown('(https://example.org/a_(b)).').includes('href="https://example.org/a_(b)"'));
assert(!renderMarkdown('`(https://www.python.org/downloads/)`').includes('<a'));

const unresolved = renderMarkdown('File contents evidence:' + ref + ' [unresolved evidence reference]');
assert(unresolved.includes('>Source unavailable</span>'));
assert(!unresolved.includes('[unresolved evidence reference]'));
assert(!unresolved.includes(ref));
