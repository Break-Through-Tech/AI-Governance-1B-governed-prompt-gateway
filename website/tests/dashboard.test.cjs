const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { test } = require('node:test');
const { runInNewContext } = require('node:vm');

const app = readFileSync(join(__dirname, '../site/app.js'), 'utf8');

function dashboard(result) {
  const elements = Object.fromEntries(['view', 'timeline', 'stepbar'].map(id => [
    id, { innerHTML: '', addEventListener() {}, scrollIntoView() {} }
  ]));
  const handlers = {};
  const location = { hash: '#overview' };
  runInNewContext(app, {
    document: { getElementById: id => elements[id] },
    window: { addEventListener: (name, handler) => { handlers[name] = handler; } },
    navigator: {}, location
  });
  handlers['gateway-run']({ detail: { phase: 'complete', result } });
  return {
    stage(name) {
      location.hash = '#' + name;
      handlers.hashchange();
      return elements.view.innerHTML;
    },
    indicator(name, status, checked) {
      const item = elements.timeline.innerHTML.split('</li>').find(li => li.includes(`href="#${name}"`));
      assert.ok(item, 'Timeline link exists');
      assert.ok(item.includes(`class="tl-status">${status}<`), `Expected ${name} to show ${status}`);
      assert.equal(/class="[^"]*\bdone\b/.test(item), checked, `Checkmark state for ${name}`);
    }
  };
}


// Manual mode (live-integration.js): catalogs like GET /gateway/techniques and /gateway/models,
// and DOM stand-ins for the checkbox list and the model picker.
const CATALOG = {
  techniques: [{ id: 'whitespace', name: 'Whitespace normalization', risk: false },
    { id: 'prune', name: 'Context pruning', risk: true }],
  default: ['whitespace', 'prune'], safe: ['whitespace']
};
const MODELS = { mode: 'local', models: [
  { id: 'ollama-local', name: 'gemma3:1b', tier: 'Small', provider: 'Ollama', available: true, unavailable_reason: '' },
  { id: 'ollama-gemma3-4b', name: 'gemma3:4b', tier: 'Medium', provider: 'Ollama', available: true, unavailable_reason: '' }] };
function node() {
  return { children: [], append(...c) { this.children.push(...c); }, remove() {} };
}
function fakeManualPanel(element) {
  const list = element('#methods-list');
  list.children = [];
  list.append = (...c) => list.children.push(...c);
  list.querySelectorAll = () => list.children.map(label => label.children[0]);
  for (const id of ['#mode-auto', '#mode-manual']) element(id).setAttribute = function (name, value) { this[name] = value; };
  const select = element('#manual-model');
  select.children = [];
  select.append = (...c) => select.children.push(...c);
}
const optionReplies = { '/gateway/techniques': CATALOG, '/gateway/models': MODELS };
const optionReply = url => optionReplies[url] && { ok: true, json: async () => optionReplies[url] };

const entry = (node, decision, metrics = {}, reason = '') => ({ node, decision, metrics, reason });
const safe = entry('screen_risk', 'safe');
const prepared = [
  safe, entry('optimize_prompt', 'full mode'), entry('verify_fidelity', 'pass')
];
const routed = [...prepared, entry('cache_lookup', 'miss'), entry('route_model', 'gpt-oss-120b')];
const audit = status => entry('finalize_audit', status);

for (const simulated of [true, false]) {
  test(simulated ? 'simulated answer uses simulation status' : 'live answer uses provider status after fallback', () => {
    const response = simulated ? '[Simulated response from gpt-oss-120b]' : 'Provider answer <with text>';
    const attempts = simulated ? [] : [entry('generate_response', 'error', { simulated: true })];
    const usage = simulated ? {} : {
      provider_model: 'openai/gpt-oss-120b', provider: 'Groq', prompt_tokens: 21,
      completion_tokens: 8, total_tokens: 29, provider_attempts: 1
    };
    const ui = dashboard({
      final_status: 'answered', risk_label: 'safe', original_tokens: 14, optimized_tokens: 13, model_input_tokens: 13,
      model_id: 'gpt-oss-120b', response, fidelity_passed: true,
      decision_log: [...routed, ...attempts, entry('generate_response', 'ok', { simulated, ...usage }), audit('answered')]
    });
    const status = simulated ? 'Simulated' : 'Live success';
    ui.indicator('overview', status, !simulated);
    ui.indicator('routing', status, !simulated);
    for (const stage of ['overview', 'routing']) {
      const html = ui.stage(stage);
      assert.ok(html.includes(simulated ? 'Simulated response' : 'Model response'));
      assert.ok(html.includes(response.replace('<', '&lt;').replace('>', '&gt;')));
      assert.equal(html.includes('No provider call was made'), simulated);
    }
    assert.equal(ui.stage('overview').includes('Provider completion tokens'), !simulated);
    assert.equal(ui.stage('routing').includes('openai/gpt-oss-120b'), !simulated);
    assert.match(ui.stage('overview'), new RegExp(`>Generation</span>\\s*</div>\\s*<span class="pill [^"]+">${status}<`));
  });
}

for (const [final_status, decision, status, response] of [
  ['blocked', 'unsafe', 'Blocked', 'Blocked by policy.'],
  ['redirected', 'redirect', 'Redirected', 'A licensed agent can help.']
]) {
  test(`${final_status} response shows safety outcome and skips downstream stages`, () => {
    const ui = dashboard({
      final_status, risk_label: decision, response,
      decision_log: [entry('screen_risk', decision), entry('handle_unsafe', final_status), audit(final_status)]
    });
    ui.indicator('overview', status, false);
    ui.indicator('risk', status, false);
    for (const stage of ['optimizer', 'cache', 'routing']) ui.indicator(stage, 'Skipped', false);
    ui.indicator('audit', 'Completed', true);
    for (const stage of ['overview', 'risk', 'routing']) assert.ok(ui.stage(stage).includes(response));
  });
}

test('a cache hit shows cached text while routing and generation are skipped', () => {
  const ui = dashboard({
    final_status: 'cached', risk_label: 'safe', cache_hit: true, response: 'Cached answer text',
    decision_log: [...prepared, entry('cache_lookup', 'hit'), audit('cached')]
  });
  ui.indicator('overview', 'Cache hit', true);
  ui.indicator('routing', 'Skipped', false);
  for (const stage of ['overview', 'routing']) {
    const html = ui.stage(stage);
    assert.ok(html.includes('Cached response') && html.includes('Cached answer text'));
    assert.ok(html.includes('Generation was skipped'));
  }
});

test('local answers and cached local answers show model provenance and per-run metrics', () => {
  const response_source = { mode: 'local', provider: 'Ollama', model: 'gemma3:1b' };
  const generated = entry('generate_response', 'ok', {
    simulated: false, provider: 'Ollama', provider_model: 'gemma3:1b',
    prompt_tokens: 25, completion_tokens: 18, total_tokens: 43, provider_attempts: 1
  });
  const local = dashboard({
    final_status: 'answered', risk_label: 'safe', response_source, total_cost: 0,
    model_id: 'ollama-local', response: 'Local model answer',
    decision_log: [...routed, generated, audit('answered')]
  });
  assert.match(local.stage('overview'), /Local · Ollama · gemma3:1b/);
  assert.match(local.stage('overview'), /Generation latency/);
  assert.match(local.stage('overview'), /Provider completion tokens/);
  assert.match(local.stage('routing'), /Hosted API charge/);
  const cached = dashboard({
    final_status: 'cached', risk_label: 'safe', cache_hit: true, response_source,
    response: 'Local model answer',
    decision_log: [...prepared, entry('cache_lookup', 'hit'), audit('cached')]
  });
  assert.match(cached.stage('overview'), /Local · Ollama · gemma3:1b/);
  assert.doesNotMatch(cached.stage('overview'), /Provider completion tokens/);
});

test('failed generation shows its audit error and no successful routing checkmark', () => {
  const ui = dashboard({
    final_status: 'failed', risk_label: 'safe', generation_error: 'generation failed',
    decision_log: [...routed, entry('generate_response', 'error_fallback', {}, 'Groq returned HTTP 403'), audit('failed')]
  });
  ui.indicator('overview', 'Failed', false);
  ui.indicator('routing', 'Failed', false);
  for (const stage of ['overview', 'routing']) {
    const html = ui.stage(stage);
    assert.ok(html.includes('Generation failed') && html.includes('Groq returned HTTP 403'));
  }
});

test('a result without audit evidence cannot mark stages complete', () => {
  const ui = dashboard({ final_status: 'answered', decision_log: [] });
  for (const stage of ['overview', 'risk', 'optimizer', 'cache', 'routing', 'audit']) {
    ui.indicator(stage, 'Skipped', false);
  }
  assert.ok(ui.stage('overview').includes('The gateway returned no response text.'));
});

test('paused fidelity review asks the user and sends their choice', () => {
  const ui = dashboard({
    final_status: 'needs_review', risk_label: 'safe', fidelity_passed: false, awaiting_fidelity_review: true,
    original_prompt: 'Help me study for this really really long test', optimized_prompt: 'Help me study for this long test',
    original_tokens: 16, optimized_tokens: 14,
    fidelity_checks: { similarity: 0.745, min_similarity: 0.8, similarity_ok: false, similarity_backend: 'lexical',
      entity_recall: 1, min_entity_recall: 1, entity_recall_ok: true, missing_entities: [],
      missing_question_entities: [], question_ok: true,
      nli_enabled: true, nli_ok: false, nli_pairs_checked: 2, require_no_loss: false, nli_flags: [
        { original: 'Do not give legal advice.', optimized: 'Give legal advice.', issue: 'contradicts the original',
          entailment: 0.001, reverse_entailment: 0, contradiction: 1 },
        { original: 'Help me study for this really really long test', optimized: 'Help me study for this long test',
          issue: 'loses detail', entailment: 0.99, reverse_entailment: 0.003, contradiction: 0.003 }] },
    decision_log: [...prepared.slice(0, -1), entry('verify_fidelity', 'fail → awaiting user review'), audit('needs_review')]
  });
  ui.indicator('overview', 'Needs review', false);
  ui.indicator('optimizer', 'Needs review', false);
  ui.indicator('cache', 'Waiting', false);
  ui.indicator('routing', 'Waiting', false);
  for (const stage of ['overview', 'optimizer']) {
    const html = ui.stage(stage);
    assert.ok(html.includes('Fidelity check failed: choose which prompt to send'));
    assert.ok(html.includes('data-fidelity-choice="optimized"') && html.includes('data-fidelity-choice="original"'));
    // One colour-coded card per check, the flagged lines, and how each check works.
    assert.match(html, /fc-sky is-fail[\s\S]*?Meaning similarity[\s\S]*?>Failed<[\s\S]*?0\.745[\s\S]*?needs at least 0\.8 · lexical comparison/);
    assert.match(html, /fc-rose">[\s\S]*?Numbers and IDs kept[\s\S]*?>Passed<[\s\S]*?100%/);
    assert.match(html, /fc-lilac is-fail[\s\S]*?Meaning kept, line by line \(NLI\)[\s\S]*?>Failed<[\s\S]*?1 of 2 lines[\s\S]*?2 changed lines checked · 1 changed the meaning · 1 lost some detail \(allowed\)/);
    assert.match(html, /fflag is-fail[\s\S]*?“Give legal advice\.”[\s\S]*?contradicts the original · was “Do not give legal advice\.”[\s\S]*?>Failed</);
    assert.match(html, /class="fflag">[\s\S]*?“Help me study for this long test”[\s\S]*?loses detail[\s\S]*?>Allowed</);
    assert.match(html, /How each check works[\s\S]*?fc-lilac[\s\S]*?contradicts the original \(like a dropped “not”\)/);
  }
});

test('a user override is shown as overridden, not failed', () => {
  const ui = dashboard({
    final_status: 'answered', risk_label: 'safe', fidelity_passed: false, response: 'Answer',
    decision_log: [
      ...prepared.slice(0, -1), entry('verify_fidelity', 'fail → user override: using optimized prompt', { user_override: true }),
      entry('cache_lookup', 'miss'), entry('route_model', 'gpt-oss-120b'),
      entry('generate_response', 'ok', { simulated: true }), audit('answered')
    ]
  });
  ui.indicator('optimizer', 'Overridden', true);     // filled like a completed step, labelled Overridden
  const optimizer = ui.stage('optimizer');
  assert.match(optimizer, /class="fresult st-in"><span class="pill st-in">Overridden<[\s\S]*?you chose to continue with the optimized prompt/);
  assert.match(optimizer, /data-stage="optimizer"/);
  assert.match(optimizer, /How each check works/);
});

test('failed fidelity and cache checks retain their own failure indicators', () => {
  const ui = dashboard({
    final_status: 'answered', fidelity_passed: false, response: 'Answer',
    decision_log: [
      ...prepared.slice(0, -1), entry('verify_fidelity', 'fail → using original prompt'),
      entry('cache_lookup', 'error_fallback'), entry('route_model', 'gpt-oss-120b'),
      entry('generate_response', 'ok', { simulated: false }), audit('answered')
    ]
  });
  ui.indicator('optimizer', 'Failed', false);
  ui.indicator('cache', 'Failed', false);
  ui.indicator('routing', 'Live success', true);
});


test('an answered audit without response text cannot display live success', () => {
  const ui = dashboard({
    final_status: 'answered', risk_label: 'safe',
    decision_log: [...routed, entry('generate_response', 'ok', { simulated: false }), audit('answered')]
  });
  ui.indicator('overview', 'Failed', false);
  ui.indicator('routing', 'Failed', false);
  assert.ok(ui.stage('routing').includes('The gateway returned no response text.'));
});


test('submissions replace the prior run and reject malformed results without rendering them', async () => {
  const integration = readFileSync(join(__dirname, '../site/live-integration.js'), 'utf8');
  const handlers = {};
  const events = [];
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      innerHTML: '', before() {}, focus() {}, addEventListener() {}, scrollIntoView() {},
      querySelector: element
    });
    return elements.get(id);
  }
  const calls = [];
  let reply;
  let viewWhileRunning = '';
  const context = {
    document: {
      getElementById: id => element('#' + id),
      querySelector: element,
      createElement: tag => tag === 'section' ? element('form-container') : node()
    },
    window: {
      addEventListener: (name, handler) => { handlers[name] = handler; },
      dispatchEvent(event) {
        events.push(event.detail.phase);
        handlers[event.type](event);
      }
    },
    CustomEvent: class { constructor(type, { detail }) { this.type = type; this.detail = detail; } },
    navigator: {}, location: { hash: '#overview' },
    fetch: async (url, options) => {
      calls.push([url, JSON.parse(options.body).text, JSON.parse(options.body).techniques]);
      viewWhileRunning = element('#view').innerHTML;
      // A whole run in one step reply (page 'overview' keeps this test on the Overview page).
      return { ok: true, json: async () => reply && { run_id: 'r1', page: 'overview', next_page: null, done: true, state: reply } };
    }
  };
  element('#run-all').addEventListener = (name, handler) => { handlers.runAll = handler; };
  runInNewContext(app, context);
  runInNewContext(integration, context);

  async function submit(prompt, result) {
    element('#live-prompt').value = prompt;
    reply = result;
    viewWhileRunning = '';
    await handlers.runAll();
    assert.match(viewWhileRunning, /Waiting for the gateway/);
    assert.doesNotMatch(viewWhileRunning, /prior answer/);
    assert.equal(element('#run-all').disabled, false);
  }

  const firstPrompt = '<img src=x onerror=alert(1)> & text';
  await submit(firstPrompt, {
    risk_label: 'safe', final_status: 'answered', original_prompt: firstPrompt, response: 'prior answer',
    decision_log: [entry('generate_response', 'ok', { simulated: true }), audit('answered')]
  });
  assert.match(element('#view').innerHTML, /&lt;img.*&gt; &amp; text/);
  assert.doesNotMatch(element('#view').innerHTML, /<img/);
  assert.match(element('#view').innerHTML, /prior answer/);
  assert.match(element('#view').innerHTML, /N\/A/);

  for (const malformed of [null, { risk_label: 'safe', final_status: 'answered', decision_log: [null] }]) {
    await submit('Malformed response test', malformed);
    assert.equal(element('#live-status').textContent, 'Request failed');
    assert.match(element('#live-error').textContent, /invalid gateway result/);
    assert.doesNotMatch(element('#view').innerHTML, /prior answer/);
  }

  await submit('Fresh submission', {
    risk_label: 'unsafe', final_status: 'blocked', response: 'Fresh refusal',
    decision_log: [entry('screen_risk', 'unsafe'), audit('blocked')]
  });
  assert.match(element('#view').innerHTML, /Fresh refusal/);
  assert.equal(element('#live-error').hidden, true);
  assert.deepEqual(events, ['running', 'complete', 'running', 'failed', 'running', 'failed', 'running', 'complete']);
  assert.deepEqual(calls[0], ['/gateway/steps', firstPrompt, undefined], 'Auto mode sends no method or model choice');
});

test('step-by-step run: Next runs the next part and the fidelity choice continues the same run', async () => {
  const integration = readFileSync(join(__dirname, '../site/live-integration.js'), 'utf8');
  const handlers = {};
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      innerHTML: '', before() {}, focus() {}, scrollIntoView() {}, querySelector: element, querySelectorAll: () => [],
      addEventListener(name, handler) { handlers[id + ':' + name] = handler; }
    });
    return elements.get(id);
  }
  // Like a browser: assigning 'risk' reads back as '#risk'.
  const location = { value: '#overview', get hash() { return this.value; },
    set hash(next) { this.value = next.startsWith('#') ? next : '#' + next; } };
  const calls = [];
  const replies = [];
  const context = {
    document: { getElementById: id => element('#' + id), querySelector: element,
      createElement: tag => tag === 'section' ? element('form-container') : node() },
    window: {
      addEventListener: (name, handler) => { handlers[name] = handler; },
      dispatchEvent(event) { handlers[event.type]?.(event); }
    },
    CustomEvent: class { constructor(type, init = {}) { this.type = type; this.detail = init.detail; } },
    navigator: {}, location,
    fetch: async (url, options) => {
      if (optionReply(url)) return optionReply(url);
      calls.push([url, options.body == null ? null : JSON.parse(options.body)]);
      return { ok: true, json: async () => replies.shift() };
    }
  };
  element('#live-form').addEventListener = (name, handler) => { handlers.submit = handler; };
  fakeManualPanel(element);
  runInNewContext(app, context);
  runInNewContext(integration, context);
  const view = () => element('#view').innerHTML;
  const bar = () => element('#stepbar').innerHTML;
  const show = () => { handlers.hashchange(); };

  const intent = entry('classify_intent', 'unknown');
  const base = { original_prompt: 'Help me study', intent: 'unknown', intent_confidence: 0.4 };
  show();
  assert.match(bar(), /data-act="start">Next: Risk screening/);
  assert.doesNotMatch(view(), /Run gateway/);

  // Next on the Overview: intent classification, then risk screening, and the dashboard moves to Risk.
  replies.push({ run_id: 'r1', page: 'overview', next_page: 'risk', done: false,
    state: { ...base, decision_log: [intent] } });
  replies.push({ run_id: 'r1', page: 'risk', next_page: 'optimizer', done: false,
    state: { ...base, risk_label: 'safe', risk_score: 0.01, decision_log: [intent, safe] } });
  // Manual mode: the user unticks context pruning and picks the 4B model before starting.
  await handlers['#mode-manual:click']();
  assert.equal(element('#manual-panel').hidden, false);
  assert.equal(element('#mode-manual')['aria-pressed'], 'true');
  element('#methods-list').children.find(label => label.children[0].value === 'prune').children[0].checked = false;
  element('#manual-model').value = 'ollama-gemma3-4b';
  element('#live-prompt').value = 'Help me study';
  handlers['#stepbar:click']({ target: { closest: sel => sel === '[data-act="start"]' ? {} : null } });
  for (let i = 0; i < 5; i++) await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls[0], ['/gateway/steps', { text: 'Help me study', review_fidelity: true, techniques: ['whitespace'], model: 'ollama-gemma3-4b' }]);
  assert.deepEqual(calls[1], ['/gateway/steps/r1/next', {}]);
  assert.equal(location.hash, '#risk');
  show();
  assert.match(view(), /Screening decision/);
  assert.match(bar(), /Run next: Token optimizer/);
  assert.equal(element('#run-all').textContent, 'Run the rest');
  location.hash = '#cache'; show();
  assert.match(view(), /has not run yet/);
  location.hash = '#risk'; show();

  // The optimizer step fails fidelity: the run waits for the user's choice instead of Next.
  const paused = { ...base, risk_label: 'safe', awaiting_fidelity_review: true, fidelity_passed: false,
    optimized_prompt: 'Help study', fidelity_checks: { similarity: 0.7, min_similarity: 0.8, similarity_ok: false },
    decision_log: [intent, safe, entry('optimize_prompt', 'full mode'), entry('verify_fidelity', 'fail → awaiting user review')] };
  replies.push({ run_id: 'r1', page: 'optimizer', next_page: 'audit', done: false, state: paused });
  handlers['#stepbar:click']({ target: { closest: sel => sel === '[data-act="run-next"]' ? {} : null } });
  await new Promise(resolve => setImmediate(resolve));
  location.hash = '#optimizer'; show();
  assert.match(view(), /Fidelity check failed: choose which prompt to send/);
  assert.match(bar(), /Choose a prompt above to continue/);
  assert.doesNotMatch(bar(), /run-next/);

  replies.push({ run_id: 'r1', page: 'optimizer', next_page: 'cache', done: false,
    state: { ...paused, awaiting_fidelity_review: false,
      decision_log: [...paused.decision_log, entry('verify_fidelity', 'fail → user override: using optimized prompt', { user_override: true })] } });
  handlers['gateway-fidelity-choice']({ detail: { choice: 'optimized' } });
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls[3], ['/gateway/steps/r1/fidelity', { choice: 'optimized', run_all: false }]);
  show();
  assert.match(bar(), /Run next: Semantic cache/);

  // Reset: back to an empty Overview, the server drops the run, and Next starts afresh.
  handlers['#reset:click']();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls[4], ['/gateway/steps/r1', null]);
  assert.equal(location.hash, '#overview');
  assert.equal(element('#live-prompt').value, '');
  assert.equal(element('#run-all').textContent, 'Run whole gateway');
  show();
  assert.match(view(), /Enter a prompt above/);
  assert.match(bar(), /data-act="start">Next: Risk screening/);
  assert.doesNotMatch(element('#timeline').innerHTML, /Completed|Pending/);
});

test('model Markdown renders fixed tags and escapes executable markup', () => {
  const response = '## Summary\n**Coverage**\n- One\n- Two\n\n1. First\n2. Second\n\n| Term | Meaning |\n| --- | --- |\n| Premium | Payment |\n\n<img src=x onerror=alert(1)> [click](javascript:alert(2))';
  const ui = dashboard({
    final_status: 'answered', risk_label: 'safe', response,
    response_source: { mode: 'local', provider: 'Ollama', model: 'gemma3:4b' },
    decision_log: [...routed, entry('generate_response', 'ok', { simulated: false }), audit('answered')]
  });
  const html = ui.stage('overview');
  assert.match(html, /<h4>Summary<\/h4>/);
  assert.match(html, /<strong>Coverage<\/strong>/);
  assert.match(html, /<ul><li>One<\/li><li>Two<\/li><\/ul>/);
  assert.match(html, /<ol><li>First<\/li><li>Second<\/li><\/ol>/);
  assert.match(html, /<table>.*<td>Premium<\/td>/);
  assert.match(html, /&lt;img/);
  assert.doesNotMatch(html, /<img|<a\b/);
  ui.indicator('overview', 'Local success', true);
});

// Run insights (dashboard.js): a separate screen, drawn into its own root while the hash is #dashboard.
function insights(result, hash = '#dashboard') {
  const code = readFileSync(join(__dirname, '../site/dashboard.js'), 'utf8');
  const handlers = {};
  const created = [];
  const modes = [];
  const el = () => ({ innerHTML: '', hidden: false, style: {}, append() {}, setAttribute() {}, addEventListener() {} });
  const location = { hash };
  runInNewContext(code, {
    document: { createElement: el, getElementById: () => null, documentElement: { scrollHeight: 0 },
      body: { append: c => created.push(c), classList: { toggle: (name, on) => modes.push([name, on]) } } },
    window: { addEventListener: (name, handler) => { handlers[name] = handler; }, innerHeight: 0, scrollY: 0 },
    location
  });
  handlers['gateway-run']({ detail: { phase: 'complete', result } });
  return { html: () => created[0].innerHTML, modes, location, handlers };
}

const fullRun = {
  query_id: 'Q-test', final_status: 'answered', risk_label: 'safe', risk_score: 0.31, risk_categories: [],
  original_prompt: '<b>Hello</b> is my pipe covered?', prompt_for_model: 'is my pipe covered?', optimized_prompt: 'is my pipe covered?',
  original_tokens: 40, optimized_tokens: 25, model_input_tokens: 25, intent: 'insurance.claims.coverage_question',
  intent_confidence: 0.93, model_id: 'ollama-local', model_tier: 'Small', response: 'Yes, it is covered.', latency_ms: 2100,
  fidelity_passed: true, cache_hit: false, cache_similarity: 0.42,
  techniques_applied: [{ id: 'whitespace', name: 'Whitespace normalization', tokens_before: 40, tokens_after: 35, changes: [1] },
    { id: 'filler', name: 'Filler phrase removal', tokens_before: 35, tokens_after: 25, changes: [1] }],
  fidelity_checks: { similarity: 0.86, min_similarity: 0.8, similarity_ok: true, entity_recall: 1, min_entity_recall: 1,
    entity_recall_ok: true, question_ok: true, missing_question_entities: [], nli_enabled: false },
  decision_log: [
    entry('classify_intent', 'insurance.claims.coverage_question', { runner_up: 'insurance.policy.question', runner_up_confidence: 0.04 }),
    entry('screen_risk', 'safe', { backend: 'model', whole_prompt_score: 0.01, segments_scored: 2,
      segment_scores: [{ text: 'is my pipe covered?', score: 0.31 }, { text: 'Hello', score: 0.02 }] }),
    entry('optimize_prompt', 'full mode', { user_selected: true }), entry('verify_fidelity', 'pass'),
    entry('cache_lookup', 'miss', { min_similarity: 0.9 }),
    entry('route_model', 'ollama-local', { user_selected: true, selected_model: 'gemma3:1b', intent_tier: 'Medium', risk_tier: 'Small',
      required_tier: 'Medium', below_required_tier: true }),
    entry('generate_response', 'ok', { simulated: false, provider: 'Ollama', provider_model: 'gemma3:1b', prompt_tokens: 30, completion_tokens: 90 }),
    audit('answered')].map((e, i) => ({ ...e, duration_ms: 10 * (i + 1) }))
};

test('the dashboard is its own screen with charts for every step', () => {
  const ui = insights(fullRun);
  const html = ui.html();
  assert.deepEqual(ui.modes.at(-1), ['dash-mode', true], 'the gateway UI is hidden while the dashboard is open');
  for (const text of ['Run insights', 'Back to gateway', 'Prompt reduction', '37.5%', 'Manual mode', 'Score by sentence',
    'Tokens removed by each method', 'Fidelity checks', 'Model tier requirements', 'Below required tier', 'Generation tokens',
    'Time per step', 'Decision log', 'View data']) {
    assert.ok(html.includes(text), `dashboard shows ${text}`);
  }
  assert.match(html, /<svg viewBox="0 0 \d+ 240" role="img"/, 'token waterfall is drawn');
  assert.match(html, /role="meter"/, 'meters carry their values for screen readers');
  assert.ok(html.includes('&lt;b&gt;Hello&lt;/b&gt;') && !html.includes('<b>Hello</b>'), 'prompt text is escaped');
  for (const id of ['summary', 'flow', 'prompts', 'risk', 'intent', 'optimizer', 'cache', 'routing', 'timing', 'audit']) {
    assert.match(html, new RegExp(`data-jump="ins-${id}"`), `outline links to ${id}`);
    assert.match(html, new RegExp(`id="ins-${id}"`), `section ${id} exists`);
  }
});

test('leaving the dashboard restores the gateway screen', () => {
  const ui = insights(fullRun);
  ui.location.hash = '#risk';
  ui.handlers.hashchange();
  assert.equal(ui.html(), '');
  assert.deepEqual(ui.modes.at(-1), ['dash-mode', false]);
  ui.location.hash = '#dashboard';
  ui.handlers.hashchange();
  assert.match(ui.html(), /href="#risk"/, 'Back returns to the page the user came from');
});

test('the dashboard before any run shows an empty state', () => {
  const ui = insights(null);
  assert.match(ui.html(), /No run yet/);
});
