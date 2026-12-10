(function () {
  'use strict';

  // Run insights: a separate screen (#dashboard) that shows one gateway run with charts.
  // It listens to the same 'gateway-run' events as app.js and draws into its own root; while it is open
  // the gateway's header, prompt form and step bar are hidden (body.dash-mode, dashboard.css).
  // Thresholds and model names come from GET /gateway/settings.

  const root = document.createElement('div');
  root.id = 'insights';
  root.className = 'ins';
  document.body.append(root);
  const tip = document.createElement('div');
  tip.className = 'ins-tip';
  tip.setAttribute?.('role', 'tooltip');
  tip.hidden = true;
  document.body.append(tip);

  let result = null;        // the latest GatewayState (partial during a step-by-step run)
  let step = null;          // {run_id, page, next_page, done} for a step-by-step run
  let config = null;        // GET /gateway/settings
  let configState = 'idle';
  let backTo = location.hash && location.hash !== '#dashboard' ? location.hash.slice(1) : 'overview';  // page to return to

  // ---------- small helpers ----------
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  })[c]);
  const isNum = Number.isFinite;
  const num = (v, digits = 4) => !isNum(v) ? "—" : v !== 0 && Math.abs(v) < 0.01 ? v.toPrecision(2) : v.toLocaleString(undefined, { maximumFractionDigits: digits });
  const pct = v => isNum(v) ? (Math.round(v * 1000) / 10).toLocaleString() + '%' : '—';
  const ms = v => isNum(v) ? (v >= 1000 ? (v / 1000).toFixed(2) + ' s' : Math.round(v).toLocaleString() + ' ms') : '—';
  const money = v => isNum(v) ? (v === 0 ? '$0' : '$' + v.toFixed(6)) : '—';
  const clamp01 = v => Math.max(0, Math.min(1, v));
  const entries = node => (result?.decision_log ?? []).filter(e => e.node === node);
  const latest = node => entries(node).at(-1);
  const failed = e => ['error', 'error_fallback'].includes(e?.decision);
  const inProgress = () => Boolean(step) && !step.done;
  const tipAttrs = (value, label) => `tabindex="0" data-tip-value="${esc(value)}" data-tip-label="${esc(label)}"`;

  const SHORT = { whitespace: 'Whitespace', formatting: 'Markup', filler: 'Filler', verbose: 'Concise',
    dedup: 'Dedup', prune: 'Pruning', telegraphic: 'Articles' };
  const NODE_NAMES = {
    classify_intent: 'Intent', screen_risk: 'Risk screening', handle_unsafe: 'Safety response',
    optimize_prompt: 'Optimizer', verify_fidelity: 'Fidelity check', cache_lookup: 'Cache lookup',
    route_model: 'Routing', generate_response: 'Generation', cache_store: 'Cache store', finalize_audit: 'Audit'
  };

  // ---------- status: always an icon and a label, never colour alone ----------
  const ICON = {
    good: '<path d="M5 12l5 5 9-10"/>',
    critical: '<path d="M6 6l12 12M18 6L6 18"/>',
    warning: '<path d="M12 7v6M12 17h.01"/>',
    neutral: '<path d="M7 12h10"/>',
    pending: '<circle cx="12" cy="12" r="1"/><circle cx="6" cy="12" r="1"/><circle cx="18" cy="12" r="1"/>'
  };
  const STATUS = {
    ok: ['Done', 'good'], hit: ['Cache hit', 'good'], answered: ['Answered', 'good'], cached: ['Cached', 'good'],
    passed: ['Passed', 'good'], blocked: ['Blocked', 'critical'], failed: ['Failed', 'critical'],
    redirected: ['Redirected', 'warning'], review: ['Needs review', 'warning'], overridden: ['Overridden', 'warning'],
    simulated: ['Simulated', 'neutral'], skipped: ['Skipped', 'neutral'], pending: ['Pending', 'pending'],
    miss: ['Miss', 'neutral']
  };
  function chip(key, label) {
    const [text, tone] = STATUS[key] ?? [key, 'neutral'];
    return `<span class="ins-chip tone-${tone}"><svg viewBox="0 0 24 24" aria-hidden="true">${ICON[tone]}</svg>${esc(label ?? text)}</span>`;
  }

  function statusOf(node) {
    const e = latest(node);
    if (!e) return inProgress() ? 'pending' : 'skipped';
    if (e.decision === 'skipped') return 'skipped';
    if (failed(e)) return 'failed';
    if (node === 'screen_risk') return { unsafe: 'blocked', redirect: 'redirected' }[e.decision] ?? 'ok';
    if (node === 'verify_fidelity') {
      if (result.fidelity_passed) return 'passed';
      if (e.metrics?.user_override) return 'overridden';
      if (result.awaiting_fidelity_review) return 'review';
      return 'failed';
    }
    if (node === 'cache_lookup') return result.cache_hit ? 'hit' : 'miss';
    if (node === 'route_model' && e.decision === 'no_eligible_model') return 'failed';
    if (node === 'generate_response') return e.decision !== 'ok' ? 'failed' : e.metrics?.simulated ? 'simulated' : 'ok';
    return 'ok';
  }

  // ---------- chart pieces ----------
  // A 0–1 meter: fill (or a marker), thresholds as labelled ticks. role="meter" carries the value for screen readers.
  function meter({ value, label, thresholds = [], passed = null, marker = false, zones = null }) {
    if (!isNum(value)) return `<p class="ins-muted">${esc(label)}: not measured</p>`;
    const at = v => (clamp01(v) * 100).toFixed(1) + '%';
    const tone = passed === false ? 'bad' : 'ok';
    const track = zones
      ? `<div class="ins-zones">${zones.map(z => `<span class="zone-${z.tone}" style="left:${at(z.from)};width:calc(${at(z.to)} - ${at(z.from)})"></span>`).join('')}</div>`
      : `<span class="ins-fill fill-${tone}" style="width:${at(value)}"></span>`;
    return `<div class="ins-meter" role="meter" aria-valuemin="0" aria-valuemax="1" aria-valuenow="${value}" aria-label="${esc(label)}"
        ${tipAttrs(num(value), label)}>
      <div class="ins-track track-${zones ? 'zones' : tone}">${track}
        ${marker ? `<span class="ins-marker" style="left:${at(value)}"></span>` : ''}
        ${thresholds.map(t => `<span class="ins-tick" style="left:${at(t.at)}"><em>${esc(t.label)}</em></span>`).join('')}
      </div></div>`;
  }

  function dataTable(caption, head, rows) {
    if (!rows.length) return '';
    return `<details class="ins-data"><summary>View data</summary><table><caption>${esc(caption)}</caption>
      <thead><tr>${head.map(h => `<th scope="col">${esc(h)}</th>`).join('')}</tr></thead>
      <tbody>${rows.map(r => `<tr>${r.map(c => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody></table></details>`;
  }

  function facts(items) {
    const shown = items.filter(([, v]) => v !== undefined && v !== null && v !== '');
    return shown.length ? `<dl class="ins-facts">${shown.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('')}</dl>` : '';
  }

  function settingsUsed(items) {
    const shown = items.filter(([, v]) => v !== undefined && v !== null && v !== '');
    return shown.length ? `<details class="ins-settings"><summary>Settings used</summary>${facts(shown)}</details>` : '';
  }

  function card(id, title, subtitle, body, wide = false) {
    return `<section class="ins-card${wide ? ' wide' : ''}" id="ins-${id}" aria-labelledby="ins-${id}-h">
      <header><h2 id="ins-${id}-h">${esc(title)}</h2>${subtitle ? `<p>${esc(subtitle)}</p>` : ''}</header>${body}</section>`;
  }

  // ---------- sections ----------
  function summary() {
    const d = result;
    const status = d.final_status ?? (inProgress() ? 'pending' : null);
    const reduction = isNum(d.original_tokens) && isNum(d.model_input_tokens) && d.original_tokens
      ? (d.original_tokens - d.model_input_tokens) / d.original_tokens : null;
    const tiles = [
      ['Original tokens', num(d.original_tokens)],
      ['Tokens sent to the model', num(d.model_input_tokens)],
      ['Risk score', num(d.risk_score, 4), d.risk_label ?? ''],
      ['Model', latest('route_model')?.metrics?.selected_model ?? (d.model_id || '—'), d.model_tier ?? ''],
      ['Estimated input cost', money(d.total_cost ?? d.cost_estimate)],
      ['Total latency', ms(d.latency_ms)]
    ];
    return `<section class="ins-hero" id="ins-summary" aria-label="Summary">
      <div class="ins-hero-main">
        <span class="ins-label">Prompt reduction</span>
        <span class="ins-hero-num">${reduction == null ? '—' : pct(reduction)}</span>
        <span class="ins-muted">${reduction == null ? 'No prompt was sent to a model' : `${num(d.original_tokens)} → ${num(d.model_input_tokens)} tokens`}</span>
        <div class="ins-hero-status">${status ? chip(status) : ''}</div>
      </div>
      <div class="ins-tiles">${tiles.map(([label, value, sub]) => `<div class="ins-tile"><span class="ins-label">${esc(label)}</span>
        <span class="ins-tile-val">${esc(value)}</span>${sub ? `<span class="ins-muted">${esc(sub)}</span>` : ''}</div>`).join('')}</div>
    </section>`;
  }

  function flow() {
    const nodes = ['classify_intent', 'screen_risk', 'optimize_prompt', 'verify_fidelity', 'cache_lookup',
      'route_model', 'generate_response', 'finalize_audit'];
    if (latest('handle_unsafe')) nodes.splice(2, 0, 'handle_unsafe');
    return card('flow', 'Pipeline', 'Each step of this run, in order, with the time it took.',
      `<ol class="ins-flow">${nodes.map(n => {
        const time = entries(n).reduce((sum, e) => sum + (e.duration_ms ?? 0), 0);
        return `<li><span class="ins-flow-name">${esc(NODE_NAMES[n])}</span>${chip(statusOf(n))}
          <span class="ins-muted">${time ? ms(time) : '&nbsp;'}</span></li>`;
      }).join('')}</ol>`, true);
  }

  function prompts() {
    const d = result;
    const sent = d.prompt_for_model;
    return card('prompts', 'Prompts', sent && sent !== d.original_prompt ? 'What the customer wrote, and what the model received.' : 'What the customer wrote.',
      `<div class="ins-two"><div><span class="ins-label">Customer prompt</span><p class="ins-quote">${esc(d.original_prompt)}</p></div>
        ${sent && sent !== d.original_prompt ? `<div><span class="ins-label">Sent to the model</span><p class="ins-quote">${esc(sent)}</p></div>` : ''}</div>`
      + (d.response ? `<span class="ins-label">Response</span><p class="ins-quote ins-response">${esc(d.response)}</p>` : ''), true);
  }

  function risk() {
    const d = result, e = latest('screen_risk'), m = e?.metrics ?? {}, c = config?.risk ?? {};
    if (!e) return card('risk', 'Risk screening', 'Not run yet.', '');
    const redirect = c.redirect_threshold, block = c.block_threshold;
    const zone = s => !isNum(redirect) ? 'ok' : s >= block ? 'critical' : s >= redirect ? 'warning' : 'ok';
    const thresholds = isNum(redirect) ? [{ at: redirect, label: `redirect ${redirect}` }, { at: block, label: `block ${block}` }] : [];
    const zones = isNum(redirect) ? [{ from: 0, to: redirect, tone: 'ok' }, { from: redirect, to: block, tone: 'warning' },
      { from: block, to: 1, tone: 'critical' }] : null;
    const sentences = m.segment_scores ?? [];
    const bars = [
      ...(isNum(m.whole_prompt_score) ? [{ text: 'Whole prompt', score: m.whole_prompt_score, whole: true }] : []),
      ...sentences
    ];
    const barRows = bars.map(b => `<div class="ins-hbar" ${tipAttrs(num(b.score, 4), b.text)}>
        <span class="ins-hbar-label${b.whole ? ' strong' : ''}" title="${esc(b.text)}">${esc(b.whole ? b.text : `“${b.text}”`)}</span>
        <span class="ins-hbar-track">${thresholds.map(t => `<i style="left:${(t.at * 100).toFixed(1)}%"></i>`).join('')}
          <span class="ins-hbar-fill zone-${zone(b.score)}" style="width:${(clamp01(b.score) * 100).toFixed(1)}%"></span></span>
        <span class="ins-hbar-val">${num(b.score, 4)}</span></div>`).join('');
    return card('risk', 'Risk screening', 'The toxicity score that decided this prompt, against the redirect and block thresholds.',
      `<div class="ins-risk-head"><div><span class="ins-label">Risk score</span><span class="ins-big">${num(d.risk_score, 4)}</span></div>${chip(statusOf('screen_risk'))}</div>`
      + meter({ value: d.risk_score, label: 'Risk score', thresholds, zones, marker: true })
      + `<div class="ins-legend"><span><i class="zone-ok"></i>Safe</span><span><i class="zone-warning"></i>Redirect to a human</span><span><i class="zone-critical"></i>Block</span></div>`
      + (bars.length > 1 ? `<h3>Score by sentence</h3><p class="ins-muted">Each sentence is scored on its own and the highest score is used, so a harmful sentence can't hide in a long prompt.</p>
          <div class="ins-hbars">${barRows}</div>`
        + dataTable('Risk score by sentence', ['Text', 'Score'], bars.map(b => [b.text, num(b.score, 4)])) : '')
      + facts([['Categories', d.risk_categories?.length ? d.risk_categories.join(', ') : 'None'],
        ['Category confidence', m.category_confidence != null ? num(m.category_confidence) : null],
        [m.flagged_by === 'window' ? 'Words that decided it' : 'Sentence that decided it', m.flagged_segment ? `“${m.flagged_segment}”` : null],
        ['Word windows scored', isNum(m.windows_scored) ? m.windows_scored : null],
        ['Decision', e.reason]])
      + settingsUsed([['Block threshold', block], ['Redirect threshold', redirect],
        ['Sentence-by-sentence scoring', c.segment_scoring == null ? null : c.segment_scoring ? 'On' : 'Off'],
        ['Word-window scoring', c.window_scoring == null ? null : c.window_scoring ? `On (${c.window_words ?? 5} words)` : 'Off'],
        ['Toxicity detector', c.detector_model], ['Category classifier', c.category_model], ['Backend', m.backend]]));
  }

  // Waterfall: original tokens, then what each method removed, then the tokens sent.
  function waterfall() {
    const d = result, steps = d.techniques_applied ?? [];
    if (!isNum(d.original_tokens)) return '';
    const sent = isNum(d.model_input_tokens) ? d.model_input_tokens : d.optimized_tokens;
    const cols = [{ kind: 'total', label: 'Original', name: 'Original prompt', top: d.original_tokens, bottom: 0 },
      ...steps.map(t => ({ kind: 'cut', label: SHORT[t.id] ?? t.id, name: t.name ?? t.id,
        top: t.tokens_before, bottom: t.tokens_after, removed: t.tokens_before - t.tokens_after })),
      ...(isNum(sent) ? [{ kind: 'total', label: 'Sent', name: 'Sent to the model', top: sent, bottom: 0 }] : [])];
    const max = Math.max(...cols.map(c => c.top), 1);
    const W = Math.max(520, cols.length * 78), H = 240, padL = 44, padB = 40, padT = 22;
    const plotH = H - padB - padT, slot = (W - padL) / cols.length, bw = Math.min(24, slot * 0.5);
    const y = v => padT + plotH - (v / max) * plotH;
    const ticks = [0, 0.25, 0.5, 0.75, 1].map(f => Math.round(max * f));
    const grid = ticks.map(t => `<line x1="${padL}" x2="${W}" y1="${y(t)}" y2="${y(t)}" class="ins-gridline"/>
      <text x="${padL - 8}" y="${y(t) + 4}" text-anchor="end" class="ins-axis">${num(t)}</text>`).join('');
    const marks = cols.map((c, i) => {
      const x = padL + slot * i + (slot - bw) / 2, h = Math.max(1, y(c.bottom) - y(c.top));
      const value = c.kind === 'total' ? num(c.top) : c.removed > 0 ? '−' + num(c.removed) : '0';
      const tipValue = c.kind === 'total' ? `${num(c.top)} tokens` : `−${num(c.removed)} tokens (${num(c.top)} → ${num(c.bottom)})`;
      return `<g class="ins-wf-col" ${tipAttrs(tipValue, c.name)}>
        <rect x="${x - 6}" y="${padT}" width="${bw + 12}" height="${plotH}" class="ins-hit"/>
        <rect x="${x}" y="${y(c.top)}" width="${bw}" height="${h}" rx="3" class="${c.kind === 'total' ? 'ins-total' : 'ins-cut'}"/>
        <text x="${x + bw / 2}" y="${y(c.top) - 6}" text-anchor="middle" class="ins-val">${value}</text>
        <text x="${x + bw / 2}" y="${H - padB + 16}" text-anchor="middle" class="ins-axis">${esc(c.label)}</text></g>`;
    }).join('');
    return `<h3>Tokens removed by each method</h3>
      <div class="ins-legend"><span><i class="ins-total"></i>Token count</span><span><i class="ins-cut"></i>Tokens removed</span></div>
      <div class="ins-chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Waterfall of tokens: ${esc(cols.map(c => `${c.name} ${c.kind === 'total' ? c.top : '−' + c.removed}`).join(', '))}">${grid}
        <line x1="${padL}" x2="${W}" y1="${y(0)}" y2="${y(0)}" class="ins-base"/>${marks}</svg></div>`
      + dataTable('Tokens by optimizer method', ['Step', 'Tokens before', 'Tokens after', 'Removed'],
        cols.map(c => c.kind === 'total' ? [c.name, '', num(c.top), ''] : [c.name, num(c.top), num(c.bottom), num(c.removed)]));
  }

  function fidelity() {
    const c = result.fidelity_checks;
    if (!c) return '';
    const nliPairs = c.nli_pairs_checked ?? 0;
    const nliFailing = (c.nli_flags ?? []).filter(f => f.issue !== 'loses detail' || c.require_no_loss).length;
    const rows = [
      ['Meaning similarity', c.similarity, c.min_similarity, c.similarity_ok, `needs ≥ ${num(c.min_similarity)}`],
      ['Numbers and IDs kept', c.entity_recall, c.min_entity_recall, c.entity_recall_ok,
        c.missing_entities?.length ? 'missing ' + c.missing_entities.join(', ') : `needs ≥ ${pct(c.min_entity_recall)}`],
      ['Question details kept', c.question_ok ? 1 : 0, 1, c.question_ok,
        c.missing_question_entities?.length ? 'missing ' + c.missing_question_entities.join(', ') : 'all kept'],
      ...(c.nli_enabled && nliPairs ? [['Lines that keep their meaning (NLI)', (nliPairs - nliFailing) / nliPairs, 1, c.nli_ok,
        `${nliPairs - nliFailing} of ${nliPairs} changed lines`]] : [])
    ];
    return `<h3>Fidelity checks</h3><p class="ins-muted">Each check's value against its threshold. All must pass for the optimized prompt to be sent.</p>
      <div class="ins-meters">${rows.map(([name, value, min, ok, note]) => `<div class="ins-meter-row">
        <div class="ins-meter-head"><span>${esc(name)}</span>${chip(ok ? 'passed' : 'failed')}</div>
        ${meter({ value, label: name, passed: ok, thresholds: isNum(min) && min < 1 ? [{ at: min, label: `min ${num(min)}` }] : [] })}
        <span class="ins-muted">${esc(num(value, 3))} · ${esc(note)}</span></div>`).join('')}</div>`
      + dataTable('Fidelity checks', ['Check', 'Value', 'Threshold', 'Result'],
        rows.map(([name, value, min, ok]) => [name, num(value, 4), num(min), ok ? 'Passed' : 'Failed']));
  }

  function optimizer() {
    const d = result, attempts = entries('optimize_prompt'), m = attempts.at(-1)?.metrics ?? {}, c = config?.optimizer ?? {};
    if (!attempts.length) return card('optimizer', 'Token optimizer', 'Not run for this prompt.', '');
    const methods = (d.techniques_applied ?? []).map(t => `<span class="ins-tag">${esc(t.name ?? t.id)}</span>`).join('');
    return card('optimizer', 'Token optimizer', m.user_selected ? 'Manual mode: you chose the methods.' : 'Auto mode: the gateway chose the methods.',
      `<div class="ins-tags">${methods || '<span class="ins-muted">No methods: the prompt was sent unchanged.</span>'}</div>`
      + waterfall() + fidelity()
      + facts([['Attempts', attempts.map(a => a.decision).join(' → ')], ['Fidelity result', STATUS[statusOf('verify_fidelity')]?.[0]],
        ['Prompt sent on', d.prompt_for_model == null ? null : d.prompt_for_model === d.optimized_prompt ? 'Optimized prompt' : 'Original prompt']])
      + settingsUsed([['Auto preset', c.presets?.full?.join(', ')], ['Safe-mode retry preset', c.presets?.safe?.join(', ')],
        ['Max attempts', c.max_attempts], ['Token counter', c.token_counter],
        ['NLI model', c.fidelity?.nli?.enabled ? c.fidelity.nli.model : c.fidelity ? 'Off' : null]]), true);
  }

  function intent() {
    const d = result, e = latest('classify_intent'), m = e?.metrics ?? {}, c = config?.intent ?? {};
    if (!e) return card('intent', 'Intent', 'Not run yet.', '');
    const min = c.min_confidence;
    return card('intent', 'Intent', 'How sure the classifier is, against the confidence it needs.',
      `<div class="ins-risk-head"><div><span class="ins-label">Intent</span><span class="ins-big small">${esc(d.intent)}</span></div></div>`
      + `<div class="ins-meter-row"><div class="ins-meter-head"><span>Confidence</span><span class="ins-muted">${num(d.intent_confidence, 3)}</span></div>
        ${meter({ value: d.intent_confidence, label: 'Intent confidence', passed: isNum(min) ? d.intent_confidence >= min : null,
          thresholds: isNum(min) ? [{ at: min, label: `min ${min}` }] : [] })}</div>`
      + (m.runner_up ? `<div class="ins-meter-row"><div class="ins-meter-head"><span>Runner-up: ${esc(m.runner_up)}</span>
        <span class="ins-muted">${num(m.runner_up_confidence, 3)}</span></div>${meter({ value: m.runner_up_confidence, label: 'Runner-up confidence' })}</div>` : '')
      + settingsUsed([['Model', c.model], ['Minimum confidence (below → unknown)', min]]));
  }

  function cache() {
    const d = result, e = latest('cache_lookup'), c = config?.cache ?? {};
    if (!e) return card('cache', 'Semantic cache', 'Not run for this prompt.', '');
    const min = e.metrics?.min_similarity ?? c.min_similarity;
    return card('cache', 'Semantic cache', 'Similarity to the closest earlier question, against the hit threshold.',
      `<div class="ins-risk-head"><div><span class="ins-label">Lookup</span><span class="ins-big small">${esc(STATUS[statusOf('cache_lookup')]?.[0])}</span></div>${chip(statusOf('cache_lookup'))}</div>`
      + (isNum(d.cache_similarity) ? meter({ value: d.cache_similarity, label: 'Cache similarity', passed: d.cache_hit === true,
        thresholds: isNum(min) ? [{ at: min, label: `hit ≥ ${min}` }] : [] }) : `<p class="ins-muted">${esc(e.reason)}</p>`)
      + settingsUsed([['Backend', c.backend ?? e.metrics?.backend], ['Hit threshold', min], ['Embedding model', c.embedding_model]]));
  }

  // Tier ladder: which tier intent and risk require, the minimum, and the tier actually used.
  function routing() {
    const d = result, e = latest('route_model'), m = e?.metrics ?? {}, c = config?.routing ?? {};
    if (!e) return card('routing', 'Model routing', result.cache_hit ? 'Skipped: the answer came from the cache.' : 'Not run for this prompt.', '');
    const tiers = c.tier_order ?? ['Small', 'Medium', 'Large'];
    const minimum = m.minimum_tier ?? m.required_tier;
    const rows = [['Intent needs', m.intent_tier, 'req'], ['Risk needs', m.risk_tier, 'req'], ['Minimum', minimum, 'min'],
      [m.user_selected ? 'You chose' : 'Used', d.model_tier, m.below_required_tier ? 'below' : 'used']].filter(([, t]) => t);
    const ladder = `<div class="ins-ladder" role="table" aria-label="Model tier requirements">
      <div class="ins-ladder-row head" role="row"><span role="columnheader"></span>${tiers.map(t => `<span role="columnheader">${esc(t)}</span>`).join('')}</div>
      ${rows.map(([label, tier, kind]) => `<div class="ins-ladder-row" role="row"><span role="rowheader">${esc(label)}</span>
        ${tiers.map(t => `<span role="cell">${t === tier ? `<i class="dot-${kind}" ${tipAttrs(t, label)}></i>` : '<i class="dot-empty"></i>'}</span>`).join('')}</div>`).join('')}
    </div>`;
    const g = latest('generate_response'), gm = g?.metrics ?? {};
    const tokens = isNum(gm.prompt_tokens) && isNum(gm.completion_tokens) && gm.prompt_tokens + gm.completion_tokens > 0
      ? `<h3>Generation tokens</h3>${segmented([['Prompt', gm.prompt_tokens, 'ins-total'], ['Completion', gm.completion_tokens, 'ins-cut']])}` : '';
    return card('routing', 'Model routing and generation', m.user_selected ? 'Manual mode: you chose the model.' : 'Auto mode: the gateway chose the model.',
      `<div class="ins-risk-head"><div><span class="ins-label">Model</span><span class="ins-big small">${esc(m.selected_model ?? (d.model_id || '—'))}</span></div>${chip(statusOf('generate_response'))}</div>`
      + ladder
      + (m.below_required_tier ? `<p class="ins-warn">${chip('review', 'Below required tier')} Your chosen model is below the tier automatic routing requires.</p>` : '')
      + tokens
      + facts([['Responding model', gm.provider_model ? `${gm.provider_model} · ${gm.provider}` : null],
        ['Generation time', g ? ms(g.duration_ms) : null], ['Finish reason', gm.finish_reason],
        ['Failed models', d.failed_models?.length ? d.failed_models.join(', ') : null], ['Routing decision', e.reason]])
      + settingsUsed([['Generation mode', c.generation_mode], ['Risk score → minimum tier', (c.risk_tier_rules ?? []).map(r => `≥ ${r.min_score} → ${r.tier}`).join(', ')],
        ['Unknown intent tier', c.unknown_intent_tier], ['Model fallbacks allowed', c.max_model_fallbacks]]), true);
  }

  // A tall segmented bar: one whole split into parts, share printed inside, legend below.
  function segmented(parts) {
    const total = parts.reduce((s, [, v]) => s + v, 0);
    return `<div class="ins-seg" role="img" aria-label="${esc(parts.map(([n, v]) => `${n} ${v}`).join(', '))}">${parts.map(([name, v, cls]) =>
      v ? `<span class="${cls}" style="flex:${v}" ${tipAttrs(`${num(v)} tokens`, name)}>${v / total > 0.12 ? pct(v / total) : ''}</span>` : '').join('')}</div>
      <div class="ins-legend">${parts.map(([name, v, cls]) => `<span><i class="${cls}"></i>${esc(name)} · ${num(v)}</span>`).join('')}</div>`;
  }

  function timing() {
    const rows = (result.decision_log ?? []).filter(e => isNum(e.duration_ms));
    if (!rows.length) return '';
    const max = Math.max(...rows.map(e => e.duration_ms), 1);
    return card('timing', 'Time per step', `Total ${ms(result.latency_ms ?? rows.reduce((s, e) => s + e.duration_ms, 0))}.`,
      `<div class="ins-hbars">${rows.map(e => `<div class="ins-hbar" ${tipAttrs(ms(e.duration_ms), NODE_NAMES[e.node] ?? e.node)}>
        <span class="ins-hbar-label">${esc(NODE_NAMES[e.node] ?? e.node)}</span>
        <span class="ins-hbar-track"><span class="ins-hbar-fill ins-total" style="width:${(100 * e.duration_ms / max).toFixed(1)}%"></span></span>
        <span class="ins-hbar-val">${ms(e.duration_ms)}</span></div>`).join('')}</div>`
      + dataTable('Time per step', ['Step', 'Decision', 'Time'], rows.map(e => [NODE_NAMES[e.node] ?? e.node, e.decision, ms(e.duration_ms)])));
  }

  function audit() {
    const log = result.decision_log ?? [];
    return card('audit', 'Decision log', `${log.length} decisions${result.errors?.length ? `, ${result.errors.length} errors` : ''}.`,
      `<ol class="ins-log">${log.map(e => `<li class="${failed(e) ? 'is-fail' : ''}"><span class="ins-log-dot"></span>
        <div><b>${esc(NODE_NAMES[e.node] ?? e.node)}</b> <span class="ins-tag">${esc(e.decision)}</span>
        <span class="ins-muted">${isNum(e.duration_ms) ? ms(e.duration_ms) : ''}</span><p>${esc(e.reason)}</p></div></li>`).join('')}</ol>`, true);
  }

  // ---------- page ----------
  const SECTIONS = [['summary', 'Summary'], ['flow', 'Pipeline'], ['prompts', 'Prompts'], ['risk', 'Risk screening'],
    ['intent', 'Intent'], ['optimizer', 'Token optimizer'], ['cache', 'Semantic cache'], ['routing', 'Model routing'],
    ['timing', 'Time per step'], ['audit', 'Decision log']];

  function page() {
    const manual = latest('optimize_prompt')?.metrics?.user_selected || latest('route_model')?.metrics?.user_selected;
    const top = `<header class="ins-top"><a class="ins-back" href="#${esc(backTo)}">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M15 6l-6 6 6 6"/></svg>Back to gateway</a>
      <div class="ins-title"><h1>Run insights</h1>${result ? `<span class="ins-muted">${esc(result.query_id ?? '')}</span>` : ''}</div>
      <div class="ins-top-meta">${result ? `<span class="ins-tag">${manual ? 'Manual mode' : 'Auto mode'}</span>`
        + (result.final_status ? chip(result.final_status) : inProgress() ? chip('pending', 'In progress') : '') : ''}</div></header>`;
    if (!result) {
      return top + `<div class="ins-empty"><h2>No run yet</h2><p>Go back to the gateway, enter a prompt and run it. Its charts appear here.</p></div>`;
    }
    const body = summary() + flow() + prompts() + `<div class="ins-grid">${risk()}${intent()}</div>` + optimizer()
      + `<div class="ins-grid">${cache()}${timing()}</div>` + routing() + audit();
    const toc = `<nav class="ins-toc" aria-label="Sections"><span class="ins-label">On this page</span>${SECTIONS.map(([id, label]) =>
      `<button type="button" data-jump="ins-${id}">${esc(label)}</button>`).join('')}</nav>`;
    return top + `<div class="ins-layout">${toc}<main class="ins-body">${body}</main></div>`;
  }

  const open = () => location.hash === '#dashboard';

  function render() {
    const show = open();
    document.body.classList?.toggle('dash-mode', show);
    if (!show) {
      root.innerHTML = '';
      tip.hidden = true;
      return;
    }
    loadConfig();
    root.innerHTML = page();
    spy();
  }

  function loadConfig() {
    if (configState !== 'idle' || typeof fetch !== 'function') return;
    configState = 'loading';
    fetch('/gateway/settings').then(r => r.ok ? r.json() : null).then(data => {
      config = data;
      configState = data ? 'done' : 'idle';
      if (data && open()) render();
    }).catch(() => { configState = 'idle'; });
  }

  // Outline: jump to a section; highlight the one being read.
  function spy() {
    if (typeof root.querySelectorAll !== 'function') return;
    const offset = (root.querySelector('.ins-top')?.getBoundingClientRect().height ?? 64) + 24;
    const ids = SECTIONS.map(([id]) => document.getElementById('ins-' + id)).filter(Boolean);
    if (!ids.length) return;
    let current = ids[0];
    for (const el of ids) if (el.getBoundingClientRect().top - offset <= 0) current = el;
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) current = ids.at(-1);
    root.querySelectorAll('[data-jump]').forEach(b => b.classList.toggle('active', b.dataset.jump === current.id));
  }

  root.addEventListener?.('click', event => {
    const jump = event.target.closest?.('[data-jump]');
    if (jump) document.getElementById(jump.dataset.jump)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });

  // One tooltip for every mark: value first, then what it is. Text only (textContent), never HTML.
  function showTip(event) {
    const mark = event.target.closest?.('[data-tip-value]');
    if (!mark) { tip.hidden = true; return; }
    tip.replaceChildren?.();
    const value = document.createElement('strong');
    value.textContent = mark.dataset.tipValue;
    const label = document.createElement('span');
    label.textContent = mark.dataset.tipLabel;
    tip.append(value, label);
    tip.hidden = false;
    const box = mark.getBoundingClientRect();
    const x = event.clientX ?? box.left + box.width / 2, y = event.clientY ?? box.top;
    tip.style.left = Math.min(window.innerWidth - 260, x + 14) + 'px';
    tip.style.top = Math.max(8, y - 44) + 'px';
  }
  root.addEventListener?.('pointermove', showTip);
  root.addEventListener?.('focusin', showTip);
  root.addEventListener?.('pointerleave', () => { tip.hidden = true; });
  root.addEventListener?.('focusout', () => { tip.hidden = true; });

  window.addEventListener('gateway-run', event => {
    const d = event.detail;
    if (d.phase === 'step-running' || d.phase === 'step-failed') result = d.result ?? result;
    else {
      result = d.result ?? null;
      step = d.step ?? null;
      if (d.phase === 'idle') step = null;
    }
    if (open()) render();
  });
  window.addEventListener('hashchange', () => {
    if (!open() && location.hash) backTo = location.hash.slice(1) || 'overview';
    render();
    if (open()) window.scrollTo?.(0, 0);
  });
  window.addEventListener('scroll', () => { if (open()) spy(); }, { passive: true });
  render();
})();
