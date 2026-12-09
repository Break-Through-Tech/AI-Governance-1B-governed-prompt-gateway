(function () {
  'use strict';

  const ICON = {
    chev: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg>',
    tick: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12l5 5 9-10"/></svg>',
    arrow: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14"/><path d="M13 6l6 6-6 6"/></svg>',
    doc: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6"/></svg>',
    compress: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="color:var(--accent)"><path d="M4 14h6v6"/><path d="M20 10h-6V4"/><path d="M14 10l7-7"/><path d="M3 21l7-7"/></svg>',
    copy: '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
    term: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 17l6-6-6-6"/><path d="M12 19h8"/></svg>',
    shield: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6l8-3z"/></svg>',
    db: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><ellipse cx="12" cy="5.5" rx="8" ry="2.5"/><path d="M4 5.5v6c0 1.4 3.6 2.5 8 2.5s8-1.1 8-2.5v-6"/><path d="M4 11.5v6c0 1.4 3.6 2.5 8 2.5s8-1.1 8-2.5v-6"/></svg>',
    route: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="6" cy="19" r="2"/><circle cx="18" cy="5" r="2"/><path d="M8 19h8a3 3 0 0 0 0-6H8a3 3 0 0 1 0-6h8"/></svg>',
    chat: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>'
  };

  const steps = [
    ['overview', 'Overview'], ['risk', 'Risk screening'], ['optimizer', 'Token optimizer'],
    ['cache', 'Semantic cache'], ['routing', 'Model routing'], ['audit', 'Audit log']
  ];
  const view = document.getElementById('view');
  const timeline = document.getElementById('timeline');
  const stepbar = document.getElementById('stepbar');
  let phase = 'idle';
  let result = null;
  // A step-by-step run (live-integration.js): {run_id, page, next_page, done, busy}. Each Next click
  // runs the nodes of one page. null for a result that arrived whole.
  let step = null;
  const stepPageNodes = {
    overview: ['classify_intent'], risk: ['screen_risk', 'handle_unsafe'], optimizer: ['optimize_prompt', 'verify_fidelity'],
    cache: ['cache_lookup'], routing: ['route_model', 'generate_response', 'cache_store'], audit: ['finalize_audit']
  };
  const stepping = () => Boolean(step) && !step.done;
  const pageRan = route => Boolean(result) && result.decision_log.some(e => stepPageNodes[route].includes(e.node));

  function escape(value) {
    return String(value ?? '').replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    })[c]);
  }

  const number = value => Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: 4 }) : 'N/A';
  const money = value => Number.isFinite(value) ? '$' + value.toFixed(6) : 'N/A';
  const reduction = (original, revised) => original > 0 && Number.isFinite(revised)
    ? (100 * (original - revised) / original).toFixed(1) + '%' : 'N/A';
  const entries = node => result.decision_log.filter(entry => entry.node === node);
  const latest = node => entries(node).at(-1);
  const failed = entry => ['error', 'error_fallback'].includes(entry?.decision);

  function stat(label, value, sub = '') {
    return `<div class="stat"><span class="stat-label">${escape(label)}</span>
      <span class="stat-val">${escape(value)}</span>
      ${sub ? `<span class="stat-sub">${escape(sub)}</span>` : ''}</div>`;
  }

  function panel(icon, title, content) {
    return `<section class="panel panel-fill"><div class="title">${ICON[icon]}<h2>${escape(title)}</h2></div>${content}</section>`;
  }

  function row(title, detail = '', status = '') {
    const tone = statusTone(status);
    return `<div class="row"><div class="row-main"><span class="row-title">${escape(title)}</span>
      ${detail ? `<span class="row-sub">${escape(detail)}</span>` : ''}</div>
      ${status ? `<span class="pill ${tone}">${escape(status)}</span>` : ''}</div>`;
  }

  const quote = value => `<p class="quote">${escape(value ?? 'N/A')}</p>`;
  const empty = message => `<p class="empty">${escape(message)}</p>`;
  const stats = (...cards) => `<section class="stats">${cards.join('')}</section>`;
  const rows = items => `<div class="rows">${items.join('')}</div>`;

  // Escape all model text before adding only fixed Markdown markup.
  function markdown(value) {
    const inline = text => escape(text)
      .replace(/\*\*([^*]+)\*\*|__([^_]+)__/g, (_, stars, underscores) =>
        '<strong>' + (stars ?? underscores) + '</strong>');
    const cells = line => line.trim().replace(/^\||\|$/g, '').split('|').map(cell => inline(cell.trim()));
    const lines = value.split(/\r?\n/);
    const blocks = [];
    for (let i = 0; i < lines.length;) {
      const line = lines[i++];
      if (!line.trim()) continue;
      const heading = /^ {0,3}(#{1,6})\s+(.+)$/.exec(line);
      const bullet = /^\s*[-+*]\s+(.+)$/;
      const numbered = /^\s*\d+[.)]\s+(.+)$/;
      if (heading) {
        const level = Math.min(heading[1].length + 2, 6);
        blocks.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      } else if (line.includes('|') && /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(lines[i] ?? '')) {
        const header = cells(line).map(cell => `<th scope="col">${cell}</th>`).join('');
        const rows = [];
        i++;
        while (lines[i]?.includes('|') && lines[i].trim()) {
          rows.push('<tr>' + cells(lines[i++]).map(cell => `<td>${cell}</td>`).join('') + '</tr>');
        }
        blocks.push(`<div class="answer-table"><table><thead><tr>${header}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`);
      } else if (bullet.test(line) || numbered.test(line)) {
        const ordered = numbered.test(line);
        const pattern = ordered ? numbered : bullet;
        const tag = ordered ? 'ol' : 'ul';
        const items = [`<li>${inline(pattern.exec(line)[1])}</li>`];
        while (pattern.test(lines[i] ?? '')) items.push(`<li>${inline(pattern.exec(lines[i++])[1])}</li>`);
        blocks.push(`<${tag}>${items.join('')}</${tag}>`);
      } else {
        blocks.push(`<p>${inline(line)}</p>`);
      }
    }
    return `<div class="model-answer">${blocks.join('')}</div>`;
  }

  function statusTone(status) {
    // Overridden: the user chose to continue past a failed fidelity check, so the step counts as completed
    // (filled in the timeline); its label still says it was overridden.
    if (['Completed', 'Live success', 'Local success', 'Cache hit', 'Passed', 'Overridden'].includes(status)) return 'st-in';
    if (['Failed', 'Blocked'].includes(status)) return 'st-low';
    if (['Simulated', 'Redirected', 'Needs review'].includes(status)) return 'st-high';
    return 'st-wait';
  }

  function nodeStatus(node) {
    const entry = latest(node);
    if (!entry) return stepping() ? 'Pending' : 'Skipped';
    if (entry.decision === 'skipped') return 'Skipped';
    if (node === 'verify_fidelity' && !failed(entry)) {
      if (awaitingReview()) return 'Needs review';
      if (overridden()) return 'Overridden';
    }
    if (failed(entry) || (node === 'verify_fidelity' && result.fidelity_passed === false)) return 'Failed';
    if (['screen_risk', 'screen_model_prompt'].includes(node)) {
      if (entry.decision === 'unsafe') return 'Blocked';
      if (entry.decision === 'redirect') return 'Redirected';
    }
    if (node === 'generate_response') {
      if (entry.decision !== 'ok') return 'Unknown';
      if (result.generation_error || !hasResponse()) return 'Failed';
      if (entry.metrics?.simulated === true) return 'Simulated';
      if (entry.metrics?.simulated === false) return result.response_source?.mode === 'local' ? 'Local success' : 'Live success';
      return 'Unknown';
    }
    return 'Completed';
  }

  // The fidelity check failed and the gateway paused for the user's choice (see fidelityReview).
  const awaitingReview = () => result.awaiting_fidelity_review === true && (!step || !step.done);
  const overridden = () => latest('verify_fidelity')?.metrics?.user_override === true;

  function hasResponse() {
    return typeof result.response === 'string' && Boolean(result.response.trim());
  }

  function outcomeStatus() {
    const audit = latest('finalize_audit');
    if (!audit || failed(audit)) return nodeStatus('finalize_audit');
    switch (audit.decision) {
      case 'answered': return nodeStatus('generate_response');
      case 'cached': return nodeStatus('cache_lookup') === 'Completed' && result.cache_hit && hasResponse()
        ? 'Cache hit' : 'Unknown';
      case 'blocked': return 'Blocked';
      case 'redirected': return 'Redirected';
      case 'failed': return 'Failed';
      case 'needs_review': return 'Needs review';
      default: return 'Unknown';
    }
  }

  function generationMode() {
    return outcomeStatus() === 'Cache hit' ? 'Skipped on cache hit' : nodeStatus('generate_response');
  }

  // ---------- fidelity checks: one colour per check (styles in live-integration.css) ----------
  const verdict = ok => ok === true ? 'Passed' : ok === false ? 'Failed' : 'N/A';

  // NLI entailment check (gateway/nodes/optimizer.py nli_check), summarised in one line.
  function nliSummary(c) {
    if (c.nli_enabled !== true) return null;
    if (c.nli_error) return `Not run: ${c.nli_error}`;
    if (!c.nli_pairs_checked) return c.structural_fidelity_ok === false
      ? 'Protected content changed before entailment could be established' : 'No changed lines to check';
    const failing = nliFailing(c);
    const flags = c.nli_flags ?? [];
    return `${number(c.nli_pairs_checked)} changed line${c.nli_pairs_checked === 1 ? '' : 's'} checked · `
      + (failing ? `${failing} fidelity issue${failing === 1 ? '' : 's'}` : 'no meaning changes')
      + (flags.length > failing ? ` · ${flags.length - failing} lost some detail (allowed)` : '');
  }
  const nliFailing = c => (c.nli_flags ?? []).filter(f => f.issue !== 'loses detail' || c.require_no_loss).length;

  const FIDELITY_CHECKS = [
    { color: 'sky', name: 'Meaning similarity', how: c => (c.similarity_backend === 'embedding'
      ? 'Turns both prompts into sentence embeddings and compares them (cosine similarity). '
      : 'Compares the content words of the two prompts, ignoring filler words (cosine similarity). ')
      + 'A score under the threshold means too much of the wording changed.' },
    { color: 'rose', name: 'Numbers and IDs kept', how: () =>
      'Every number, amount, date, section or policy ID (anything with a digit, like §4.2 or $1,500) must still be in the optimized prompt.' },
    { color: 'aqua', name: 'Question details kept', how: () =>
      'The numbers and IDs in the customer’s actual question must all survive, even when other context is trimmed.' },
    { color: 'lilac', name: 'Meaning kept, line by line (NLI)', how: c =>
      'The gateway checks for missing instructions and changed restrictions. An entailment model compares changed '
      + 'lines in both directions to catch contradictions and additions. '
      + (c.require_no_loss ? 'Lost details also fail fidelity.' : 'Lost details are flagged for inspection.') }
  ];

  // A bar from 0 to 1 with a tick at the threshold.
  function meter(value, threshold) {
    if (!Number.isFinite(value)) return '';
    const at = v => Math.max(0, Math.min(100, v * 100)).toFixed(1);
    return `<div class="fmeter" aria-hidden="true"><span style="width:${at(value)}%"></span>`
      + (Number.isFinite(threshold) ? `<i style="left:${at(threshold)}%"></i>` : '') + '</div>';
  }

  function checkCard(check, status, value, detail, bar = '') {
    return `<div class="fcheck fc-${check.color}${status === 'Failed' ? ' is-fail' : ''}">
      <div class="fcheck-head"><span class="fcheck-name">${escape(check.name)}</span>
        <span class="pill ${statusTone(status)}">${escape(status)}</span></div>
      <div class="fcheck-val">${escape(value)}</div>${bar}
      <div class="fcheck-sub">${escape(detail)}</div></div>`;
  }

  function fidelityCards(c) {
    const [similarity, entities, question, nli] = FIDELITY_CHECKS;
    const missing = list => list?.length ? 'missing: ' + list.join(', ') : '';
    const pct = v => Number.isFinite(v) ? number(Math.round(v * 1000) / 10) + '%' : 'N/A';
    const pairs = c.nli_pairs_checked ?? 0;
    const nliValue = c.nli_enabled !== true ? 'Off' : c.nli_error ? 'Not run'
      : pairs ? `${number(pairs)} checked` : c.structural_fidelity_ok === false ? 'Protected content changed' : 'No changes';
    return `<div class="fchecks">`
      + checkCard(similarity, verdict(c.similarity_ok), number(c.similarity),
        `needs at least ${number(c.min_similarity)} · ${c.similarity_backend ?? 'lexical'} comparison`,
        meter(c.similarity, c.min_similarity))
      + checkCard(entities, verdict(c.entity_recall_ok), pct(c.entity_recall),
        [Number.isFinite(c.min_entity_recall) ? `needs at least ${pct(c.min_entity_recall)}` : '', missing(c.missing_entities)]
          .filter(Boolean).join(' · ') || 'no numbers or IDs to keep',
        meter(c.entity_recall, c.min_entity_recall))
      + checkCard(question, verdict(c.question_ok), c.missing_question_entities?.length ? 'Missing' : 'All kept',
        missing(c.missing_question_entities) || 'every number and ID in the question is still there')
      + checkCard(nli, c.nli_enabled === true ? verdict(c.nli_ok) : 'Off', nliValue,
        nliSummary(c) ?? 'Turned off in config.yaml (optimizer.fidelity.nli)',
        pairs && !c.nli_error ? meter(Math.max(0, pairs - nliFailing(c)) / pairs) : '')
      + '</div>';
  }

  function nliFlags(c) {
    const flags = c.nli_flags ?? [];
    if (!flags.length) return '';
    return `<div class="fflags"><span class="fsection">Lines the NLI check flagged</span>` + flags.map(f => {
      const status = f.issue === 'loses detail' && !c.require_no_loss ? 'Allowed' : 'Failed';
      const scores = f.entailment == null ? '' : ` · entailment ${number(f.entailment)}, contradiction ${number(f.contradiction)}`;
      return `<div class="fflag${status === 'Failed' ? ' is-fail' : ''}"><div class="row-main">
        <span class="row-title">“${escape(f.optimized || 'Omitted')}”</span>
        <span class="row-sub">${escape(f.issue)}${f.original ? ` · was “${escape(f.original)}”` : ''}${scores}</span></div>
        <span class="pill ${statusTone(status)}">${status}</span></div>`;
    }).join('') + '</div>';
  }

  function fidelityHow(c) {
    return `<div class="fhow"><span class="fsection">How each check works</span><div class="fhow-grid">`
      + FIDELITY_CHECKS.map(check => `<p class="fhow-item fc-${check.color}">
        <span><b>${escape(check.name)}.</b> ${escape(check.how(c))}</span></p>`).join('')
      + `</div><p class="hint">All four must pass. If one fails, the optimizer retries in safe mode; if that also fails,
        you choose which prompt to send.</p></div>`;
  }

  // The overall verdict at the top of the Fidelity verification panel.
  function fidelityResult(d, entry) {
    const label = d.fidelity_passed === true ? 'Passed' : d.fidelity_passed !== false ? 'N/A'
      : overridden() ? 'Overridden' : awaitingReview() ? 'Needs review' : 'Failed';
    const text = {
      Passed: entry?.decision === 'user chose original prompt'
        ? 'Fidelity passed. You chose the original prompt.'
        : 'The optimized prompt passed fidelity verification.',
      Overridden: 'Failed · you chose to continue with the optimized prompt.',
      'Needs review': 'Failed · waiting for your choice.',
      Failed: entry?.decision === 'fail → user chose original prompt'
        ? 'Failed · you chose the original prompt.' : 'Failed · the original prompt is sent instead.'
    }[label] ?? 'Fidelity was not checked.';
    return `<div class="fresult ${statusTone(label)}"><span class="pill ${statusTone(label)}">${label}</span>
      <span class="fresult-text">${escape(text)}</span></div>`;
  }

  // Shown while the run is paused: which checks failed, both prompts, and the two choices.
  function fidelityReview() {
    const d = result;
    const c = d.fidelity_checks ?? {};
    const checks = fidelityCards(c) + nliFlags(c)
      + `<details class="fhow-details"><summary>How each check works</summary>${fidelityHow(c)}</details>`;
    const optimizedChoice = c.override_allowed === false
      ? `<p class="hint">${c.structural_fidelity_ok === false
        ? 'Use the original prompt to preserve the protected content.'
        : 'Use the original prompt because the rewrite could not be verified.'}</p>`
      : `<button type="button" class="btn btn-primary" data-fidelity-choice="optimized"${step?.busy ? ' disabled' : ''}>Continue with optimized prompt</button>`;
    return panel('shield', 'Fidelity check failed: choose which prompt to send',
      `<p class="hint">The optimized prompt did not pass every fidelity check, so the gateway paused before
        the cache and the model. Compare the two prompts and choose how to continue. Nothing has been sent yet.</p>`
      + checks
      + `<div class="cols">${panel('doc', `Original prompt · ${number(d.original_tokens)} tokens`, quote(d.original_prompt))}
        ${panel('compress', `Optimized prompt · ${number(d.optimized_tokens)} tokens`, quote(d.optimized_prompt))}</div>`
      + `<div class="actions">
          ${optimizedChoice}
          <button type="button" class="btn btn-ghost" data-fidelity-choice="original"${step?.busy ? ' disabled' : ''}>Use original prompt</button>
        </div>`);
  }

  function responsePanel() {
    if (awaitingReview()) return fidelityReview();
    const status = {
      blocked: 'Blocked', redirected: 'Redirected', cached: 'Cache hit'
    }[result.final_status] ?? nodeStatus('generate_response');
    const labels = {
      'Live success': 'Model response',
      'Local success': 'Model response',
      Simulated: 'Simulated response',
      'Cache hit': 'Cached response',
      Blocked: 'Blocked request',
      Redirected: 'Redirected request'
    };
    const title = labels[status] ?? 'Gateway response';
    if (result.final_status === 'failed') {
      const attempt = latest('generate_response');
      const route = latest('route_model');
      const explanation =
        (failed(attempt) ? attempt.reason : null)
          || (route?.decision === 'no_eligible_model' ? route.reason : null)
          || result.generation_error || 'The gateway returned no answer.';
      return panel('chat', 'Generation failed', (hasResponse() ? quote(result.response) : '') + quote(explanation));
    }
    const source = result.response_source;
    const provenance = source?.provider
      ? `<p class="hint">${escape(source.mode === 'local' ? 'Local' : 'Hosted')} · ${escape(source.provider)} · ${escape(source.model)}</p>` : '';
    const finish = latest('generate_response')?.metrics?.finish_reason;
    const truncation = ['MAX_TOKENS', 'length'].includes(finish)
      ? '<p class="hint">The model reached its output token limit.</p>' : '';
    const note = status === 'Simulated' ? '<p class="hint">Simulation placeholder. No provider call was made.</p>'
      : status === 'Cache hit' ? '<p class="hint">Returned from the cache. Generation was skipped.</p>' : '';
    return panel('chat', title, note + provenance + truncation
      + (hasResponse() && source?.provider ? markdown(result.response)
        : quote(hasResponse() ? result.response : 'The gateway returned no response text.')));
  }

  function overview() {
    const d = result;
    const stages = [
      ['Intent classification', 'classify_intent'], ['Risk screening', latest('screen_model_prompt') ? 'screen_model_prompt' : 'screen_risk'],
      ['Token optimization', 'optimize_prompt'], ['Fidelity verification', 'verify_fidelity'],
      ['Cache lookup', 'cache_lookup'], ['Model routing', 'route_model'],
      ['Generation', 'generate_response'], ['Audit', 'finalize_audit']
    ];
    const progress = `<div class="cols">${panel('chat', 'Submitted prompt', quote(d.original_prompt)
      + rows([row('Intent', d.intent ? `${d.intent} · confidence ${number(d.intent_confidence)}` : 'N/A')]))}
      ${panel('route', 'Stage status', rows(stages.map(([label, node]) => row(label, '', nodeStatus(node)))))}</div>`;
    if (stepping()) return (awaitingReview() ? fidelityReview() : '') + progress;
    const price = latest('route_model')?.metrics?.input_price_per_million;
    const completion = ['Live success', 'Local success'].includes(generationMode()) ? latest('generate_response') : null;
    const usage = completion?.metrics;
    const savings = generationMode() === 'Live success' && d.response_source?.mode !== 'local' && Number.isFinite(price)
      && Number.isFinite(d.original_tokens) && Number.isFinite(d.model_input_tokens)
      ? (d.original_tokens - d.model_input_tokens) * price / 1_000_000 : null;
    return responsePanel() + stats(
      stat('Final status', d.final_status, generationMode()),
      stat('Original tokens', number(d.original_tokens)),
      stat('Optimized tokens', number(d.optimized_tokens)),
      stat('Prepared prompt tokens', number(d.model_input_tokens)),
      stat('Prepared prompt reduction', reduction(d.original_tokens, d.model_input_tokens)),
      stat('Estimated input savings', money(savings), 'Based on gateway counts and the configured input rate'),
      ...(usage ? [
        stat('Provider prompt tokens', number(usage.prompt_tokens)),
        stat('Provider completion tokens', number(usage.completion_tokens)),
        stat('Provider total tokens', number(usage.total_tokens)),
        stat('Generation latency', Number.isFinite(completion.duration_ms) ? number(completion.duration_ms) + ' ms' : 'N/A'),
        stat('Provider attempts', number(usage.provider_attempts))
      ] : [])
    ) + progress;
  }

  function risk() {
    const d = result;
    const original = latest('screen_risk');
    const prepared = latest('screen_model_prompt');
    const entry = prepared ?? original;
    const decision = { safe: 'Safe', unsafe: 'Blocked', redirect: 'Redirected' }[d.risk_label] ?? 'N/A';
    const categories = d.risk_categories;
    return stats(stat('Screening decision', decision), stat('Risk score', number(d.risk_score)),
      stat('Screening latency', Number.isFinite(entry?.duration_ms) ? `${number(entry.duration_ms)} ms` : 'N/A'))
      + panel('shield', 'Screening results', rows([
        row('Risk classification', d.risk_label ?? 'N/A'),
        ...(prepared ? [row('Original prompt', original?.decision ?? 'N/A'),
          row('Prepared prompt', prepared.decision, nodeStatus('screen_model_prompt'))] : []),
        row('Detected categories', categories?.length ? categories.join(', ') : (failed(entry) ? 'N/A' : 'None reported')),
        row('Decision explanation', entry?.reason ?? 'N/A')
      ]))
      + (d.risk_label !== 'safe' ? responsePanel() : '');
  }

  function optimizer() {
    const d = result;
    if (!latest('optimize_prompt')) return empty('Optimization was skipped for this execution.');
    const fidelity = latest('verify_fidelity');
    const review = awaitingReview() ? fidelityReview() : '';
    const techniques = (d.techniques_applied ?? []).filter(t => t.changes?.length || t.tokens_before !== t.tokens_after);
    const techniqueRows = techniques.map(t => row(t.name ?? t.id, `${number(t.tokens_before)} → ${number(t.tokens_after)} tokens`));
    return review + stats(stat('Original tokens', number(d.original_tokens)), stat('Optimized tokens', number(d.optimized_tokens)),
      stat('Optimization reduction', reduction(d.original_tokens, d.optimized_tokens)),
      stat('Prepared prompt tokens', number(d.model_input_tokens)))
      + `<div class="cols">${panel('doc', 'Original prompt', quote(d.original_prompt))}
        ${panel('compress', 'Optimized prompt', quote(d.optimized_prompt))}</div>`
      + panel('shield', 'Fidelity verification', fidelityResult(d, fidelity)
        // While paused, the review panel above already shows the checks.
        + (d.fidelity_checks && !awaitingReview() ? fidelityCards(d.fidelity_checks) + nliFlags(d.fidelity_checks) : '')
        + rows([row('Decision explanation', fidelity?.reason ?? 'N/A'),
          row('Optimization attempts', number(d.optimization_attempts))])
        + fidelityHow(d.fidelity_checks ?? {}))
      + (d.prompt_for_model && d.prompt_for_model !== d.optimized_prompt
        ? panel('doc', 'Prepared prompt after fidelity verification', quote(d.prompt_for_model)) : '')
      + panel('compress', 'Applied techniques', techniqueRows.length ? rows(techniqueRows) : quote('No changes reported.'));
  }

  function cache() {
    const lookup = latest('cache_lookup');
    if (!lookup && awaitingReview()) return empty('Waiting for your choice on the fidelity check (Token optimizer page).');
    if (!lookup) return empty('Cache lookup was skipped for this execution.');
    const d = result;
    const status = failed(lookup) ? 'Unavailable' : lookup.decision === 'skipped' ? 'Skipped' : d.cache_hit === true ? 'Hit' : d.cache_hit === false ? 'Miss' : 'N/A';
    const cards = [stat('Cache status', status)];
    if (Number.isFinite(d.cache_similarity)) cards.push(stat('Similarity', number(d.cache_similarity)));
    if (Number.isFinite(lookup.metrics?.min_similarity)) {
      cards.push(stat('Configured threshold', number(lookup.metrics.min_similarity)));
    }
    return stats(...cards)
      + panel('db', 'Cache lookup', rows([
        row('Backend', lookup.metrics?.backend ?? 'N/A'),
        row('Lookup explanation', lookup.reason ?? 'N/A'),
        row('Generation', d.cache_hit ? 'Skipped. The gateway reused the cached response.' : generationMode())
      ]));
  }

  function auditRows(events) {
    return rows(events.map(e => `<div class="row"><div class="row-main">
      <span class="row-title">${escape(e.node)} · ${escape(e.decision)}</span>
      <span class="row-sub">${escape(e.reason)}</span>
      ${e.metrics && Object.keys(e.metrics).length ? `<details class="audit-metrics"><summary>Metrics</summary><pre>${escape(JSON.stringify(e.metrics, null, 2))}</pre></details>` : ''}
      </div><span class="mono-sm">${Number.isFinite(e.duration_ms) ? number(e.duration_ms) + ' ms' : 'N/A'}</span></div>`));
  }

  function routing() {
    const d = result;
    const route = latest('route_model');
    if (!route) return responsePanel()
      + empty(d.cache_hit ? 'Routing and generation were skipped on a cache hit.'
        : awaitingReview() ? 'Waiting for your choice on the fidelity check.' : 'Routing was skipped for this execution.');
    const attempts = d.decision_log.filter(e => ['route_model', 'generate_response'].includes(e.node));
    const generated = ['Live success', 'Local success'].includes(generationMode()) ? latest('generate_response')?.metrics : null;
    const price = route.metrics?.input_price_per_million;
    const cost = generated ? d.total_cost : Number.isFinite(price) ? d.cost_estimate : null;
    return responsePanel() + stats(stat('Selected model', route.metrics?.selected_model ?? (d.model_id || 'N/A')), stat('Model tier', d.model_tier ?? 'N/A'),
      stat(d.response_source?.mode === 'local' ? 'Hosted API charge' : 'Estimated input cost',
        money(d.model_id ? cost : null)), stat('Generation', generationMode()),
      ...(generated?.provider_model ? [stat('Responding model', generated.provider_model, generated.provider)] : []))
      + panel('route', 'Routing rationale', quote(route.reason)
        + (d.failed_models?.length ? rows([row('Fallback', d.failed_models.map(id => {
          const failure = attempts.find(attempt => attempt.node === 'route_model' && attempt.decision === id);
          return failure?.metrics?.selected_model ?? id;
        }).join(', ') + ' failed')]) : '')
        + (route.metrics?.eligible_models ? rows([
          row('Required demo tier', route.metrics.minimum_tier),
          row('Eligible models', route.metrics.eligible_models.join(', ') || 'None'),
          ...Object.entries(route.metrics.excluded_models ?? {}).map(([model, why]) => row(model, why, 'Excluded'))
        ]) : ''))
      + panel('term', 'Routing and generation attempts', auditRows(attempts));
  }

  function audit() {
    const d = result;
    return stats(stat('Final status', d.final_status), stat('Latency', Number.isFinite(d.latency_ms) ? number(d.latency_ms) + ' ms' : 'N/A'),
      stat('Audit events', number(d.decision_log.length)))
      + panel('term', 'Decision log', auditRows(d.decision_log)
        + `<details class="audit-metrics"><summary>Full execution JSON</summary><pre>${escape(JSON.stringify(d, null, 2))}</pre></details>`)
      + (d.errors?.length ? panel('term', 'Execution errors', rows(d.errors.map(e => row(e.node, e.error, 'Failed')))) : '')
      + responsePanel();
  }

  const views = { overview, risk, optimizer, cache, routing, audit };
  const pageNodes = { risk: 'screen_risk', optimizer: 'optimize_prompt', cache: 'cache_lookup', routing: 'route_model', audit: 'finalize_audit' };

  function pageStatus(route) {
    if (route === 'overview') return stepping() ? nodeStatus('classify_intent') : outcomeStatus();
    if (route === 'risk' && latest('screen_model_prompt')) return nodeStatus('screen_model_prompt');
    if (stepping() && !pageRan(route) && !(awaitingReview() && ['cache', 'routing'].includes(route))) return 'Pending';
    if (awaitingReview() && ['cache', 'routing'].includes(route)) return 'Waiting';
    const status = nodeStatus(pageNodes[route]);
    if (route === 'optimizer' && status === 'Completed') return nodeStatus('verify_fidelity');
    if (route === 'routing' && status === 'Completed') return nodeStatus('generate_response');
    return status;
  }

  function currentStep() {
    return Math.max(0, steps.findIndex(([id]) => '#' + id === location.hash));
  }

  function render() {
    const current = currentStep();
    const [id, title] = steps[current];
    const heading = `<header class="head"><div class="head-text">
      <div class="crumbs"><span>Pipeline</span>${ICON.chev}<span>${escape(result?.query_id ?? 'Gateway')}</span></div>
      <h1>${title}</h1></div>
      ${id === 'audit' && result && navigator.clipboard ? `<button type="button" id="copy-log" class="btn btn-ghost">${ICON.copy}Copy log</button>` : ''}
      </header>`;
    const message = {
      idle: 'Enter a prompt above, then click Next to run the gateway step by step, or Run whole gateway (top right) to run it all at once.',
      running: 'Waiting for the gateway to finish.',
      failed: 'The request failed before a gateway result could be displayed.'
    }[phase];
    const notRun = result && stepping() && !pageRan(id) && !(awaitingReview() && ['cache', 'routing'].includes(id));
    // stage-scope sets this page's accent colour (live-integration.css); display: contents keeps the layout.
    view.innerHTML = `<div class="stage-scope" data-stage="${id}">` + heading + (!result ? empty(message)
      : notRun ? empty('This step has not run yet. Click “Run next” below to run the gateway up to here.')
        : views[id]()) + '</div>';
    document.title = title + ' · Prompt Gateway';

    timeline.innerHTML = steps.map(([route, label], i) => {
      const status = result ? pageStatus(route) : '';
      const tone = statusTone(status);
      const checked = tone === 'st-in';
      return `<li class="${i === current ? 'cur ' : ''}${checked ? 'done' : ''} ${tone}">
        <a class="tl-node" href="#${route}" ${i === current ? 'aria-current="step"' : ''}>
          <span class="tl-dot">${checked ? ICON.tick : i + 1}</span>
          <span class="tl-label">${label}</span>${status ? `<span class="tl-status">${status}</span>` : ''}
        </a></li>`;
    }).join('');
    const previous = steps[current - 1], next = steps[current + 1];
    let forward = next ? `<a class="btn btn-primary" href="#${next[0]}">Next: ${next[1]} ${ICON.arrow}</a>`
      : '<a class="btn btn-primary" href="#overview">Back to overview</a>';
    // On the Overview, Next starts a step-by-step run (live-integration.js decides whether a new run is needed).
    if (id === 'overview' && !stepping()) {
      forward = phase === 'running' ? '<button type="button" class="btn btn-primary" disabled>Running…</button>'
        : `<button type="button" class="btn btn-primary" data-act="start">Next: ${next[1]} ${ICON.arrow}</button>`;
    }
    // While a step-by-step run is unfinished, Next on the latest page runs the gateway's next part.
    if (stepping() && current >= steps.findIndex(([route]) => route === step.page)) {
      const label = steps.find(([route]) => route === step.next_page)?.[1] ?? 'next step';
      forward = awaitingReview() ? '<span class="stepbar-pos">Choose a prompt above to continue</span>'
        : step.busy ? '<button type="button" class="btn btn-primary" disabled>Running…</button>'
          : `<button type="button" class="btn btn-primary" data-act="run-next">Run next: ${escape(label)} ${ICON.arrow}</button>`;
    }
    stepbar.innerHTML = `<div class="stepbar-in"><span class="stepbar-pos">Step ${current + 1} of ${steps.length} · ${title}</span>
      <div class="stepbar-btns">${previous ? `<a class="btn btn-ghost" href="#${previous[0]}">Back</a>` : ''}
      ${forward}</div></div>`;
  }

  view.addEventListener('click', async event => {
    const choice = event.target.closest('[data-fidelity-choice]');
    if (choice && result && awaitingReview() && !step?.busy) {
      view.querySelectorAll('[data-fidelity-choice]').forEach(button => { button.disabled = true; });
      window.dispatchEvent(new CustomEvent('gateway-fidelity-choice', { detail: { choice: choice.dataset.fidelityChoice } }));
      return;
    }
    if (!event.target.closest('#copy-log') || !result) return;
    const toast = document.getElementById('toast');
    try {
      await navigator.clipboard.writeText(JSON.stringify(result.decision_log, null, 2));
      toast.textContent = 'Audit log copied';
    } catch {
      toast.textContent = 'Could not copy the audit log';
    }
    toast.classList.add('show');
    setTimeout(() => toast.classList.remove('show'), 1800);
  });

  stepbar.addEventListener('click', event => {
    if (event.target.closest('[data-act="start"]') && !stepping()) {
      window.dispatchEvent(new CustomEvent('gateway-start'));
      return;
    }
    if (!event.target.closest('[data-act="run-next"]') || !stepping() || step.busy) return;
    window.dispatchEvent(new CustomEvent('gateway-next'));
  });

  window.addEventListener('gateway-run', event => {
    const detail = event.detail;
    if (detail.phase === 'step-running' || detail.phase === 'step-failed') {
      // Keep the current result on screen while the next part runs (or after it failed).
      result = detail.result ?? result;
      if (step) step = { ...step, busy: detail.phase === 'step-running' };
      render();
      return;
    }
    ({ phase, result } = detail);
    step = detail.step ? { ...detail.step, busy: false } : null;
    // Show the page whose part of the gateway just ran.
    if (step?.page && location.hash !== '#' + step.page) location.hash = step.page;
    render();
  });
  window.addEventListener('hashchange', () => {
    render();
    view.scrollIntoView({ block: 'start' });
  });
  render();
})();
