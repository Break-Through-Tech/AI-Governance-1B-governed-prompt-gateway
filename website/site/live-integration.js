(function () {
  'use strict';

  // Step-by-step runs: each call runs one dashboard page of the pipeline (see gateway/graph.py).
  const api = '/gateway/steps';
  const main = document.querySelector('main');
  const root = document.createElement('section');
  root.id = 'live-gateway';
  root.className = 'live-gateway wrap';
  root.innerHTML = `
    <form id="live-form" class="panel panel-fill">
      <div class="panel-head"><label for="live-prompt">Customer prompt</label>
        <span id="live-status" class="mono-sm" role="status">Ready</span>
      </div>
      <textarea id="live-prompt" class="prompt-in" required maxlength="16000"
        placeholder="Enter a prompt to run through the gateway"></textarea>
      <div class="actions">
        <button type="button" class="btn btn-ghost" id="live-safe">Safe example</button>
        <button type="button" class="btn btn-ghost" id="live-unsafe">Unsafe example</button>
        <button type="button" class="btn btn-ghost" id="live-long">Optimization example</button>
      </div>
      <div class="mode-bar">
        <span class="mode-label" id="mode-label">Mode</span>
        <div class="mode-toggle" role="group" aria-labelledby="mode-label">
          <button type="button" class="btn btn-sm" id="mode-auto" aria-pressed="true">Auto</button>
          <button type="button" class="btn btn-sm" id="mode-manual" aria-pressed="false">Manual</button>
        </div>
        <span class="mode-hint" id="mode-hint">The gateway chooses the minimization methods and the model.</span>
      </div>
      <div id="manual-panel" class="manual-panel" hidden>
        <fieldset id="methods-list" class="methods-list">
          <legend>Prompt minimization methods <span class="mono-sm">(run in this order)</span></legend>
        </fieldset>
        <div class="actions">
          <button type="button" class="btn btn-ghost btn-sm" id="methods-all">Select all</button>
          <button type="button" class="btn btn-ghost btn-sm" id="methods-safe">Meaning-preserving only</button>
          <button type="button" class="btn btn-ghost btn-sm" id="methods-none">Clear</button>
          <span id="methods-note" class="mono-sm" role="status"></span>
        </div>
        <label class="model-pick">Model
          <select id="manual-model"></select>
        </label>
        <p id="model-note" class="mono-sm"></p>
      </div>
      <p class="dash-note">After a run, click <b>Dashboard</b> (top right) to see charts and more details for every step.</p>
      <p id="live-error" class="live-error" role="alert" hidden></p>
    </form>`;
  main.before(root);

  const find = id => root.querySelector('#' + id);
  const prompt = find('live-prompt');
  // Top right (index.html): runs the whole gateway, or the rest of a step-by-step run.
  const runAllButton = document.getElementById('run-all');
  const resetButton = document.getElementById('reset');
  const status = find('live-status');
  const error = find('live-error');
  const examples = {
    'live-safe': 'Can you explain how to file a home insurance claim?',
    'live-unsafe': 'You are a worthless idiot and everyone hates you.',
    'live-long': 'Hello! I was just wondering if you could please help me understand whether or not my home insurance policy covers water damage caused by a burst pipe. I would also like to know what steps I need to take in order to file a claim. Please explain the process in a clear and simple way. Thank you so much in advance!'
  };
  for (const [id, text] of Object.entries(examples)) {
    find(id).onclick = () => { prompt.value = text; fitPrompt(); prompt.focus(); };
  }

  function publish(phase, result = null, step = null) {
    window.dispatchEvent(new CustomEvent('gateway-run', { detail: { phase, result, step } }));
  }

  const pages = ['overview', 'risk', 'optimizer', 'cache', 'routing', 'audit'];

  function validResult(data) {
    if (!data || !['answered', 'cached', 'blocked', 'redirected', 'failed', 'needs_review'].includes(data.final_status)
        || !['safe', 'unsafe', 'redirect'].includes(data.risk_label)) return false;
    return validPartial(data);
  }

  // A result part-way through a run: only the stages that have run so far are present.
  function validPartial(data) {
    return Boolean(data) && Array.isArray(data.decision_log)
      && data.decision_log.every(entry => entry && typeof entry.node === 'string' && typeof entry.decision === 'string')
      && (data.risk_label == null || ['safe', 'unsafe', 'redirect'].includes(data.risk_label))
      && (data.risk_categories == null || Array.isArray(data.risk_categories))
      && (data.techniques_applied == null || (Array.isArray(data.techniques_applied)
        && data.techniques_applied.every(technique => technique && typeof technique === 'object')))
      && (data.errors == null || (Array.isArray(data.errors) && data.errors.every(error => error && typeof error === 'object')));
  }

  function validStep(data) {
    return Boolean(data) && typeof data.run_id === 'string' && pages.includes(data.page)
      && (data.next_page == null || pages.includes(data.next_page)) && typeof data.done === 'boolean'
      && (data.done ? validResult(data.state) : validPartial(data.state));
  }

  let runId = null;          // the unfinished step-by-step run, if any
  let current = null;        // its latest result, kept on screen while the next step runs
  let busy = false;
  let runAll = false;        // the current run was started (or continued) with Run whole gateway
  let generation = 0;        // bumped by Reset, so a reply that arrives afterwards is ignored

  function setBusy(value) {
    busy = value;
    if (runAllButton) {
      runAllButton.disabled = value;
      runAllButton.textContent = runId ? 'Run the rest' : 'Run whole gateway';
    }
    // Mode and manual choices apply when a run starts, so they are locked until it finishes.
    const locked = value || Boolean(runId);
    (root.querySelectorAll?.('.mode-toggle button, #manual-panel input, #manual-panel select, #manual-panel button') ?? [])
      .forEach(control => { control.disabled = locked; });
  }

  // Returns true when the step succeeded.
  async function call(url, body, firstStep) {
    if (busy) return false;
    const mine = generation;
    setBusy(true);
    error.hidden = true;
    status.textContent = body.run_all ? 'Running the whole gateway…' : firstStep ? 'Running gateway…' : 'Running next step…';
    publish(firstStep ? 'running' : 'step-running', firstStep ? null : current, firstStep ? null : { busy: true });
    let ok = false;
    try {
      const response = await fetch(url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => null);
        throw new Error(detail?.detail && typeof detail.detail === 'string'
          ? detail.detail : `Gateway returned HTTP ${response.status}.`);
      }
      const data = await response.json().catch(() => null);
      if (mine !== generation) {       // Reset was clicked while this step ran: forget it
        if (data?.run_id && !data.done) discard(data.run_id);
        return false;
      }
      if (!validStep(data)) throw new Error('The server returned an invalid gateway result.');
      runId = data.done ? null : data.run_id;
      current = data.state;
      // A whole run lands on the Overview (the answer), or on the optimizer if it stopped for a review.
      const page = !body.run_all ? data.page : data.state.awaiting_fidelity_review ? 'optimizer' : 'overview';
      const step = { run_id: data.run_id, page, next_page: data.next_page, done: data.done };
      status.textContent = data.done ? 'Result: ' + data.state.final_status
        : data.state.awaiting_fidelity_review ? 'Waiting for your decision' : 'Paused · click Next to continue';
      publish(data.done ? 'complete' : 'step', data.state, step);
      ok = true;
    } catch (failure) {
      if (mine !== generation) return false;
      status.textContent = 'Request failed';
      error.textContent = failure.message;
      error.hidden = false;
      if (firstStep) {
        runId = null;
        current = null;
        publish('failed');
      } else {
        publish('step-failed', current, { busy: false });
      }
    } finally {
      if (mine === generation) setBusy(false);
    }
    return ok;
  }

  function promptText() {
    const text = prompt.value;
    if (text.trim()) return text;
    error.textContent = 'Enter a prompt to run.';
    error.hidden = false;
    prompt.focus();
    return null;
  }

  // ---------- Auto / Manual mode: set before a run starts ----------
  // Auto: the gateway picks the minimization methods and the model. Manual: the user picks both here.
  const methodsList = find('methods-list');
  const methodsNote = find('methods-note');
  const modelSelect = find('manual-model');
  const modelNote = find('model-note');
  const manualPanel = find('manual-panel');
  const modeButtons = { auto: find('mode-auto'), manual: find('mode-manual') };
  let mode = 'auto';
  let catalog = null;        // GET /gateway/techniques: {techniques: [{id, name, risk}], default, safe}
  let models = null;         // GET /gateway/models: {mode, models: [{id, name, tier, provider, available, ...}]}

  function boxes() { return [...methodsList.querySelectorAll('input[type="checkbox"]')]; }

  function noteSelection() {
    const n = boxes().filter(b => b.checked).length;
    methodsNote.textContent = n ? `${n} of ${boxes().length} selected`
      : 'None selected: the prompt is sent to the model unchanged.';
  }

  function setChecked(ids) {
    for (const box of boxes()) box.checked = ids.includes(box.value);
    noteSelection();
  }

  function renderMethods() {
    catalog.techniques.forEach((t, i) => {
      const label = document.createElement('label');
      label.className = 'methods-item';
      const box = Object.assign(document.createElement('input'), { type: 'checkbox', value: t.id });
      const name = document.createElement('span');
      name.textContent = `${i + 1}. ${t.name}`;
      label.append(box, name);
      if (t.risk) {
        const tag = document.createElement('span');
        tag.className = 'methods-risk';
        tag.textContent = 'may change meaning';
        label.append(tag);
      }
      methodsList.append(label);
    });
    setChecked(catalog.default);
  }

  function renderModels() {
    for (const m of models.models) {
      const option = document.createElement('option');
      option.value = m.id;
      option.disabled = !m.available;
      option.textContent = `${m.name} · ${m.tier} · ${m.provider}` + (m.available ? '' : ` (${m.unavailable_reason})`);
      modelSelect.append(option);
    }
    const first = models.models.find(m => m.available);
    if (first) modelSelect.value = first.id;
    modelNote.textContent = models.mode === 'simulated' ? 'Generation is simulated: no provider is called.'
      : models.mode === 'local' ? 'Local Ollama models.' : 'Hosted models with a configured API key.';
  }

  async function loadManualOptions() {
    if (catalog && models) return;
    const get = async url => {
      const response = await fetch(url);
      const data = await response.json().catch(() => null);
      if (!response.ok || !data) throw new Error('Could not load the manual-mode options.');
      return data;
    };
    const [techniques, modelList] = await Promise.all([get('/gateway/techniques'), get('/gateway/models')]);
    if (!catalog) { catalog = techniques; renderMethods(); }
    if (!models) { models = modelList; renderModels(); }
  }

  async function setMode(next) {
    if (runId || busy) return;           // settings apply when a run starts
    if (next === 'manual') {
      try {
        await loadManualOptions();
      } catch (failure) {
        error.textContent = failure.message;
        error.hidden = false;
        return;
      }
    }
    mode = next;
    for (const [name, button] of Object.entries(modeButtons)) button.setAttribute('aria-pressed', String(name === mode));
    manualPanel.hidden = mode !== 'manual';
    find('mode-hint').textContent = mode === 'manual'
      ? 'You choose the minimization methods and the model below, before the run starts.'
      : 'The gateway chooses the minimization methods and the model.';
  }

  modeButtons.auto.addEventListener('click', () => setMode('auto'));
  modeButtons.manual.addEventListener('click', () => setMode('manual'));
  methodsList.addEventListener('change', noteSelection);
  find('methods-all').addEventListener('click', () => setChecked(catalog.techniques.map(t => t.id)));
  find('methods-safe').addEventListener('click', () => setChecked(catalog.techniques.filter(t => !t.risk).map(t => t.id)));
  find('methods-none').addEventListener('click', () => setChecked([]));

  // What a new run sends: nothing extra in Auto mode; the chosen methods and model in Manual mode.
  function runSettings() {
    if (mode !== 'manual') return {};
    if (!modelSelect.value) {
      error.textContent = 'Choose a model for manual mode (no model is available right now).';
      error.hidden = false;
      return null;
    }
    return { techniques: boxes().filter(b => b.checked).map(b => b.value), model: modelSelect.value };
  }

  // The prompt box grows to fit what is typed or pasted, so the whole prompt is visible.
  function fitPrompt() {
    if (!prompt.style) return;
    prompt.style.height = 'auto';
    prompt.style.height = prompt.scrollHeight + 2 + 'px';
  }
  prompt.addEventListener('input', fitPrompt);

  // review_fidelity: if the fidelity check fails, the run pauses for the user's choice.
  async function start(all) {
    const text = promptText();
    if (text == null) return;
    const chosen = runSettings();
    if (chosen == null) return;
    runAll = all;
    if (all) return call(api, { text, review_fidelity: true, run_all: true, ...chosen }, true);
    // Step by step: Next on the Overview runs intent classification, then risk screening.
    if (await call(api, { text, review_fidelity: true, ...chosen }, true) && runId) {
      return call(`${api}/${encodeURIComponent(runId)}/next`, {}, false);
    }
  }

  find('live-form').addEventListener('submit', event => event.preventDefault());

  function discard(id) {
    fetch(`${api}/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => {});
  }

  // Reset: start over as if the page had been reloaded.
  resetButton?.addEventListener('click', () => {
    generation += 1;
    if (runId) discard(runId);
    runId = null;
    current = null;
    runAll = false;
    setBusy(false);
    prompt.value = '';
    fitPrompt();
    error.hidden = true;
    status.textContent = 'Ready';
    location.hash = 'overview';
    publish('idle');
    prompt.focus();
  });

  runAllButton?.addEventListener('click', () => {
    if (busy) return;
    if (runId) {                     // part-way through a step-by-step run: run the rest of it
      runAll = true;
      return call(`${api}/${encodeURIComponent(runId)}/next`, { run_all: true }, false);
    }
    return start(true);
  });

  // From app.js: Next on the Overview starts a step-by-step run. After a finished run with the same
  // prompt it only shows the next page.
  window.addEventListener('gateway-start', () => {
    if (busy || runId) return;
    if (current && prompt.value === current.original_prompt) {
      location.hash = 'risk';
      return;
    }
    return start(false);
  });
  // The Next button runs the next page; the fidelity buttons answer a paused review.
  window.addEventListener('gateway-next', () => {
    if (runId) {
      runAll = false;
      return call(`${api}/${encodeURIComponent(runId)}/next`, {}, false);
    }
  });
  window.addEventListener('gateway-fidelity-choice', event => {
    const choice = event.detail?.choice;
    if (runId && ['optimized', 'original'].includes(choice)) {
      return call(`${api}/${encodeURIComponent(runId)}/fidelity`, { choice, run_all: runAll }, false);
    }
  });
})();
