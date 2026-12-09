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
    find(id).onclick = () => { prompt.value = text; prompt.focus(); };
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
      && (data.done ? validResult(data.state) && data.state.final_status !== 'needs_review'
        && !data.state.awaiting_fidelity_review : validPartial(data.state));
  }

  let runId = null;          // the unfinished step-by-step run, if any
  let current = null;        // its latest result, kept on screen while the next step runs
  let busy = false;
  let runAll = false;        // the current run was started (or continued) with Run whole gateway
  let generation = 0;        // bumped by Reset, so a reply that arrives afterwards is ignored

  function setBusy(value) {
    busy = value;
    if (runAllButton) {
      runAllButton.disabled = value || current?.awaiting_fidelity_review === true;
      runAllButton.textContent = runId ? 'Run the rest' : 'Run whole gateway';
    }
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
        const failure = new Error(detail?.detail && typeof detail.detail === 'string'
          ? detail.detail : `Gateway returned HTTP ${response.status}.`);
        failure.status = response.status;
        throw failure;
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
      if (firstStep || failure.status === 404) {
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

  // review_fidelity: if the fidelity check fails, the run pauses for the user's choice.
  async function start(all) {
    const text = promptText();
    if (text == null) return;
    runAll = all;
    if (all) return call(api, { text, review_fidelity: true, run_all: true }, true);
    // Step by step: Next on the Overview runs intent classification, then risk screening.
    if (await call(api, { text, review_fidelity: true }, true) && runId) {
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
    error.hidden = true;
    status.textContent = 'Ready';
    location.hash = 'overview';
    publish('idle');
    prompt.focus();
  });

  runAllButton?.addEventListener('click', () => {
    if (busy || current?.awaiting_fidelity_review) return;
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
    if (runId && !current?.awaiting_fidelity_review) {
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
