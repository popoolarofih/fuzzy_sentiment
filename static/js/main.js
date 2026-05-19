/* main.js – Fuzzy Sentiment Analysis Frontend */

const textarea   = document.getElementById('inputText');
const charCount  = document.getElementById('charCount');
const errorMsg   = document.getElementById('errorMsg');
const analyzeBtn = document.getElementById('analyzeBtn');
const btnText    = document.getElementById('btnText');
const btnSpinner = document.getElementById('btnSpinner');
const resultsSection = document.getElementById('resultsSection');

// ── Character counter ──────────────────────────────────────────────────────
textarea.addEventListener('input', () => {
  const len = textarea.value.length;
  charCount.textContent = `${len} / 5000`;
  charCount.style.color = len > 4500 ? '#C0392B' : '#6B7280';
});

// ── Example text ──────────────────────────────────────────────────────────
const EXAMPLES = [
  "This film is an absolute masterpiece. The direction is phenomenal, the acting is superb, and the storyline is incredibly moving. I was completely captivated from start to finish. Highly recommended to everyone!",
  "What a terrible waste of time. The acting was awful, the plot made no sense, and the special effects were dreadful. I have never been so bored watching a movie. Completely unwatchable garbage.",
  "The movie was fairly good overall, though it was somewhat slow in the middle. The performances were decent enough but not particularly outstanding. Worth watching if you have nothing else to do.",
  "Not really what I expected. It wasn't terrible but it wasn't great either. Some scenes were quite interesting but the ending was not very satisfying at all.",
  "I absolutely loved this film! It's heartwarming, funny, and brilliantly crafted. The cast delivers outstanding performances and the soundtrack is fantastic. An unforgettable cinematic experience.",
];

let exIdx = 0;
function loadExample() {
  textarea.value = EXAMPLES[exIdx % EXAMPLES.length];
  exIdx++;
  textarea.dispatchEvent(new Event('input'));
}

// ── Main analysis ──────────────────────────────────────────────────────────
async function runAnalysis() {
  const text = textarea.value.trim();

  // Validation
  hideError();
  if (!text) { showError('Please enter some text before analyzing.'); return; }
  if (text.length > 5000) { showError('Text exceeds 5000 characters.'); return; }

  // Loading state
  setLoading(true);
  resultsSection.classList.add('hidden');

  try {
    const resp = await fetch('/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await resp.json();

    if (!resp.ok) { showError(data.error || 'Server error.'); return; }

    renderResults(data);
    resultsSection.classList.remove('hidden');
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

  } catch (err) {
    showError('Network error. Make sure the Flask server is running.');
  } finally {
    setLoading(false);
  }
}

// ── Render all results ─────────────────────────────────────────────────────
function renderResults(d) {
  // Score banner
  const labelEl = document.getElementById('scoreLabel');
  labelEl.textContent = d.label;
  labelEl.className   = 'score-label ' + labelClass(d.label);
  document.getElementById('scoreValue').textContent =
    `Score: ${d.score.toFixed(4)}`;

  // Gauge
  setImg('gaugeImg', d.charts.gauge);

  // Features
  document.getElementById('featSS').textContent     = d.features.sentiment_score.toFixed(4);
  document.getElementById('featND').textContent     = d.features.negation_density.toFixed(4);
  document.getElementById('featIR').textContent     = d.features.intensifier_ratio.toFixed(4);
  document.getElementById('featTokens').textContent = d.preprocessing.token_count;

  // Charts
  setImg('ssChart',     d.charts.ss_chart);
  setImg('ndChart',     d.charts.nd_chart);
  setImg('irChart',     d.charts.ir_chart);
  setImg('outputChart', d.charts.output_chart);

  // Membership tables
  renderMembTable('ssMembTable', d.ss_memberships);
  renderMembTable('ndMembTable', d.nd_memberships);
  renderMembTable('irMembTable', d.ir_memberships);

  // Rules
  renderRules(d.top_rules);

  // Preprocessing
  document.getElementById('cleanText').textContent = d.preprocessing.clean_text_preview;
  const negContainer = document.getElementById('negTokens');
  negContainer.innerHTML = d.preprocessing.negated_tokens.length
    ? d.preprocessing.negated_tokens.map(t => `<span>${t}</span>`).join('')
    : '<em style="color:#6B7280">None</em>';
  document.getElementById('procTime').textContent = d.processing_time_s;
}

// ── Membership table ──────────────────────────────────────────────────────
function renderMembTable(id, membs) {
  const tbody = document.getElementById(id);
  const LABELS = {
    very_negative: 'Very Negative', negative: 'Negative',
    neutral: 'Neutral', positive: 'Positive', very_positive: 'Very Positive',
    low: 'Low', medium: 'Medium', high: 'High',
  };
  tbody.innerHTML = Object.entries(membs)
    .map(([k, v]) => {
      const pct = Math.round(v * 100);
      return `<tr>
        <td>${LABELS[k] || k}</td>
        <td>
          <span class="mem-bar" style="width:${pct}px"></span>
          ${v.toFixed(4)}
        </td>
      </tr>`;
    }).join('');
}

// ── Rules table ───────────────────────────────────────────────────────────
function renderRules(rules) {
  const tbody = document.getElementById('rulesBody');
  if (!rules || rules.length === 0) {
    tbody.innerHTML = '<tr><td colspan="6" style="color:#6B7280;text-align:center">No rules activated</td></tr>';
    return;
  }
  tbody.innerHTML = rules.map((r, i) => {
    const pct = Math.round(r.strength * 100);
    return `<tr>
      <td>${i + 1}</td>
      <td>${fmt(r.ss)}</td>
      <td>${fmt(r.nd)}</td>
      <td>${fmt(r.ir)}</td>
      <td><strong>${fmt(r.output)}</strong></td>
      <td>
        <span class="strength-bar" style="width:${pct}px"></span>
        ${r.strength.toFixed(4)}
      </td>
    </tr>`;
  }).join('');
}

function fmt(s) {
  return s.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

// ── Helpers ───────────────────────────────────────────────────────────────
function labelClass(label) {
  const map = {
    'Very Positive': 'label-very-positive',
    'Positive':      'label-positive',
    'Neutral':       'label-neutral',
    'Negative':      'label-negative',
    'Very Negative': 'label-very-negative',
  };
  return map[label] || '';
}

function setImg(id, b64) {
  document.getElementById(id).src = 'data:image/png;base64,' + b64;
}

function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.classList.remove('hidden');
}
function hideError() { errorMsg.classList.add('hidden'); }

function setLoading(loading) {
  analyzeBtn.disabled = loading;
  btnText.textContent = loading ? 'Analyzing…' : '🔍 Analyze Sentiment';
  btnSpinner.classList.toggle('hidden', !loading);
}

// ── Collapsible sections ──────────────────────────────────────────────────
function toggleCollapse(h2) {
  const card = h2.closest('.collapsible');
  card.classList.toggle('closed');
}

// ── Allow Ctrl+Enter to trigger analysis ─────────────────────────────────
textarea.addEventListener('keydown', e => {
  if (e.ctrlKey && e.key === 'Enter') runAnalysis();
});
