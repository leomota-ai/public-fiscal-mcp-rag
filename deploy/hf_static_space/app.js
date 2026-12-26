/* Public Fiscal MCP-RAG — Client-Side Static Space Engine (100% English, Zero Server Cost) */

(function () {
  "use strict";

  const ABSTENTION_MESSAGE =
    "Insufficient evidence in the indexed federal sources to answer this question reliably.";

  const STOPWORDS = new Set([
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from", "how",
    "in", "is", "it", "may", "must", "not", "of", "on", "or", "shall", "should", "that",
    "the", "their", "them", "they", "this", "to", "under", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "can", "could", "have", "has"
  ]);

  let bundle = null;
  let shardedMode = false;
  let shardMetaBySource = new Map();
  let loadedShards = new Set();
  let inflightShards = new Map();
  let totalExpectedChunks = 0;
  let totalDocLen = 0;
  let docTokens = [];
  let docLengths = [];
  let avgDocLen = 1;
  let docFreq = new Map();
  let byCfrSection = new Map();
  let byVariableCode = new Map();

  function escapeHtml(raw) {
    return String(raw || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function tokenize(text) {
    const matches = String(text || "").toLowerCase().match(/[a-z0-9]+(?:[._-][a-z0-9]+)*(?:\([a-z0-9]+\))*/g);
    return matches || [];
  }

  function contentTokens(text) {
    const out = new Set();
    for (const tok of tokenize(text)) {
      if (tok.length > 1 && !STOPWORDS.has(tok)) {
        out.add(tok);
      }
    }
    return out;
  }

  function indexChunks(chunks) {
    for (let i = 0; i < chunks.length; i += 1) {
      const c = chunks[i];
      const indexText = `${c.citation_label} ${c.breadcrumb} ${c.text}`;
      const toks = tokenize(indexText);
      const tf = new Map();
      const seen = new Set();
      for (const tok of toks) {
        tf.set(tok, (tf.get(tok) || 0) + 1);
        seen.add(tok);
      }
      for (const tok of seen) {
        docFreq.set(tok, (docFreq.get(tok) || 0) + 1);
      }
      docTokens.push(tf);
      docLengths.push(toks.length);
      totalDocLen += toks.length;

      if (c.section) {
        const key = c.section.toLowerCase();
        if (!byCfrSection.has(key)) byCfrSection.set(key, []);
        byCfrSection.get(key).push(c);
      }
      if (c.variable_code) {
        const key = c.variable_code.toLowerCase();
        if (!byVariableCode.has(key)) byVariableCode.set(key, []);
        byVariableCode.get(key).push(c);
      }
    }
    avgDocLen = docLengths.length > 0 ? totalDocLen / docLengths.length : 1;
  }

  function buildIndexes(chunks) {
    docTokens = [];
    docLengths = [];
    totalDocLen = 0;
    docFreq = new Map();
    byCfrSection = new Map();
    byVariableCode = new Map();
    indexChunks(chunks);
  }

  function updateStatusLoaded() {
    const status = document.getElementById("corpus-status");
    if (!status || !bundle) return;
    if (shardedMode) {
      status.textContent =
        `Sharded mode ready: ${loadedShards.size}/${shardMetaBySource.size} source shard(s) loaded ` +
        `(${bundle.chunks.length.toLocaleString()}/${totalExpectedChunks.toLocaleString()} chunks cached). ` +
        `Shards lazy-load on demand.`;
    } else {
      status.textContent =
        `Loaded ${bundle.chunks.length.toLocaleString()} U.S. federal public-domain chunks ` +
        `across ${bundle.manifest.sources.length} official sources. Ready for instant browser search.`;
    }
  }

  async function ensureShardLoaded(sourceId) {
    if (!shardedMode || loadedShards.has(sourceId)) return;
    const meta = shardMetaBySource.get(sourceId);
    if (!meta) return;
    if (inflightShards.has(sourceId)) {
      await inflightShards.get(sourceId);
      return;
    }
    const promise = (async () => {
      const resp = await fetch(`./${meta.path}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading shard ${sourceId}`);
      const payload = await resp.json();
      const newChunks = Array.isArray(payload.chunks) ? payload.chunks : [];
      bundle.chunks.push(...newChunks);
      indexChunks(newChunks);
      loadedShards.add(sourceId);
      inflightShards.delete(sourceId);
      updateStatusLoaded();
    })();
    inflightShards.set(sourceId, promise);
    await promise;
  }

  async function ensureShardsLoaded(sourceIds) {
    if (!shardedMode) return;
    const needed = sourceIds.filter((id) => shardMetaBySource.has(id) && !loadedShards.has(id));
    if (!needed.length) return;
    const status = document.getElementById("corpus-status");
    if (status) {
      status.textContent = `Loading ${needed.length} source shard(s): ${needed.join(", ")}...`;
    }
    await Promise.all(needed.map((id) => ensureShardLoaded(id)));
  }

  function allShardIds() {
    return Array.from(shardMetaBySource.keys());
  }

  function cfrShardIds() {
    return allShardIds().filter((id) => id.includes("_cfr_"));
  }

  function ipedsShardIds() {
    const extras = new Set([
      "college_scorecard_tech_doc",
      "fac_data_dictionary",
      "usaspending_daims",
    ]);
    return allShardIds().filter((id) => id.startsWith("ipeds_") || extras.has(id));
  }

  function bm25Search(query, sourceFilter, topK) {
    if (!bundle || !bundle.chunks.length) return [];
    const qToks = tokenize(query);
    if (!qToks.length) return [];

    const k1 = 1.5;
    const b = 0.75;
    const N = bundle.chunks.length;
    const scored = [];

    for (let i = 0; i < N; i += 1) {
      const chunk = bundle.chunks[i];
      if (sourceFilter && chunk.source_doc !== sourceFilter) continue;

      const tf = docTokens[i];
      const dl = docLengths[i];
      let score = 0;
      for (const tok of qToks) {
        const f = tf.get(tok) || 0;
        if (f === 0) continue;
        const df = docFreq.get(tok) || 0;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        const denom = f + k1 * (1 - b + b * (dl / avgDocLen));
        score += idf * ((f * (k1 + 1)) / denom);
      }
      if (score > 0) {
        scored.push({ chunk, score });
      }
    }

    scored.sort((a, bItem) => bItem.score - a.score);
    return scored.slice(0, topK);
  }

  function checkAbstention(query, hits) {
    if (!hits.length) {
      return "No matching passages found in the indexed federal corpus for the query and filters.";
    }
    const top = hits[0];
    if (top.score < 2.0) {
      return `Top BM25 score (${top.score.toFixed(2)}) is below the minimum evidence threshold (2.00).`;
    }
    const qTerms = contentTokens(query);
    if (qTerms.size > 0) {
      const docTerms = contentTokens(`${top.chunk.citation_label} ${top.chunk.breadcrumb} ${top.chunk.text}`);
      let matched = 0;
      for (const term of qTerms) {
        if (docTerms.has(term)) matched += 1;
      }
      const coverage = matched / qTerms.size;
      if (coverage < 0.4) {
        return `Query content-term coverage (${coverage.toFixed(2)}) in top passage is below minimum threshold (0.40).`;
      }
    }
    return null;
  }

  function parseCfrInput(raw) {
    const cleaned = String(raw || "").trim().replace(/^(?:\d+\s*cfr\s*)?§?\s*/i, "").replace(/^§\s*/, "");
    const match = cleaned.match(/^(\d+\.\d+[A-Za-z]?)(\([a-z0-9]+\))?/i);
    if (!match) return null;
    return {
      section: match[1].toLowerCase(),
      subsection: match[2] ? match[2].toLowerCase() : null,
    };
  }

  function lookupCfr(raw) {
    const parsed = parseCfrInput(raw);
    if (!parsed) return [];
    const base = byCfrSection.get(parsed.section) || [];
    if (!parsed.subsection) return base;
    return base.filter((c) => {
      const sub = (c.subsection || "").toLowerCase();
      return sub === parsed.subsection || sub.startsWith(parsed.subsection);
    });
  }

  function resolveCrossRefs(chunks, maxRefs) {
    const seen = new Set(chunks.map((c) => c.chunk_id));
    const resolved = [];
    for (const c of chunks) {
      for (const refLabel of c.cross_references || []) {
        if (resolved.length >= maxRefs) return resolved;
        const targets = lookupCfr(refLabel);
        for (const t of targets) {
          if (seen.has(t.chunk_id)) continue;
          seen.add(t.chunk_id);
          resolved.push({ refLabel, chunk: t });
          break;
        }
      }
    }
    return resolved;
  }

  function renderPassageCard(chunk, score) {
    const scoreHtml =
      typeof score === "number"
        ? `<span class="meta-pill">BM25: ${score.toFixed(2)}</span>`
        : `<span class="meta-pill">${escapeHtml(chunk.version_label)}</span>`;
    return `
      <article class="passage-card">
        <div class="passage-header">
          <span class="citation-badge">${escapeHtml(chunk.citation_label)}</span>
          ${scoreHtml}
        </div>
        <div class="breadcrumb">
          ${escapeHtml(chunk.breadcrumb)} &middot;
          <a href="${escapeHtml(chunk.source_url)}" target="_blank" rel="noopener noreferrer">Official source</a>
        </div>
        <p class="passage-text">${escapeHtml(chunk.text)}</p>
      </article>
    `;
  }

  function renderAbstention(reason) {
    return `
      <span class="status-badge status-abstained">Abstained</span>
      <div class="abstention-box">
        <strong>${escapeHtml(ABSTENTION_MESSAGE)}</strong>
        <div>Reason: ${escapeHtml(reason)}</div>
      </div>
    `;
  }

  function populateSourceSelects() {
    if (!bundle || !bundle.manifest || !Array.isArray(bundle.manifest.sources)) return;
    const grouped = new Map();
    for (const s of bundle.manifest.sources) {
      const prev = grouped.get(s.source_doc) || { label: s.title || s.source_doc, chunks: 0 };
      prev.chunks += Number(s.chunk_count || 0);
      grouped.set(s.source_doc, prev);
    }
    const entries = Array.from(grouped.entries()).sort((a, b) => a[0].localeCompare(b[0]));
    const totalChunks = shardedMode ? totalExpectedChunks : (bundle.chunks || []).length;

    const searchSel = document.getElementById("search-source");
    if (searchSel) {
      searchSel.innerHTML =
        `<option value="">All Federal Sources (${totalChunks.toLocaleString()} chunks)</option>` +
        entries
          .map(
            ([id, info]) =>
              `<option value="${escapeHtml(id)}">${escapeHtml(id)} (${info.chunks.toLocaleString()} chunks)</option>`
          )
          .join("");
    }

    const fillCompare = (elId, defaultVal) => {
      const sel = document.getElementById(elId);
      if (!sel) return;
      sel.innerHTML = entries
        .map(
          ([id, info]) =>
            `<option value="${escapeHtml(id)}"${id === defaultVal ? " selected" : ""}>${escapeHtml(id)} (${info.chunks.toLocaleString()})</option>`
        )
        .join("");
    };
    fillCompare("compare-source-a", "2_cfr_part_200");
    fillCompare("compare-source-b", "gao_green_book");
  }

  function renderManifest() {
    const tbody = document.getElementById("manifest-tbody");
    if (!bundle || !bundle.manifest || !Array.isArray(bundle.manifest.sources)) {
      tbody.innerHTML = '<tr><td colspan="7">Manifest unavailable.</td></tr>';
      return;
    }
    tbody.innerHTML = bundle.manifest.sources
      .map(
        (s) => `
      <tr>
        <td><code>${escapeHtml(s.source_doc)}</code></td>
        <td>${escapeHtml(s.title)}</td>
        <td>${escapeHtml(s.issuing_agency)}</td>
        <td><code>${escapeHtml(s.version_label)}</code></td>
        <td>${escapeHtml(s.chunk_count)}</td>
        <td><code>${escapeHtml((s.sha256 || "").slice(0, 12))}...</code></td>
        <td><a href="${escapeHtml(s.official_url)}" target="_blank" rel="noopener noreferrer">Link</a></td>
      </tr>`
      )
      .join("");
  }

  async function handleSearch(event) {
    if (event) event.preventDefault();
    const query = document.getElementById("search-query").value.trim();
    const sourceFilter = document.getElementById("search-source").value;
    const topK = Number(document.getElementById("search-topk").value) || 5;
    const out = document.getElementById("search-results");
    if (!query || !bundle) return;

    if (shardedMode) {
      await ensureShardsLoaded(sourceFilter ? [sourceFilter] : allShardIds());
    }

    const hits = bm25Search(query, sourceFilter, topK);
    const reason = checkAbstention(query, hits);
    if (reason) {
      out.innerHTML = renderAbstention(reason);
      return;
    }

    const crossRefs = resolveCrossRefs(hits.map((h) => h.chunk), 3);
    let html = `<span class="status-badge status-grounded">Grounded &middot; ${hits.length} citation(s)</span>`;
    html += hits.map((h) => renderPassageCard(h.chunk, h.score)).join("");
    if (crossRefs.length) {
      html += `<h3>Resolved Cross-References</h3>`;
      html += crossRefs.map((r) => renderPassageCard(r.chunk, null)).join("");
    }
    out.innerHTML = html;
  }

  async function handleCfrLookup(event) {
    if (event) event.preventDefault();
    const raw = document.getElementById("cfr-input").value.trim();
    const out = document.getElementById("cfr-results");
    if (!raw || !bundle) return;

    if (shardedMode) {
      await ensureShardsLoaded(cfrShardIds());
    }

    const matches = lookupCfr(raw);
    if (!matches.length) {
      out.innerHTML = renderAbstention(`No indexed CFR section matched '${raw}'.`);
      return;
    }
    const crossRefs = resolveCrossRefs(matches, 3);
    let html = `<span class="status-badge status-grounded">Exact Match &middot; ${matches.length} chunk(s)</span>`;
    html += matches.map((c) => renderPassageCard(c, null)).join("");
    if (crossRefs.length) {
      html += `<h3>Resolved Cross-References</h3>`;
      html += crossRefs.map((r) => renderPassageCard(r.chunk, null)).join("");
    }
    out.innerHTML = html;
  }

  async function handleIpedsLookup(event) {
    if (event) event.preventDefault();
    const raw = document.getElementById("ipeds-input").value.trim();
    const out = document.getElementById("ipeds-results");
    if (!raw || !bundle) return;

    if (shardedMode) {
      await ensureShardsLoaded(ipedsShardIds());
    }

    const exact = byVariableCode.get(raw.toLowerCase()) || [];
    if (!exact.length) {
      out.innerHTML = renderAbstention(`No indexed IPEDS variable code matched '${raw}'.`);
      return;
    }
    let html = `<span class="status-badge status-grounded">Exact Variable &middot; ${exact.length} record(s)</span>`;
    html += exact.map((c) => renderPassageCard(c, null)).join("");
    out.innerHTML = html;
  }

  async function handleCompare(event) {
    if (event) event.preventDefault();
    const topic = document.getElementById("compare-topic").value.trim();
    const srcA = document.getElementById("compare-source-a").value;
    const srcB = document.getElementById("compare-source-b").value;
    const out = document.getElementById("compare-results");
    if (!topic || !bundle) return;

    if (shardedMode) {
      await ensureShardsLoaded([srcA, srcB]);
    }

    const hitsA = bm25Search(topic, srcA, 3);
    const hitsB = bm25Search(topic, srcB, 3);
    const reasonA = checkAbstention(topic, hitsA);
    const reasonB = checkAbstention(topic, hitsB);

    const sideHtml = (label, hits, reason) => `
      <div class="card">
        <h3>${escapeHtml(label)}</h3>
        ${
          reason
            ? renderAbstention(reason)
            : `<span class="status-badge status-grounded">Grounded</span>` +
              hits.map((h) => renderPassageCard(h.chunk, h.score)).join("")
        }
      </div>
    `;

    out.innerHTML = `<div class="compare-grid">
      ${sideHtml(srcA, hitsA, reasonA)}
      ${sideHtml(srcB, hitsB, reasonB)}
    </div>`;
  }

  function initTabs() {
    const buttons = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".tab-panel");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        buttons.forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        panels.forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        document.getElementById(`tab-${target}`).classList.add("active");
      });
    });
  }

  function initExamples() {
    document.querySelectorAll("[data-example-query]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("search-query").value = btn.getAttribute("data-example-query");
        document.getElementById("search-source").value = btn.getAttribute("data-example-source");
        handleSearch();
      });
    });
  }

  async function init() {
    initTabs();
    initExamples();
    document.getElementById("search-form").addEventListener("submit", handleSearch);
    document.getElementById("cfr-form").addEventListener("submit", handleCfrLookup);
    document.getElementById("ipeds-form").addEventListener("submit", handleIpedsLookup);
    document.getElementById("compare-form").addEventListener("submit", handleCompare);

    const status = document.getElementById("corpus-status");
    try {
      const idxResp = await fetch("./shards/index.json");
      if (idxResp.ok) {
        const indexPayload = await idxResp.json();
        shardedMode = true;
        shardMetaBySource = new Map();
        for (const s of indexPayload.shards || []) {
          shardMetaBySource.set(s.source_doc, s);
        }
        totalExpectedChunks = Number(indexPayload.total_chunks || 0);
        bundle = { manifest: indexPayload.manifest, chunks: [] };
        buildIndexes([]);
        populateSourceSelects();
        renderManifest();
        updateStatusLoaded();
        return;
      }

      const resp = await fetch("./corpus_bundle.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      bundle = await resp.json();
      shardedMode = false;
      buildIndexes(bundle.chunks || []);
      populateSourceSelects();
      renderManifest();
      updateStatusLoaded();
    } catch (err) {
      status.textContent = `Failed to load corpus bundle: ${err.message}`;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
