const state = {
  sourceTab: "upload",
  config: null,
  jobs: [],
  selectedJobId: null,
  currentDetail: null,
  pollTimer: null,
  chartBattles: [],
};

const $ = (id) => document.getElementById(id);

function apiBase() {
  return $("apiBaseUrl").value.trim().replace(/\/+$/, "");
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatSeconds(sec) {
  if (sec === null || sec === undefined || Number.isNaN(Number(sec))) return "--:--";
  const total = Math.max(0, Math.floor(Number(sec)));
  const mins = Math.floor(total / 60);
  const rem = total % 60;
  return `${String(mins).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function parseOptionalTime(raw) {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (trimmed.includes(":")) {
    const parts = trimmed.split(":").map(Number);
    if (parts.some((n) => Number.isNaN(n) || n < 0)) {
      throw new Error(`Invalid timestamp '${trimmed}'. Use MM:SS or seconds.`);
    }
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    throw new Error(`Invalid timestamp '${trimmed}'.`);
  }
  const num = Number(trimmed);
  if (Number.isNaN(num) || num < 0) {
    throw new Error(`Invalid timestamp '${trimmed}'. Use MM:SS or seconds.`);
  }
  return num;
}

function parseOptionalTeam(raw) {
  return raw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 6)
    .map((species) => ({ species }));
}

function riskPillClass(risk) {
  if (risk === "high") return "pill-bad";
  if (risk === "medium") return "pill-warn";
  if (risk === "low") return "pill-good";
  return "pill-muted";
}

function statusPillClass(status) {
  if (status === "finished") return "pill-good";
  if (status === "failed") return "pill-bad";
  if (status === "running") return "pill-info";
  return "pill-muted";
}

function showFeedback(message, isError = false) {
  const el = $("submitFeedback");
  el.textContent = message;
  el.className = `feedback ${isError ? "error" : "ok"}`;
}

async function fetchJson(path, options = {}) {
  const response = await fetch(`${apiBase()}${path}`, options);
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!response.ok) {
    throw new Error(data?.detail || `HTTP ${response.status}`);
  }
  return data;
}

async function checkApiAndLoadConfig() {
  const badge = $("apiHealthBadge");
  try {
    await fetchJson("/api/health");
    const cfg = await fetchJson("/api/config");
    state.config = cfg;
    badge.textContent = `Connected · OCR: ${cfg.ocr_engine}`;
    badge.className = "pill pill-good";
    updateCoachModelPlaceholder();
  } catch (err) {
    badge.textContent = "API Offline";
    badge.className = "pill pill-bad";
  }
}

function updateCoachModelPlaceholder() {
  if (!state.config) return;
  const provider = $("coachProvider").value;
  if (provider === "openrouter") {
    $("coachModel").placeholder = state.config.openrouter_default_model;
  } else if (provider === "ollama") {
    $("coachModel").placeholder = state.config.ollama_default_model;
  } else {
    $("coachModel").placeholder = "Disabled";
  }
}

async function refreshJobs() {
  try {
    const jobs = await fetchJson("/api/jobs");
    state.jobs = jobs;
    renderJobList();
    renderCompareSelectors();
  } catch {
    // Keep existing list visible if API temporarily disconnects.
  }
}

function renderJobList() {
  const container = $("jobList");
  if (!state.jobs.length) {
    container.innerHTML = `<p class="empty-state">No recordings submitted yet.</p>`;
    return;
  }

  container.innerHTML = state.jobs
    .map((item) => {
      const { job, overall_risk_rating, mvp_species, battle_count } = item;
      const active = job.job_id === state.selectedJobId ? "active" : "";
      const riskBadge = overall_risk_rating
        ? `<span class="pill ${riskPillClass(overall_risk_rating)}">${escapeHtml(overall_risk_rating)} risk</span>`
        : `<span class="pill ${statusPillClass(job.status)}">${escapeHtml(job.status)}</span>`;
      const metaRight = mvp_species
        ? `MVP: ${escapeHtml(mvp_species)} · ${battle_count ?? 0} battle(s)`
        : `${escapeHtml(job.stage)} (${job.progress_percent}%)`;

      return `
        <div class="job-item ${active}" data-job-id="${escapeHtml(job.job_id)}">
          <div class="job-item-top">
            <span class="job-item-title">${escapeHtml(job.title)}</span>
            ${riskBadge}
          </div>
          <div class="job-item-meta">
            <span class="mono">${escapeHtml(job.job_id)}</span>
            <span>${metaRight}</span>
          </div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".job-item").forEach((el) => {
    el.addEventListener("click", () => selectJob(el.dataset.jobId));
  });
}

function renderCompareSelectors() {
  const prevA = $("compareSelectA").value;
  const prevB = $("compareSelectB").value;
  const options =
    `<option value="">Select…</option>` +
    state.jobs
      .map(
        ({ job }) =>
          `<option value="${escapeHtml(job.job_id)}">${escapeHtml(job.title)} (${escapeHtml(job.job_id)})</option>`
      )
      .join("");
  $("compareSelectA").innerHTML = options;
  $("compareSelectB").innerHTML = options;
  if (prevA) $("compareSelectA").value = prevA;
  if (prevB) $("compareSelectB").value = prevB;
}

async function selectJob(jobId) {
  state.selectedJobId = jobId;
  $("comparePanel").classList.add("hidden");
  $("emptyWorkspace").classList.add("hidden");
  $("jobDetailView").classList.remove("hidden");
  renderJobList();
  await loadJobDetail(jobId);
}

async function loadJobDetail(jobId) {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }

  try {
    const detail = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
    state.currentDetail = detail;
    renderJobDetail(detail);

    if (detail.job.status === "waiting" || detail.job.status === "running") {
      state.pollTimer = setTimeout(async () => {
        await refreshJobs();
        if (state.selectedJobId === jobId) {
          await loadJobDetail(jobId);
        }
      }, 2000);
    }
  } catch (err) {
    $("detailErrorBox").textContent = `Failed to load job: ${err.message}`;
    $("detailErrorBox").classList.remove("hidden");
  }
}

function seekVideo(seconds, evidenceUrl = null, caption = null) {
  const video = $("replayVideo");
  if (video.src) {
    video.currentTime = Math.max(0, Number(seconds));
    video.play().catch(() => {});
  }
  if (evidenceUrl) {
    $("evidenceImage").src = `${apiBase()}${evidenceUrl}`;
    $("evidenceCaption").textContent = caption || `GBA Evidence Frame @ ${formatSeconds(seconds)}`;
    $("evidenceBox").classList.remove("hidden");
  }
}

function renderJobDetail(detail) {
  const { job, video_url, media_summary, transcript, strategy, coach } = detail;

  $("detailTitle").textContent = job.title;
  $("detailMeta").textContent = `Job ${job.job_id} · Source: ${job.source_type} · Coach: ${job.coach_provider}${job.coach_model ? ` (${job.coach_model})` : ""}`;

  const statusBadge = $("detailStatusBadge");
  statusBadge.textContent = job.status;
  statusBadge.className = `pill ${statusPillClass(job.status)}`;

  const riskBadge = $("detailRiskBadge");
  if (strategy?.overall_risk_rating) {
    riskBadge.textContent = `${strategy.overall_risk_rating} risk`;
    riskBadge.className = `pill ${riskPillClass(strategy.overall_risk_rating)}`;
    riskBadge.classList.remove("hidden");
  } else {
    riskBadge.classList.add("hidden");
  }

  $("detailProgressBar").style.width = `${job.progress_percent}%`;
  $("detailStageLabel").textContent = `Stage: ${job.stage}`;
  $("detailProgressPct").textContent = `${job.progress_percent}%`;

  if (job.error_message) {
    $("detailErrorBox").textContent = job.error_message;
    $("detailErrorBox").classList.remove("hidden");
  } else {
    $("detailErrorBox").classList.add("hidden");
  }

  // KPI strip
  if (media_summary || strategy) {
    const kpis = [];
    if (media_summary?.viewport) {
      const vp = media_summary.viewport;
      kpis.push({
        label: "GBA Viewport",
        value: `${vp.width}×${vp.height} ${vp.matches_gba_aspect ? "(3:2 OK)" : "(Non-3:2)"}`,
      });
    }
    if (strategy) {
      const totalAttacks = strategy.battles.reduce((acc, b) => acc + b.player_attacks, 0);
      const totalSE = strategy.battles.reduce((acc, b) => acc + b.super_effective_attacks, 0);
      const totalClose = strategy.battles.reduce((acc, b) => acc + b.close_calls, 0);
      const totalFaints = strategy.battles.reduce((acc, b) => acc + b.faints_suffered, 0);
      kpis.push({ label: "Battles Detected", value: String(strategy.battles.length) });
      kpis.push({
        label: "Super-Effective Rate",
        value: totalAttacks ? `${Math.round((totalSE / totalAttacks) * 100)}% (${totalSE}/${totalAttacks})` : "N/A",
      });
      kpis.push({ label: "Close Calls (≤20% HP)", value: String(totalClose) });
      kpis.push({ label: "Faints Suffered", value: String(totalFaints) });
      kpis.push({ label: "Party MVP", value: strategy.mvp_species || "—" });
    }
    $("kpiStrip").innerHTML = kpis
      .map(
        (k) => `<div class="kpi-card"><div class="kpi-label">${escapeHtml(k.label)}</div><div class="kpi-value">${escapeHtml(k.value)}</div></div>`
      )
      .join("");
    $("kpiStrip").classList.remove("hidden");
  } else {
    $("kpiStrip").classList.add("hidden");
  }

  // Video & Findings
  if (video_url || strategy) {
    $("verificationSection").classList.remove("hidden");
    const video = $("replayVideo");
    const desiredSrc = video_url ? `${apiBase()}${video_url}` : "";
    if (desiredSrc && video.dataset.loadedSrc !== desiredSrc) {
      video.src = desiredSrc;
      video.dataset.loadedSrc = desiredSrc;
      $("evidenceBox").classList.add("hidden");
    }

    const findings = strategy ? strategy.battles.flatMap((b) => b.findings) : [];
    $("findingsCountBadge").textContent = `${findings.length}`;
    if (!findings.length) {
      $("findingsList").innerHTML = `<p class="empty-state">No risky moves, bad matchups, or close calls flagged.</p>`;
    } else {
      $("findingsList").innerHTML = findings
        .map((f, idx) => {
          const switchHtml = f.switch_recommendation
            ? `<div class="switch-note"><strong>Better Switch:</strong> ${escapeHtml(f.switch_recommendation.recommended_species)} (${escapeHtml(f.switch_recommendation.source.replaceAll("_", " "))}) — ${escapeHtml(f.switch_recommendation.reason)}</div>`
            : "";
          return `
            <div class="finding-card ${escapeHtml(f.severity)}">
              <div class="finding-top">
                <span class="finding-title">${escapeHtml(f.title)}</span>
                <button type="button" class="ts-btn" data-finding-idx="${idx}">
                  ▶ ${formatSeconds(f.timestamp_seconds)}
                </button>
              </div>
              <p class="finding-detail">${escapeHtml(f.detail)}</p>
              ${switchHtml}
            </div>
          `;
        })
        .join("");

      $("findingsList").querySelectorAll(".ts-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const finding = findings[Number(btn.dataset.findingIdx)];
          seekVideo(
            finding.timestamp_seconds,
            finding.evidence_frame_url || null,
            `${finding.title} @ ${formatSeconds(finding.timestamp_seconds)}`
          );
        });
      });
    }
  } else {
    $("verificationSection").classList.add("hidden");
  }

  // HP Timeline chart
  if (transcript?.battles?.length) {
    state.chartBattles = transcript.battles;
    const select = $("battleChartSelect");
    const prevIdx = Number(select.value || 0);
    select.innerHTML = transcript.battles
      .map(
        (b, i) =>
          `<option value="${i}">Battle #${b.battle_index} (${formatSeconds(b.start_seconds)} – ${formatSeconds(b.end_seconds)})</option>`
      )
      .join("");
    select.value = String(prevIdx < transcript.battles.length ? prevIdx : 0);
    $("hpChartSection").classList.remove("hidden");
    drawHpChart(transcript.battles[Number(select.value)]);
  } else {
    $("hpChartSection").classList.add("hidden");
  }

  // Party Box Score & RNG Audit
  if (strategy) {
    $("tablesSection").classList.remove("hidden");
    if (strategy.mvp_species) {
      $("mvpBadge").textContent = `MVP: ${strategy.mvp_species}`;
      $("mvpBadge").classList.remove("hidden");
    } else {
      $("mvpBadge").classList.add("hidden");
    }

    const obs = strategy.party_sources_used?.observed_from_video || [];
    const opt = strategy.party_sources_used?.optional_reference_team || [];
    $("partyProvenance").textContent =
      `Observed from video: ${obs.length ? obs.join(", ") : "None"}` +
      (opt.length ? ` · Optional reference team: ${opt.join(", ")}` : "");

    if (strategy.party_box_score?.length) {
      $("boxScoreTable").innerHTML = `
        <table>
          <thead>
            <tr><th>Pokémon</th><th>Moves</th><th>SE</th><th>Resisted</th><th>Min HP</th><th>Faints</th></tr>
          </thead>
          <tbody>
            ${strategy.party_box_score
              .map(
                (p) => `
                <tr>
                  <td><strong>${escapeHtml(p.species)}</strong></td>
                  <td>${p.moves_used}</td>
                  <td>${p.super_effective_moves}</td>
                  <td>${p.resisted_or_immune_moves}</td>
                  <td>${p.lowest_hp_percent !== null ? `${p.lowest_hp_percent.toFixed(0)}%` : "—"}</td>
                  <td>${p.faints}</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    } else {
      $("boxScoreTable").innerHTML = `<p class="empty-state">No party moves recorded.</p>`;
    }

    const rng = strategy.rng_audit || {};
    $("rngAuditGrid").innerHTML = [
      ["Player Crits", rng.player_critical_hits ?? 0],
      ["Enemy Crits", rng.opponent_critical_hits ?? 0],
      ["Player Misses", rng.player_misses ?? 0],
      ["Enemy Misses", rng.opponent_misses ?? 0],
      ["Statuses Taken", rng.statuses_inflicted_on_player ?? 0],
      ["Statuses Dealt", rng.statuses_inflicted_on_opponent ?? 0],
    ]
      .map(([label, val]) => `<div class="mini-stat"><span>${label}</span><strong>${val}</strong></div>`)
      .join("");

    const pacing = strategy.scene_summary_seconds || media_summary?.scene_summary_seconds || {};
    $("pacingGrid").innerHTML = Object.entries(pacing)
      .map(
        ([scene, secs]) =>
          `<div class="mini-stat"><span>${escapeHtml(scene.replaceAll("_", " "))}</span><strong>${Number(secs).toFixed(1)}s</strong></div>`
      )
      .join("");
  } else {
    $("tablesSection").classList.add("hidden");
  }

  // LLM Coach section
  if (strategy) {
    $("coachSection").classList.remove("hidden");
    if (coach) {
      const cacheTag = coach.cached
        ? `<span class="pill pill-good">Cache Hit</span>`
        : `<span class="pill pill-info">Fresh Call</span>`;
      const takeawaysHtml = (coach.takeaways || [])
        .map((t) => {
          const tsButton =
            t.timestamp_seconds !== null && t.timestamp_seconds !== undefined
              ? `<button type="button" class="ts-btn coach-ts" data-ts="${t.timestamp_seconds}">▶ ${formatSeconds(t.timestamp_seconds)}</button>`
              : `<span class="pill pill-muted">General</span>`;
          return `<div class="takeaway-item">${tsButton}<span>${escapeHtml(t.advice)}</span></div>`;
        })
        .join("");
      const rejectedHtml = coach.rejected_takeaways?.length
        ? `<div class="rejected-box"><strong>Filtered unverified timestamps (${coach.rejected_takeaways.length}):</strong> ${coach.rejected_takeaways
            .map((r) => escapeHtml(r.reason))
            .join("; ")}</div>`
        : "";
      $("coachBody").innerHTML = `
        <div class="section-header">
          <span class="helper-text">Provider: <strong>${escapeHtml(coach.provider)}</strong> (${escapeHtml(coach.model)})</span>
          ${cacheTag}
        </div>
        <p>${escapeHtml(coach.summary)}</p>
        ${takeawaysHtml}
        ${coach.next_battle_tip ? `<p class="helper-text"><strong>Next Battle Tip:</strong> ${escapeHtml(coach.next_battle_tip)}</p>` : ""}
        ${rejectedHtml}
      `;
      $("coachBody").querySelectorAll(".coach-ts").forEach((btn) => {
        btn.addEventListener("click", () => seekVideo(Number(btn.dataset.ts)));
      });
    } else if (job.stage === "queued_coach" || job.stage === "generating_coach") {
      $("coachBody").innerHTML = `<p class="empty-state">Generating LLM coaching commentary…</p>`;
    } else {
      $("coachBody").innerHTML = `<p class="empty-state">No LLM coach commentary generated yet. Select Ollama or OpenRouter above to run coaching without re-analyzing the video.</p>`;
    }
  } else {
    $("coachSection").classList.add("hidden");
  }

  // Raw transcript events
  if (transcript?.battles?.length) {
    const allEvents = transcript.battles.flatMap((b) =>
      b.events.map((e) => ({ ...e, battle_index: b.battle_index }))
    );
    $("transcriptCount").textContent = `(${allEvents.length} events · OCR: ${transcript.ocr_engine})`;
    $("transcriptEvents").innerHTML = allEvents.length
      ? allEvents
          .map(
            (e) => `
          <div class="transcript-row">
            <button type="button" class="ts-btn transcript-ts" data-ts="${e.timestamp_seconds}">▶ ${formatSeconds(e.timestamp_seconds)}</button>
            <span class="pill pill-muted">${escapeHtml(e.event_type)}</span>
            <span>${escapeHtml(e.raw_ocr_text)}</span>
          </div>`
          )
          .join("")
      : `<p class="empty-state">No battle dialogue events parsed.</p>`;
    $("transcriptEvents").querySelectorAll(".transcript-ts").forEach((btn) => {
      btn.addEventListener("click", () => seekVideo(Number(btn.dataset.ts)));
    });
    $("transcriptSection").classList.remove("hidden");
  } else {
    $("transcriptSection").classList.add("hidden");
  }
}

function drawHpChart(battle) {
  const canvas = $("hpTimelineCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pad = { left: 46, right: 20, top: 18, bottom: 30 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  ctx.clearRect(0, 0, w, h);

  const timeline = battle?.hp_timeline || [];
  if (!timeline.length) {
    ctx.fillStyle = "#93aab8";
    ctx.font = "14px sans-serif";
    ctx.fillText("No HP samples recorded for this battle.", pad.left + 12, h / 2);
    return;
  }

  const tMin = timeline[0].timestamp_seconds;
  const tMax = Math.max(tMin + 1, timeline[timeline.length - 1].timestamp_seconds);
  const xFor = (t) => pad.left + ((t - tMin) / (tMax - tMin)) * plotW;
  const yFor = (hp) => pad.top + plotH * (1 - hp / 100);

  // Red danger zone (<= 20% HP)
  const y20 = yFor(20);
  ctx.fillStyle = "rgba(239, 83, 80, 0.14)";
  ctx.fillRect(pad.left, y20, plotW, pad.top + plotH - y20);

  // Horizontal grid lines
  ctx.strokeStyle = "#223442";
  ctx.fillStyle = "#93aab8";
  ctx.font = "11px monospace";
  ctx.lineWidth = 1;
  for (const pct of [0, 20, 50, 100]) {
    const y = yFor(pct);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(w - pad.right, y);
    ctx.stroke();
    ctx.fillText(`${pct}%`, 6, y + 4);
  }

  // X-axis labels
  ctx.fillText(formatSeconds(tMin), pad.left, h - 8);
  ctx.fillText(formatSeconds(tMax), w - pad.right - 36, h - 8);

  const drawSeries = (key, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    let started = false;
    for (const point of timeline) {
      const val = point[key];
      if (val === null || val === undefined) {
        started = false;
        continue;
      }
      const x = xFor(point.timestamp_seconds);
      const y = yFor(val);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
  };

  drawSeries("player_hp_percent", "#2ecc71");
  drawSeries("opponent_hp_percent", "#fb7185");

  canvas.dataset.tMin = String(tMin);
  canvas.dataset.tMax = String(tMax);
}

async function handleCompare() {
  const idA = $("compareSelectA").value;
  const idB = $("compareSelectB").value;
  if (!idA || !idB || idA === idB) {
    alert("Choose two different recordings to compare.");
    return;
  }
  try {
    const [detailA, detailB] = await Promise.all([
      fetchJson(`/api/jobs/${encodeURIComponent(idA)}`),
      fetchJson(`/api/jobs/${encodeURIComponent(idB)}`),
    ]);

    const summarize = (d) => {
      const s = d.strategy;
      if (!s) return { risk: d.job.status, battles: "—", se: "—", resisted: "—", close: "—", faints: "—", mvp: "—" };
      const atk = s.battles.reduce((a, b) => a + b.player_attacks, 0);
      const se = s.battles.reduce((a, b) => a + b.super_effective_attacks, 0);
      return {
        risk: s.overall_risk_rating,
        battles: s.battles.length,
        se: atk ? `${Math.round((se / atk) * 100)}% (${se}/${atk})` : "N/A",
        resisted: s.battles.reduce((a, b) => a + b.resisted_or_immune_attacks, 0),
        close: s.battles.reduce((a, b) => a + b.close_calls, 0),
        faints: s.battles.reduce((a, b) => a + b.faints_suffered, 0),
        mvp: s.mvp_species || "—",
      };
    };

    const a = summarize(detailA);
    const b = summarize(detailB);
    const rows = [
      ["Overall Risk", a.risk, b.risk],
      ["Battles Detected", a.battles, b.battles],
      ["Super-Effective Hit Rate", a.se, b.se],
      ["Resisted / Immune Attacks", a.resisted, b.resisted],
      ["Red-HP Close Calls", a.close, b.close],
      ["Faints Suffered", a.faints, b.faints],
      ["Party MVP", a.mvp, b.mvp],
    ];

    $("compareContent").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Metric</th>
            <th>${escapeHtml(detailA.job.title)}</th>
            <th>${escapeHtml(detailB.job.title)}</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              ([metric, valA, valB]) =>
                `<tr><td><strong>${metric}</strong></td><td>${escapeHtml(valA)}</td><td>${escapeHtml(valB)}</td></tr>`
            )
            .join("")}
        </tbody>
      </table>
    `;
    $("emptyWorkspace").classList.add("hidden");
    $("jobDetailView").classList.add("hidden");
    $("comparePanel").classList.remove("hidden");
  } catch (err) {
    alert(`Comparison failed: ${err.message}`);
  }
}

async function handleSubmit(event) {
  event.preventDefault();
  const submitBtn = $("submitBtn");
  submitBtn.disabled = true;
  try {
    const title = $("jobTitle").value.trim();
    const startSeconds = parseOptionalTime($("startTime").value);
    const endSeconds = parseOptionalTime($("endTime").value);
    const coachProvider = $("coachProvider").value;
    const coachModel = $("coachModel").value.trim() || null;
    const refTeam = parseOptionalTeam($("referenceTeamInput").value);

    let created;
    if (state.sourceTab === "url") {
      const url = $("videoUrl").value.trim();
      if (!url) throw new Error("Please enter a YouTube or video URL.");
      created = await fetchJson("/api/jobs/url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title,
          url,
          start_seconds: startSeconds,
          end_seconds: endSeconds,
          coach_provider: coachProvider,
          coach_model: coachModel,
          optional_reference_team: refTeam,
        }),
      });
    } else {
      const file = $("videoFile").files[0];
      if (!file) throw new Error("Please choose a local video file to upload.");
      const formData = new FormData();
      formData.append("file", file);
      formData.append("title", title);
      if (startSeconds !== null) formData.append("start_seconds", String(startSeconds));
      if (endSeconds !== null) formData.append("end_seconds", String(endSeconds));
      formData.append("coach_provider", coachProvider);
      if (coachModel) formData.append("coach_model", coachModel);
      formData.append("optional_reference_team_json", JSON.stringify(refTeam));

      created = await fetchJson("/api/jobs/upload", {
        method: "POST",
        body: formData,
      });
    }

    showFeedback(`Queued job ${created.job_id}. Processing in background…`);
    await refreshJobs();
    await selectJob(created.job_id);
  } catch (err) {
    showFeedback(err.message, true);
  } finally {
    submitBtn.disabled = false;
  }
}

async function handleRerunCoach() {
  if (!state.selectedJobId) return;
  const btn = $("rerunCoachBtn");
  btn.disabled = true;
  try {
    await fetchJson(`/api/jobs/${encodeURIComponent(state.selectedJobId)}/coach`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        coach_provider: $("rerunCoachProvider").value,
        coach_model: $("rerunCoachModel").value.trim() || null,
      }),
    });
    await loadJobDetail(state.selectedJobId);
  } catch (err) {
    alert(`Failed to queue LLM coach: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

function initEvents() {
  document.querySelectorAll("[data-source-tab]").forEach((tab) => {
    tab.addEventListener("click", () => {
      state.sourceTab = tab.dataset.sourceTab;
      document.querySelectorAll("[data-source-tab]").forEach((t) => t.classList.toggle("active", t === tab));
      $("uploadFields").classList.toggle("hidden", state.sourceTab !== "upload");
      $("urlFields").classList.toggle("hidden", state.sourceTab !== "url");
    });
  });

  $("coachProvider").addEventListener("change", updateCoachModelPlaceholder);
  $("apiBaseUrl").addEventListener("change", async () => {
    await checkApiAndLoadConfig();
    await refreshJobs();
  });
  $("submitForm").addEventListener("submit", handleSubmit);
  $("refreshJobsBtn").addEventListener("click", refreshJobs);
  $("compareBtn").addEventListener("click", handleCompare);
  $("closeCompareBtn").addEventListener("click", () => {
    $("comparePanel").classList.add("hidden");
    if (state.selectedJobId) $("jobDetailView").classList.remove("hidden");
    else $("emptyWorkspace").classList.remove("hidden");
  });
  $("rerunCoachBtn").addEventListener("click", handleRerunCoach);

  $("battleChartSelect").addEventListener("change", (e) => {
    const battle = state.chartBattles[Number(e.target.value)];
    if (battle) drawHpChart(battle);
  });

  $("hpTimelineCanvas").addEventListener("click", (e) => {
    const canvas = $("hpTimelineCanvas");
    const tMin = Number(canvas.dataset.tMin);
    const tMax = Number(canvas.dataset.tMax);
    if (Number.isNaN(tMin) || Number.isNaN(tMax)) return;
    const rect = canvas.getBoundingClientRect();
    const relX = (e.clientX - rect.left) / rect.width;
    const plotLeftFrac = 46 / canvas.width;
    const plotRightFrac = (canvas.width - 20) / canvas.width;
    const clamped = Math.max(0, Math.min(1, (relX - plotLeftFrac) / (plotRightFrac - plotLeftFrac)));
    seekVideo(tMin + clamped * (tMax - tMin));
  });

  $("replayVideo").addEventListener("timeupdate", () => {
    $("currentVideoTime").textContent = formatSeconds($("replayVideo").currentTime);
  });
}

(async function boot() {
  initEvents();
  await checkApiAndLoadConfig();
  await refreshJobs();
})();
