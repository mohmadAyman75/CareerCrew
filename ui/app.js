/*
 * CareerCrew UI: zero-build, no framework.
 *
 * One strict state machine drives every screen:
 *   IDLE ──submit──▶ RUNNING ──poll──▶ AWAITING_ANSWER ──answer──▶ RUNNING ─▶ … ─▶ COMPLETED
 *   any state ──failure──▶ ERROR          ERROR / COMPLETED / AWAITING_ANSWER ──start over──▶ IDLE
 *
 * Modules (plain objects): dom (safe element builder, never innerHTML with server text), api (fetch),
 * poller, views (input, stepper, question, results, CV preview), machine (transition + render).
 */
(() => {
  "use strict";

  // ------------------------------------------------------------------ state machine
  const UI = Object.freeze({
    IDLE: "IDLE", RUNNING: "RUNNING", AWAITING_ANSWER: "AWAITING_ANSWER", COMPLETED: "COMPLETED", ERROR: "ERROR",
  });
  const ALLOWED = Object.freeze({
    IDLE: [UI.RUNNING, UI.ERROR, UI.IDLE],
    RUNNING: [UI.RUNNING, UI.AWAITING_ANSWER, UI.COMPLETED, UI.ERROR, UI.IDLE],
    AWAITING_ANSWER: [UI.RUNNING, UI.ERROR, UI.IDLE],
    COMPLETED: [UI.IDLE],
    ERROR: [UI.IDLE],
  });
  const STATUS_TO_UI = Object.freeze({
    running: UI.RUNNING, awaiting_answer: UI.AWAITING_ANSWER, completed: UI.COMPLETED, error: UI.ERROR,
  });
  const STAGES = ["Extracting Profile", "Skill Fit Check", "Tailoring & Reviewing", "Mock Interview"];
  const ACCEPTED = [".pdf", ".docx"];

  const store = {
    ui: UI.IDLE,
    config: { poll_interval_ms: 1500, max_upload_mb: 5, pdf_available: false, min_fit_score: 40, critic_pass_threshold: 75 },
    file: null,
    jobText: "",
    name: "",                // optional: used when the name can't be read from the CV
    session: null,          // the last session view from the API
    error: null,             // {title, message} shown in ERROR
    renderedQuestion: null,  // key of the question card on screen (so polling never wipes a typed answer)
    busy: false,             // an answer is being sent
  };

  // ------------------------------------------------------------------ dom
  const $ = (id) => document.getElementById(id);

  function h(tag, props, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    append(node, children);
    return node;
  }
  function append(node, children) {
    for (const child of children.flat(Infinity)) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }
  function svg(markup, cls) {
    // static, trusted icon markup only (never server text)
    const holder = document.createElement("span");
    holder.innerHTML = `<svg class="${cls || ""}" viewBox="0 0 20 20" aria-hidden="true">${markup}</svg>`;
    return holder.firstElementChild;
  }
  const ICON = {
    check: '<path d="m5 10.5 3.2 3L15 6.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    cross: '<path d="m6 6 8 8M14 6l-8 8" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
    download: '<path d="M10 3v10m0 0-4-4m4 4 4-4M4 15.5V16a1.5 1.5 0 0 0 1.5 1.5h9A1.5 1.5 0 0 0 16 16v-.5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>',
    restart: '<path d="M4 10a6 6 0 1 0 1.8-4.3M4 4v3.5h3.5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>',
  };

  // ------------------------------------------------------------------ api
  class ApiError extends Error {
    constructor(message, status) { super(message); this.status = status; }
  }
  const api = {
    async request(path, options = {}) {
      let response;
      try {
        response = await fetch(path, { headers: { Accept: "application/json" }, ...options });
      } catch {
        throw new ApiError("Cannot reach the CareerCrew server. Check that it is still running.", 0);
      }
      const body = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : body.detail;
        throw new ApiError(detail || `Request failed (HTTP ${response.status}).`, response.status);
      }
      return body;
    },
    config: () => api.request("/api/config"),
    health: () => api.request("/api/health"),
    start(file, jobText, name) {
      const form = new FormData();
      form.append("cv_file", file);
      form.append("job_text", jobText);
      form.append("name", name || "");
      return api.request("/api/sessions", { method: "POST", body: form });
    },
    session: (id) => api.request(`/api/sessions/${encodeURIComponent(id)}`),
    answer: (id, answer) => api.request(`/api/sessions/${encodeURIComponent(id)}/answer`, {
      method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(answer),
    }),
    downloadUrl: (id, ext) => `/api/sessions/${encodeURIComponent(id)}/cv.${ext}`,
  };

  // ------------------------------------------------------------------ poller
  const poller = {
    timer: null,
    failures: 0,
    start() {
      this.stop();
      this.failures = 0;
      this.timer = setTimeout(() => this.tick(), store.config.poll_interval_ms);
    },
    stop() { clearTimeout(this.timer); this.timer = null; },
    async tick() {
      const id = store.session && store.session.session_id;
      if (!id || store.ui !== UI.RUNNING) return;
      try {
        const view = await api.session(id);
        this.failures = 0;
        if (store.ui !== UI.RUNNING || !store.session || store.session.session_id !== id) return;
        applySessionView(view);
      } catch (error) {
        this.failures += 1;
        if (error.status === 404 || this.failures >= 4) {
          return fail("Lost the session", error.message);
        }
      }
      if (store.ui === UI.RUNNING) this.timer = setTimeout(() => this.tick(), store.config.poll_interval_ms);
    },
  };

  // ------------------------------------------------------------------ machine
  function transition(next, patch = {}) {
    if (!ALLOWED[store.ui].includes(next)) {
      console.warn(`Ignored transition ${store.ui} -> ${next}`);
      return;
    }
    const previous = store.ui;
    Object.assign(store, patch, { ui: next });
    if (next === UI.RUNNING) { if (previous !== UI.RUNNING) poller.start(); } else poller.stop();
    render();
  }

  function applySessionView(view) {
    const next = STATUS_TO_UI[view.status] || UI.ERROR;
    if (next === UI.ERROR) {
      transition(UI.ERROR, { session: view, error: { title: "The session stopped", message: view.error || "Unknown error." } });
    } else {
      transition(next, { session: view });
    }
  }

  function fail(title, message) {
    transition(UI.ERROR, { error: { title, message } });
  }

  function startOver({ keepInputs = true } = {}) {
    poller.stop();
    const patch = { session: null, error: null, renderedQuestion: null, busy: false };
    if (!keepInputs) Object.assign(patch, { file: null, jobText: "", name: "" });
    transition(UI.IDLE, patch);
    if (!keepInputs) { $("job-input").value = ""; $("cv-input").value = ""; $("name-input").value = ""; }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function render() {
    const { ui } = store;
    const sessionVisible = ui === UI.RUNNING || ui === UI.AWAITING_ANSWER || (ui === UI.ERROR && store.session);
    $("view-input").hidden = !(ui === UI.IDLE || (ui === UI.ERROR && !store.session));
    $("view-session").hidden = !sessionVisible;
    $("view-results").hidden = ui !== UI.COMPLETED;
    document.body.dataset.state = ui;

    views.alert();
    if (!$("view-input").hidden) views.input();
    if (sessionVisible) views.session();
    if (ui === UI.COMPLETED) views.results();
  }

  // ------------------------------------------------------------------ helpers
  const fmtSize = (bytes) => (bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1048576).toFixed(1)} MB`);
  const extOf = (name) => (name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
  const round = (n) => (n === null || n === undefined ? "—" : Math.round(n));
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  function fmtDate(value) {
    if (!value) return null;
    const m = /^(\d{4})(?:-(\d{1,2}))?/.exec(String(value));
    if (!m) return String(value);
    return m[2] ? `${MONTHS[Number(m[2]) - 1] || ""} ${m[1]}`.trim() : m[1];
  }
  function fmtRange(start, end) {
    const s = fmtDate(start);
    const e = end ? fmtDate(end) : "Present";
    return s ? `${s} – ${e}` : (end ? fmtDate(end) : null);
  }
  function button(label, { variant = "secondary", size, onclick, icon, type = "button", title } = {}) {
    return h("button", { type, title, class: `btn btn--${variant}${size ? ` btn--${size}` : ""}`, onclick },
      icon ? svg(icon) : null, h("span", { class: "btn__label", text: label }));
  }
  function setLoading(btn, loading) {
    btn.disabled = loading;
    btn.classList.toggle("is-loading", loading);
    const spinner = btn.querySelector(".spinner");
    if (loading && !spinner) btn.prepend(h("span", { class: "spinner", "aria-hidden": "true" }));
    if (!loading && spinner) spinner.remove();
  }

  // ------------------------------------------------------------------ views
  const views = {
    alert() {
      const box = $("alert");
      const err = store.ui === UI.ERROR ? store.error : null;
      if (!err) {
        if (!box.classList.contains("alert--warn")) box.hidden = true;   // keep an input warning
        return;
      }
      box.classList.remove("alert--warn");
      box.hidden = false;
      $("alert-title").textContent = err.title;
      $("alert-message").textContent = err.message;
      const actions = $("alert-actions");
      actions.replaceChildren(button("Try again", { variant: "secondary", size: "sm", icon: ICON.restart, onclick: () => startOver() }));
    },

    input() {
      const { file, config } = store;
      $("max-mb").textContent = config.max_upload_mb;
      $("dropzone").hidden = Boolean(file);
      $("file-chip").hidden = !file;
      if (file) {
        $("file-name").textContent = file.name;
        $("file-size").textContent = fmtSize(file.size);
        $("file-ext").textContent = extOf(file.name).slice(1).toUpperCase();
      }
      const jobInput = $("job-input");
      if (jobInput.value !== store.jobText) jobInput.value = store.jobText;
      const chars = store.jobText.trim().length;
      $("job-count").textContent = `${chars.toLocaleString()} character${chars === 1 ? "" : "s"}`;
      const btn = $("analyze-btn");
      if (!btn.classList.contains("is-loading")) btn.disabled = !(file && chars > 0);
    },

    session() {
      const view = store.session || { stage: 0, status: "running", activity: "Uploading your CV…" };
      const awaiting = store.ui === UI.AWAITING_ANSWER;
      const failed = store.ui === UI.ERROR;
      $("session-title").textContent = failed ? "The session stopped"
        : awaiting ? "Your input is needed" : "Building your tailored CV";
      views.stepper($("stepper"), view.stage, failed ? "error" : awaiting ? "paused" : "running");

      const activity = $("activity");
      activity.classList.toggle("is-paused", awaiting || failed);
      activity.hidden = failed;
      $("activity-text").textContent = awaiting ? "Waiting for your answer" : (view.activity || "Working…");

      const slot = $("question-slot");
      if (!awaiting || !view.question) {
        slot.replaceChildren();
        store.renderedQuestion = null;
        return;
      }
      const key = `${view.session_id}:${view.question.kind}:${view.question.index || ""}:${view.question.text}`;
      if (store.renderedQuestion === key) return;
      store.renderedQuestion = key;
      slot.replaceChildren(views.question(view));
      const focusable = slot.querySelector("textarea, .btn--primary");
      if (focusable) focusable.focus({ preventScroll: true });
      slot.scrollIntoView({ behavior: "smooth", block: "nearest" });
    },

    stepper(list, stage, mode) {
      list.replaceChildren(...STAGES.map((label, i) => {
        let cls = "upcoming", stateText = "";
        if (i < stage) { cls = "done"; stateText = "Done"; }
        else if (i === stage) {
          cls = mode === "error" ? "error" : mode === "paused" ? "active step--paused" : "active";
          stateText = mode === "error" ? "Failed" : mode === "paused" ? "Needs input" : "In progress";
        }
        const dot = cls === "done" ? svg(ICON.check) : cls === "error" ? svg(ICON.cross) : String(i + 1);
        return h("li", { class: `step step--${cls}`, "aria-current": i === stage ? "step" : null },
          h("span", { class: "step__dot" }, dot),
          h("span", { class: "step__label", text: label }),
          stateText ? h("span", { class: "step__state", text: stateText }) : null);
      }));
    },

    question(view) {
      const q = view.question;
      const send = async (answer, btn) => {
        if (store.busy) return;
        store.busy = true;
        card.querySelectorAll("button, textarea").forEach((el) => { el.disabled = true; });
        if (btn) setLoading(btn, true);
        try {
          const next = await api.answer(view.session_id, answer);
          store.busy = false;
          applySessionView(next);
        } catch (error) {
          store.busy = false;
          card.querySelectorAll("button, textarea").forEach((el) => { el.disabled = false; });
          if (btn) setLoading(btn, false);
          if (error.status === 409 || error.status === 404) return fail("The session moved on", error.message);
          inlineError.textContent = error.message;
          inlineError.hidden = false;
        }
      };
      const inlineError = h("p", { class: "alert__message", style: "color: var(--bad-fg); margin-top: 12px", hidden: true });
      const stopBtn = (label) => {
        const b = button(label, { variant: "ghost", onclick: () => send({ stop: true }, b) });
        return b;
      };
      const yesNo = (title, yesLabel, answer, noLabel = "Stop here") => {
        const yes = button(yesLabel, { variant: "primary", onclick: () => send(answer, yes) });
        return { title, body: null, actions: [yes, stopBtn(noLabel)] };
      };

      let spec;
      switch (q.kind) {
        case "low_fit":
          spec = yesNo("Low fit for this role", "Tailor anyway", { continue: true });
          break;
        case "unclear_cv":
          spec = yesNo("Please confirm your CV was read correctly", "Looks right, continue", { confirmed: true });
          break;
        case "approve": {
          const result = view.result;
          const approve = button("Approve & start mock interview", { variant: "primary", onclick: () => send({ approved: true }, approve) });
          const finish = button("Finish without interview", { variant: "secondary", onclick: () => send({ approved: false }, finish) });
          spec = {
            title: "Review your tailored CV",
            badge: result && result.match_score !== null ? matchBadge(result) : null,
            body: result ? h("div", { class: "approve-preview" }, views.cvPreview(result)) : null,
            actions: [approve, finish],
          };
          break;
        }
        case "not_a_job":
        case "fix_input": {
          const area = h("textarea", { class: "textarea textarea--answer", "aria-label": "Corrected job description", placeholder: "Paste the full job description…" });
          area.value = store.jobText;
          const use = button("Use this job description", {
            variant: "primary",
            onclick: () => { if (area.value.trim()) { store.jobText = area.value; send({ job_text: area.value }, use); } },
          });
          spec = {
            title: q.kind === "not_a_job" ? "This doesn’t look like a job post" : "The input needs a fix",
            body: area,
            actions: [use, button("Upload a different CV", { variant: "secondary", onclick: () => startOver() }), stopBtn("Stop")],
          };
          break;
        }
        case "interview_answer":
        case "interview_follow_up": {
          const area = h("textarea", { class: "textarea textarea--answer", "aria-label": "Your answer", placeholder: "Answer as you would in the interview. Use a concrete example: situation, action, result." });
          const submit = button("Submit answer", {
            variant: "primary",
            onclick: () => { if (area.value.trim()) send({ answer: area.value.trim() }, submit); else area.focus(); },
          });
          area.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); submit.click(); } });
          const total = Number(q.total) || 0;
          const index = Number(q.index) || 0;
          spec = {
            eyebrow: q.kind === "interview_follow_up" ? "Mock interview · Follow-up" : "Mock interview",
            progress: total ? { index, total } : null,
            prompt: q.text,
            body: area,
            actions: [submit, stopBtn("End interview"), h("span", { class: "spacer" }),
              h("span", { class: "kbd-hint" }, h("kbd", { text: "Ctrl" }), " + ", h("kbd", { text: "Enter" }), " to submit")],
          };
          break;
        }
        default:
          spec = { title: "Your input is needed", actions: [stopBtn("Stop")] };
      }

      const card = h("article", { class: "card question", "aria-live": "polite" },
        h("div", { class: "question__meta" },
          h("p", { class: "eyebrow", text: spec.eyebrow || "Decision needed" }),
          spec.progress ? h("span", { class: "question__progress", text: `Question ${spec.progress.index} of ${spec.progress.total}` }) : spec.badge || null),
        spec.progress ? h("div", { class: "progress", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": String(spec.progress.total), "aria-valuenow": String(spec.progress.index) },
          h("div", { class: "progress__bar", style: `width:${Math.round(((spec.progress.index - 1) / spec.progress.total) * 100)}%` })) : null,
        spec.prompt ? h("p", { class: "question__text question__text--prompt", text: spec.prompt })
          : h("h3", { class: "question__title", text: spec.title }),
        spec.prompt ? null : h("p", { class: "question__text", text: q.text }),
        spec.body ? h("div", { class: "question__body" }, spec.body) : null,
        inlineError,
        h("div", { class: "question__actions" }, spec.actions));
      return card;
    },

    results() {
      const view = store.session;
      const slot = $("results-slot");
      const result = view && view.result;
      if (!result) {
        slot.replaceChildren(h("div", { class: "card ended" },
          h("h2", { text: "Session ended" }),
          h("p", { text: "The session ended before a tailored CV was written." }),
          button("Start a new session", { variant: "primary", icon: ICON.restart, onclick: () => startOver({ keepInputs: false }) })));
        return;
      }
      const id = view.session_id;
      const fit = result.fit_score;
      const lowFit = fit !== null && fit < store.config.min_fit_score;
      const turns = result.interview || [];
      const scored = turns.filter((t) => t.score !== null);
      const avg = scored.length ? scored.reduce((s, t) => s + t.score, 0) / scored.length : null;

      const downloads = h("div", { class: "downloads" },
        h("a", { class: "btn btn--primary btn--lg", href: api.downloadUrl(id, "docx"), download: "" },
          svg(ICON.download), h("span", { class: "btn__label", text: "Download Tailored CV (.docx)" })),
        result.pdf_available ? h("a", { class: "btn btn--secondary", href: api.downloadUrl(id, "pdf"), download: "" },
          svg(ICON.download), h("span", { class: "btn__label", text: "Download PDF" })) : null);

      const summary = h("section", { class: "card summary", "aria-label": "Summary" },
        gauge(fit),
        h("div", {},
          h("p", { class: "eyebrow", text: result.approved ? "Tailored CV approved" : "Tailored CV ready" }),
          h("h2", { class: "summary__title", text: lowFit ? "A stretch role, tailored with care" : "Your CV is tailored to the role" }),
          h("div", { class: "stats" },
            stat(round(result.match_score), "Match Score", result.match_score !== null ? matchBadge(result) : null),
            stat(String(result.gap.matched.length + result.gap.partial.length), `of ${result.gap.matched.length + result.gap.partial.length + result.gap.missing.length} skills covered`),
            stat(String(result.rounds), result.rounds === 1 ? "writing round" : "writing rounds"),
            avg !== null ? stat(`${avg.toFixed(1)}/5`, "Interview average") : null)),
        downloads);

      const skills = h("section", { class: "card panel", "aria-label": "Skill fit" },
        h("h3", { class: "panel__title", text: "Skill fit" }),
        h("p", { class: "panel__sub", text: "The job’s requirements compared with your CV." }),
        pillGroup("Matched", result.gap.matched, "matched"),
        pillGroup("Partial", result.gap.partial, "partial"),
        pillGroup("Missing", result.gap.missing, "missing"));

      const side = h("div", {}, skills, turns.length ? interviewPanel(turns) : null);
      const preview = h("section", { "aria-label": "Tailored CV preview" },
        h("div", { class: "preview-head" },
          h("h3", { class: "panel__title", text: "Tailored CV preview" }),
          h("span", { class: "badge badge--neutral", text: `Version ${result.draft.version}` })),
        views.cvPreview(result));

      slot.replaceChildren(
        summary,
        h("div", { class: "results-grid" }, side, preview),
        h("div", { class: "results-footer" },
          button("Start a new session", { variant: "secondary", icon: ICON.restart, onclick: () => startOver({ keepInputs: false }) })));
      requestAnimationFrame(() => {
        const ring = slot.querySelector(".gauge__value");
        if (ring) ring.style.strokeDashoffset = ring.dataset.target;
      });
    },

    cvPreview(result) {
      const d = result.draft;
      const c = result.contact || {};
      const contactLine = [c.email, c.phone, c.location, ...(c.links || [])].filter(Boolean).join("  |  ");
      const section = (title, ...children) => h("section", { class: "cv__section" },
        h("h4", { class: "cv__section-title", text: title }), children);
      const bullets = (items) => (items && items.length
        ? h("ul", { class: "cv__bullets" }, items.map((b) => h("li", { text: b.text }))) : null);
      const entryHead = (title, detail, date) => h("div", { class: "cv__entry-head" },
        h("span", { class: "cv__entry-title" }, title, detail ? h("span", { class: "cv__entry-detail", text: ` – ${detail}` }) : null),
        date ? h("span", { class: "cv__date", text: date }) : null);

      return h("article", { class: "paper cv" },
        h("h3", { class: "cv__name", text: c.name || "Your Name" }),
        d.headline ? h("p", { class: "cv__headline", text: d.headline }) : null,
        h("p", { class: "cv__contact", text: contactLine || " " }),
        d.summary && d.summary.text.trim() ? section("Professional Summary", h("p", { text: d.summary.text })) : null,
        d.technical_skills.length ? section("Technical Skills", d.technical_skills.map((g) =>
          h("p", { class: "cv__skill-line" }, g.category ? h("b", { text: `${g.category}: ` }) : null, g.skills.join(", ")))) : null,
        d.experience.length ? section("Professional Experience", d.experience.map((r) =>
          h("div", { class: "cv__entry" }, entryHead(r.title, r.organization, r.date_range), bullets(r.bullets)))) : null,
        d.projects.length ? section("Projects", d.projects.map((p) =>
          h("div", { class: "cv__entry" },
            entryHead(p.title, p.organization, p.date_range),
            p.tech_stack.length ? h("p", { class: "cv__tech", text: p.tech_stack.join(", ") }) : null,
            bullets(p.bullets),
            p.links.length ? h("p", { class: "cv__links", text: p.links.join("  |  ") }) : null))) : null,
        d.education.length ? section("Education", d.education.map((e) =>
          h("div", { class: "cv__entry" }, entryHead(e.degree, e.institution, fmtRange(e.start, e.end))))) : null,
        d.certifications.length ? section("Certifications & Licenses", d.certifications.map((cert) =>
          h("div", { class: "cv__entry" }, entryHead(cert.name, cert.issuer, fmtDate(cert.date))))) : null);
    },
  };

  // ------------------------------------------------------------------ result widgets
  function gauge(score) {
    const r = 52, circumference = 2 * Math.PI * r;
    const value = score === null || score === undefined ? 0 : Math.max(0, Math.min(100, score));
    const ns = "http://www.w3.org/2000/svg";
    const ring = document.createElementNS(ns, "svg");
    ring.setAttribute("viewBox", "0 0 128 128");
    ring.setAttribute("aria-hidden", "true");
    const track = document.createElementNS(ns, "circle");
    const arc = document.createElementNS(ns, "circle");
    for (const c of [track, arc]) { c.setAttribute("cx", "64"); c.setAttribute("cy", "64"); c.setAttribute("r", String(r)); }
    track.setAttribute("class", "gauge__track");
    arc.setAttribute("class", "gauge__value");
    arc.style.strokeDasharray = String(circumference);
    arc.style.strokeDashoffset = String(circumference);
    arc.dataset.target = String(circumference * (1 - value / 100));
    ring.append(track, arc);
    return h("div", { class: "gauge", role: "img", "aria-label": `Fit score ${round(score)} out of 100` },
      ring,
      h("div", { class: "gauge__label" },
        h("span", { class: "gauge__number", text: String(round(score)) }),
        h("span", { class: "gauge__caption", text: "Fit score" })));
  }

  function stat(value, label, extra) {
    return h("div", { class: "stat" },
      h("span", { class: "stat__value" }, value, extra ? " " : null, extra),
      h("span", { class: "stat__label", text: label }));
  }

  function matchBadge(result) {
    const pass = result.match_score >= store.config.critic_pass_threshold && result.passed !== false;
    return h("span", { class: `badge ${pass ? "badge--ok" : "badge--warn"}`, text: pass ? "Passed review" : "Below target" });
  }

  function pillGroup(name, skills, kind) {
    return h("div", { class: "skill-group" },
      h("div", { class: "skill-group__head" },
        h("span", { class: "skill-group__name", text: name }),
        h("span", { class: "skill-group__count", text: String(skills.length) })),
      skills.length ? h("div", { class: "pills" }, skills.map((s) => h("span", { class: `pill pill--${kind}`, text: s })))
        : h("p", { class: "empty", text: "None" }));
  }

  function interviewPanel(turns) {
    return h("section", { class: "card panel", "aria-label": "Mock interview feedback" },
      h("h3", { class: "panel__title", text: "Mock interview feedback" }),
      h("p", { class: "panel__sub", text: "Scores out of 5: relevance, depth, structure and evidence." }),
      turns.map((t, i) => h("details", { class: "interview-turn", open: i === 0 ? true : null },
        h("summary", {},
          h("span", { class: "interview-turn__q", text: t.question }),
          t.score !== null ? h("span", { class: `badge ${t.score >= 4 ? "badge--ok" : t.score >= 3 ? "badge--neutral" : "badge--warn"}`, text: `${t.score.toFixed(1)}/5` })
            : h("span", { class: "badge badge--neutral", text: "Skipped" })),
        h("div", { class: "interview-turn__body" },
          t.answer ? h("div", {}, h("h4", { text: "Your answer" }), h("p", { text: t.answer })) : null,
          t.feedback ? h("div", {}, h("h4", { text: "Feedback" }), h("p", { text: t.feedback })) : null,
          t.better_answer_outline.length ? h("div", {}, h("h4", { text: "A stronger answer covers" }),
            h("ul", {}, t.better_answer_outline.map((line) => h("li", { text: line })))) : null))));
  }

  // ------------------------------------------------------------------ input wiring
  function chooseFile(file) {
    if (!file) return;
    const ext = extOf(file.name);
    const maxBytes = store.config.max_upload_mb * 1024 * 1024;
    if (!ACCEPTED.includes(ext)) return inputError("Unsupported file", "Upload your CV as a .pdf or .docx file.");
    if (file.size > maxBytes) return inputError("File too large", `The CV must be ${store.config.max_upload_mb} MB or smaller.`);
    if (file.size === 0) return inputError("Empty file", "The selected file is empty.");
    clearInputError();
    store.file = file;
    render();
  }

  let inputErrorTimer = null;
  function inputError(title, message) {
    // a validation problem keeps the user in IDLE: a warning banner, not the ERROR state
    const box = $("alert");
    box.classList.add("alert--warn");
    box.hidden = false;
    $("alert-title").textContent = title;
    $("alert-message").textContent = message;
    $("alert-actions").replaceChildren(button("Dismiss", { variant: "ghost", size: "sm", onclick: clearInputError }));
    clearTimeout(inputErrorTimer);
    inputErrorTimer = setTimeout(clearInputError, 8000);
  }
  function clearInputError() {
    clearTimeout(inputErrorTimer);
    $("alert").classList.remove("alert--warn");
    if (store.ui !== UI.ERROR) $("alert").hidden = true;
  }

  async function submit(event) {
    event.preventDefault();
    if (store.ui !== UI.IDLE || !store.file || !store.jobText.trim()) return;
    clearInputError();
    const btn = $("analyze-btn");
    setLoading(btn, true);
    try {
      const view = await api.start(store.file, store.jobText, store.name.trim());
      setLoading(btn, false);
      store.session = null;
      transition(UI.RUNNING, { session: view, error: null });
      applySessionView(view);
    } catch (error) {
      setLoading(btn, false);
      if (error.status === 400 || error.status === 413) inputError("Please check your input", error.message);
      else fail(error.status === 503 ? "The server is not ready" : "Could not start the session", error.message);
      render();
    }
  }

  function wireInput() {
    const zone = $("dropzone");
    const fileInput = $("cv-input");
    fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
    ["dragenter", "dragover"].forEach((type) => zone.addEventListener(type, (e) => {
      e.preventDefault(); zone.classList.add("is-over");
    }));
    ["dragleave", "drop"].forEach((type) => zone.addEventListener(type, (e) => {
      e.preventDefault(); zone.classList.remove("is-over");
    }));
    zone.addEventListener("drop", (e) => chooseFile(e.dataTransfer.files[0]));
    // a file dropped outside the zone must not navigate away from the app
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", (e) => e.preventDefault());

    $("file-remove").addEventListener("click", () => { store.file = null; fileInput.value = ""; render(); });
    $("job-input").addEventListener("input", (e) => { store.jobText = e.target.value; views.input(); });
    $("name-input").addEventListener("input", (e) => { store.name = e.target.value; });
    $("input-form").addEventListener("submit", submit);
    $("cancel-btn").addEventListener("click", () => {
      if (store.ui === UI.RUNNING && !window.confirm("Leave this session? Its progress will be lost.")) return;
      startOver();
    });
  }

  // ------------------------------------------------------------------ boot
  async function boot() {
    wireInput();
    render();
    try {
      store.config = { ...store.config, ...(await api.config()) };
      render();
    } catch { /* defaults are fine */ }
    try {
      const health = await api.health();
      const pill = $("health");
      pill.hidden = false;
      pill.classList.toggle("health--warn", !health.groq_key_configured);
      pill.textContent = health.groq_key_configured ? "Groq API key set" : "GROQ_API_KEY missing";
      pill.title = health.groq_key_configured ? "The server has a Groq API key." : "Add GROQ_API_KEY to .env and restart the server.";
    } catch { /* the first real request will show the error */ }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
