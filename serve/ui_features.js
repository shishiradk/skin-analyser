/* Skin Analyser - features layered on the test page (serve/ui.html).
 *
 *   live capture guide   camera preview -> POST /v2/precheck ~1.5x a second -> one hint + oval
 *   progress tracking    opt-in subject id on this device, diary tags, trends vs noise band
 *   routine              AM/PM routine and ingredients from the scan, with the reason for each
 *   skin questions       three optional answers that choose the moisturiser (serve/skin_quiz.py)
 *   ingredient check     paste a product's INCI list, checked against this scan
 *   report               download a self-contained HTML report of this scan
 *
 * ui.html announces what happened through "skin:*" events; nothing here reaches into its code.
 */
"use strict";
(function () {
  var $ = function (id) { return document.getElementById(id); };
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function apiHeaders(extra) {
    var h = extra || {};
    try { var k = sessionStorage.getItem("skin_api_key"); if (k) h["X-API-Key"] = k; } catch (e) {}
    return h;
  }
  function store(k, v) { try { if (v === undefined) return localStorage.getItem(k); if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch (e) {} return null; }

  /* ------------------------------------------------------------------ styles */
  var css = [
    ".guide{position:absolute;inset:0;pointer-events:none;display:flex;flex-direction:column;align-items:center;justify-content:space-between;padding:14px}",
    ".guide-oval{position:absolute;left:50%;top:47%;width:58%;aspect-ratio:3/4;transform:translate(-50%,-50%);border-radius:50%;",
    "  border:3px dashed rgba(255,255,255,.75);box-shadow:0 0 0 9999px rgba(0,0,0,.28);transition:border-color .2s}",
    ".guide-oval.ready{border-style:solid;border-color:#4bd18a}",
    ".guide-oval.warn{border-color:#ffc35c}",
    ".guide-hint{position:absolute;bottom:14px;left:50%;transform:translateX(-50%);max-width:88%;text-align:center;",
    "  background:rgba(10,12,16,.78);color:#fff;font-size:14px;font-weight:600;padding:8px 14px;border-radius:99px}",
    ".guide-hint.ready{background:rgba(31,138,84,.92)}",
    ".shutter.ready{border-color:#4bd18a;box-shadow:0 0 0 4px rgba(75,209,138,.25)}",
    ".trk{border-top:1px solid var(--border);padding-top:12px;display:flex;flex-direction:column;gap:10px}",
    ".trk label{display:flex;gap:10px;align-items:flex-start;font-size:13.5px;cursor:pointer}",
    ".trk input[type=checkbox]{width:18px;height:18px;margin-top:2px;accent-color:var(--accent)}",
    ".tags{display:flex;flex-wrap:wrap;gap:6px}",
    ".tagbtn{border:1px solid var(--border-strong);background:var(--surface);color:var(--text-2);border-radius:99px;",
    "  font:inherit;font-size:12.5px;padding:5px 11px;cursor:pointer;min-height:32px}",
    ".tagbtn[aria-pressed=true]{background:var(--accent-soft);border-color:var(--accent);color:var(--accent);font-weight:600}",
    ".xcard{background:var(--surface);border:1px solid var(--border);border-radius:var(--r);padding:15px;box-shadow:var(--shadow)}",
    ".xcard h3{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--text-3);font-weight:700;margin-bottom:10px}",
    ".rt{display:grid;grid-template-columns:1fr 1fr;gap:12px}",
    "@media (max-width:520px){.rt{grid-template-columns:1fr}}",
    ".rt ol{margin:6px 0 0;padding-left:20px;font-size:13.5px;display:flex;flex-direction:column;gap:5px}",
    ".rt .when{display:block;font-size:12px;color:var(--text-3)}",
    ".ing{border-top:1px solid var(--border);padding:10px 0;font-size:13.5px}",
    ".ing:first-child{border-top:0}",
    ".ing .why{font-size:12.5px;color:var(--text-2);margin-top:2px}",
    ".ing .caut{font-size:12px;color:var(--warn);margin-top:3px}",
    ".ev{display:inline-flex;height:19px;align-items:center;padding:0 7px;border-radius:6px;font-size:10.5px;font-weight:700;",
    "  letter-spacing:.03em;text-transform:uppercase;margin-left:6px;background:var(--surface-3);color:var(--text-3)}",
    ".ev.strong{background:var(--pass-soft);color:var(--pass)} .ev.moderate{background:var(--accent-soft);color:var(--accent)}",
    ".trend{display:grid;grid-template-columns:1fr auto;gap:4px 10px;align-items:center;padding:10px 0;border-top:1px solid var(--border)}",
    ".trend:first-of-type{border-top:0}",
    ".trend .nm{font-weight:600;font-size:13.5px}",
    ".trend svg{grid-column:1/-1;width:100%;height:64px;display:block}",
    ".delta{font-family:var(--mono);font-size:12px;padding:2px 8px;border-radius:99px;background:var(--surface-3);color:var(--text-2)}",
    ".delta.better{background:var(--pass-soft);color:var(--pass)} .delta.worse{background:var(--fail-soft);color:var(--fail)}",
    ".quiz-q{border:0;margin:14px 0 0;padding:0;min-width:0}",
    ".quiz-q legend{padding:0;margin-bottom:8px;font-size:14px;font-weight:600}",
    ".pick{position:relative;display:inline-flex}",
    ".pick input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:pointer}",
    ".pick .tagbtn{display:inline-flex;align-items:center;min-height:44px;padding:0 17px;font-size:13.5px}",
    ".pick input:checked+.tagbtn{background:var(--accent-soft);border-color:var(--accent);color:var(--accent);font-weight:600}",
    ".pick input:focus-visible+.tagbtn{outline:3px solid var(--accent);outline-offset:2px}",
    /* high-contrast mode drops our colours, so a chosen button takes the system's own */
    "@media (forced-colors:active){.pick input:checked+.tagbtn,.tagbtn[aria-pressed=true]{forced-color-adjust:none;",
    "  background:Highlight;color:HighlightText;border-color:Highlight}}",
    ".xcard textarea{width:100%;min-height:84px;border:1px solid var(--border-strong);border-radius:10px;padding:10px;",
    "  font:13px/1.45 var(--mono);background:var(--surface-2);color:var(--text);resize:vertical}",
    ".flag{font-size:13px;padding:8px 10px;border-radius:9px;margin-top:8px}",
    ".flag.caution{background:var(--warn-soft);color:var(--warn)} .flag.info{background:var(--surface-2);color:var(--text-2)}",
    ".flag.good{background:var(--pass-soft);color:var(--pass)}"
  ].join("\n");
  var st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);

  /* ------------------------------------------------------------------ live guide */
  var guide = { on: false, timer: null, busy: false, video: null, canvas: document.createElement("canvas"), dead: false };

  function setHint(text, mode) {
    var h = $("guide-hint"), o = $("guide-oval"), s = $("shoot");
    if (!h || !o) return;
    h.textContent = text;
    h.classList.toggle("ready", mode === "ready");
    o.classList.toggle("ready", mode === "ready");
    o.classList.toggle("warn", mode === "warn");
    if (s) s.classList.toggle("ready", mode === "ready");
  }

  function tick() {
    if (!guide.on || guide.busy || guide.dead) return;
    var v = guide.video;
    if (!v || !v.videoWidth) { schedule(400); return; }
    var W = v.videoWidth, H = v.videoHeight, k = 480 / Math.max(W, H);
    var c = guide.canvas; c.width = Math.round(W * k); c.height = Math.round(H * k);
    c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);   /* unmirrored, like the shot */
    guide.busy = true;
    c.toBlob(function (blob) {
      if (!blob || !guide.on) { guide.busy = false; return; }
      var fd = new FormData();
      fd.append("file", blob, "preview.jpg");
      fd.append("source_long_side", String(Math.max(W, H)));
      fetch("/v2/precheck", { method: "POST", body: fd, headers: apiHeaders() }).then(function (r) {
        if (r.status === 404) { guide.dead = true; hideGuide(); return null; }   /* older server */
        if (r.status === 429) { schedule(3000); return null; }
        return r.ok ? r.json() : null;
      }).then(function (g) {
        guide.busy = false;
        if (!g || !guide.on) { if (guide.on) schedule(1500); return; }
        setHint(g.hint || "", g.ready ? "ready" : (g.ids && g.ids[0] === "face" ? "" : "warn"));
        schedule(650);
      }).catch(function () { guide.busy = false; schedule(2000); });
    }, "image/jpeg", 0.7);
  }
  function schedule(ms) { clearTimeout(guide.timer); if (guide.on) guide.timer = setTimeout(tick, ms); }
  function hideGuide() { var g = $("guide"); if (g) g.classList.add("hidden"); var s = $("shoot"); if (s) s.classList.remove("ready"); }

  document.addEventListener("skin:camera-start", function (e) {
    /* The page has its own on-device guide: without the #guide overlay, send no frames. */
    if (guide.dead || !$("guide")) return;
    guide.on = true; guide.video = e.detail.video;
    var g = $("guide"); if (g) g.classList.remove("hidden");
    setHint("Bring your face into the oval", "");
    schedule(300);
  });
  document.addEventListener("skin:camera-stop", function () {
    guide.on = false; clearTimeout(guide.timer); hideGuide();
  });

  /* ------------------------------------------------------------------ tracking opt-in */
  var TAGS = [["poor_sleep", "Poor sleep"], ["stress", "Stress"], ["new_product", "New product"],
              ["period", "Period"], ["travel", "Travel"], ["diet_change", "Diet change"],
              ["sun_exposure", "Lots of sun"], ["exercise", "Exercise"]];
  var picked = {};

  function subjectId(create) {
    var id = store("skin_subject");
    if (!id && create) {
      var a = new Uint8Array(12);
      (window.crypto || window.msCrypto).getRandomValues(a);
      id = "dev-" + Array.prototype.map.call(a, function (b) { return ("0" + b.toString(16)).slice(-2); }).join("");
      store("skin_subject", id);
    }
    return id;
  }
  /* false when the server keeps no subject history (it then refuses scans with a subject_id) */
  var historyOn = !(window.SKIN_FEATURES && window.SKIN_FEATURES.history === false);
  function tracking() { return historyOn && store("skin_track") === "1"; }

  function renderTrackBox() {
    var box = $("track-box"); if (!box || !historyOn) return;
    var on = tracking();
    box.innerHTML = '<div class="trk"><label><input type="checkbox" id="trk-on"' + (on ? " checked" : "") + '>' +
      '<span><b>Track my progress on this device</b><br><span class="tiny muted">Saves the scores (never the photo) ' +
      'under a random id kept in this browser, so you can see change over time. You can export or delete them any time.</span></span></label>' +
      '<div id="trk-tags" class="' + (on ? "" : "hidden") + '"><p class="tiny muted" style="margin-bottom:6px">Anything different lately? (optional)</p>' +
      '<div class="tags">' + TAGS.map(function (t) {
        return '<button type="button" class="tagbtn" data-tag="' + t[0] + '" aria-pressed="' + (picked[t[0]] ? "true" : "false") + '">' + esc(t[1]) + '</button>';
      }).join("") + '</div></div></div>';
    $("trk-on").addEventListener("change", function () {
      store("skin_track", this.checked ? "1" : null);
      if (this.checked) subjectId(true);
      $("trk-tags").classList.toggle("hidden", !this.checked);
    });
    Array.prototype.forEach.call(box.querySelectorAll(".tagbtn"), function (b) {
      b.addEventListener("click", function () {
        var t = b.getAttribute("data-tag"); picked[t] = !picked[t];
        b.setAttribute("aria-pressed", picked[t] ? "true" : "false");
      });
    });
  }
  renderTrackBox();

  /* The answers live only in this page's memory. A new photo may be of someone else, so it
     starts without them; "Run again" sends them with the scan. `answers` is what is ticked now,
     `used` is what the routine on screen was built from. */
  var quiz = window.SKIN_QUIZ, answers = {}, used = {};
  document.addEventListener("skin:photo", function () { answers = {}; });

  document.addEventListener("skin:submit", function (e) {
    last = null;                                 /* late replies about the old result are ignored */
    used = Object.assign({}, answers);
    if (Object.keys(used).length) e.detail.form.append("skin_answers", JSON.stringify(used));
    if (!tracking()) return;
    e.detail.form.append("subject_id", subjectId(true));
    var tags = Object.keys(picked).filter(function (k) { return picked[k]; });
    if (tags.length) e.detail.form.append("tags", tags.join(","));
  });

  /* ------------------------------------------------------------------ results extras */
  var last = null;

  document.addEventListener("skin:reset", function () {
    var x = $("extras"); if (x) x.innerHTML = ""; last = null; picked = {}; renderTrackBox();
  });

  document.addEventListener("skin:result", function (e) {
    last = e.detail;
    var x = $("extras"); if (!x) return;
    x.innerHTML =
      '<h2 style="margin:22px 0 9px">Your routine</h2>' +
      (quiz && last.recommendations && last.recommendations.status === "ok" ? '<form class="xcard" id="x-quiz" style="margin-bottom:14px"></form>' : '') +
      '<div class="stack" id="x-routine"></div>' +
      (tracking() ? '<h2 style="margin:22px 0 9px">Progress</h2><div class="xcard" id="x-progress"><p class="tiny muted">Loading your history...</p></div>' : '') +
      '<h2 style="margin:22px 0 9px">Check a product</h2><div class="xcard" id="x-ing"></div>' +
      '<div class="row" style="margin-top:14px"><button class="btn ghost small" id="x-report">Download report</button></div>';
    renderQuiz();
    renderRoutine(last.recommendations);
    renderIngredientBox();
    $("x-report").addEventListener("click", downloadReport);
    if (tracking()) loadProgress();
    picked = {}; renderTrackBox();
  });

  /* ---- skin questions ---- */
  function quizStatus() {
    if (JSON.stringify(answers) !== JSON.stringify(used)) return "Press \u201cUpdate my routine\u201d to use your new answers.";
    var r = last.recommendations, s = r && r.skin_type; if (!s) return "";
    if (s.label) return "The routine below is for " + s.label + " skin, because " + s.because + ".";
    return "Your answers do not point to one skin type, so the routine below " +
      (r.ingredients.some(function (i) { return i.from_metric === s.source; }) ? "only uses that your skin feels tight."
                                                                               : "does not depend on one.");
  }
  function renderQuiz() {
    var el = $("x-quiz"); if (!el) return;
    el.innerHTML = '<h3>Fit it to your skin</h3><p class="tiny muted">Optional. A photo cannot show how your skin ' +
      'feels, so your answers choose the moisturiser.</p>' +
      quiz.questions.map(function (q) {
        return '<fieldset class="quiz-q"><legend>' + esc(q.text) + '</legend><div class="tags">' +
          [["yes", "Yes"], ["no", "No"], ["not_sure", "Not sure"]].map(function (a) {
            return '<label class="pick"><input type="radio" name="' + esc(q.id) + '" value="' + a[0] + '"' +
              (answers[q.id] === a[0] ? " checked" : "") + '><span class="tagbtn">' + a[1] + '</span></label>';
          }).join("") + '</div></fieldset>';
      }).join("") +
      '<button class="btn small" id="quiz-go" style="margin-top:16px">Update my routine</button>' +
      '<p id="quiz-status" role="status" style="font-size:13.5px;margin-top:10px">' + esc(quizStatus()) + '</p>' +
      '<p class="note">' + esc(quiz.note) + ' Your answers are not saved.</p>';
    el.addEventListener("change", function (e) {
      answers[e.target.name] = e.target.value;
      $("quiz-status").textContent = quizStatus();
    });
    el.addEventListener("submit", function (e) {
      e.preventDefault();
      var btn = $("quiz-go"), out = $("quiz-status"), scan = last, sent = Object.assign({}, answers);
      if (!Object.keys(answers).length) { out.textContent = "Choose at least one answer first."; return; }
      btn.disabled = true; out.textContent = "Updating your routine...";
      fetch("/v2/routine", {
        method: "POST", headers: apiHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ scan_id: scan.scan_id, skin_answers: sent })
      }).then(function (r) {
        if (r.ok) return r.json();
        throw new Error(r.status === 404 ? "This scan has expired. Press \u201cRun again\u201d below to use your answers."
          : r.status === 429 ? "Too many requests. Wait a minute, then try again."
          : "The routine could not be updated. Try again in a moment.");
      }, function () { throw new Error("Could not reach the server, so your routine has not changed."); }).then(function (d) {
        if (last !== scan) return;                 /* a new scan started meanwhile */
        last.recommendations = d.recommendations; used = sent;
        renderRoutine(d.recommendations);
        out.textContent = quizStatus();
      }).catch(function (err) { out.textContent = err.message; }).then(function () {
        btn.disabled = false;
        /* the browser drops the focus of a disabled button; give it back unless it has moved on */
        if (document.activeElement === document.body) btn.focus({ preventScroll: true });
      });
    });
  }

  function evidence(ev) { return '<span class="ev ' + esc(ev) + '">' + esc(ev) + '</span>'; }

  function renderRoutine(r) {
    var el = $("x-routine"); if (!el) return;
    if (!r) { el.innerHTML = '<div class="xcard"><p class="tiny muted">This server did not return routine suggestions.</p></div>'; return; }
    if (r.status === "retake") {
      el.innerHTML = '<div class="banner amber"><svg><use href="#i-warn"/></svg><div><b>No routine from this photo</b>' + esc(r.message) + '</div></div>';
      return;
    }
    if (r.status !== "ok") { el.innerHTML = '<div class="xcard"><p class="tiny muted">Routine suggestions are unavailable right now.</p></div>'; return; }
    var h = "";
    if (r.refer) h += '<div class="banner red"><svg><use href="#i-warn"/></svg><div><b>Worth seeing a dermatologist</b>' + esc(r.refer) + '</div></div>';
    function list(steps) {
      return '<ol>' + steps.map(function (s) {
        return '<li>' + esc(s.name) + (s.when ? '<span class="when">' + esc(s.when) + '</span>' : '') + '</li>';
      }).join("") + '</ol>';
    }
    h += '<div class="xcard"><h3>Morning and night</h3><div class="rt"><div><b>Morning</b>' + list(r.routine.am) +
         '</div><div><b>Night</b>' + list(r.routine.pm) + '</div></div></div>';
    h += '<div class="xcard"><h3>Why each step</h3>' + r.ingredients.map(function (i) {
      return '<div class="ing"><b>' + esc(i.name) + '</b>' + evidence(i.evidence) +
        '<p class="why">' + esc(i.role) + '. <span class="muted">Because: ' + esc(i.because) + '.</span></p>' +
        (i.caution ? '<p class="caut">' + esc(i.caution) + '</p>' : '') +
        (i.note ? '<p class="caut">' + esc(i.note) + '</p>' : '') + '</div>';
    }).join("") +
      (r.not_used && r.not_used.length ? '<p class="note">Not used for this routine: ' + r.not_used.map(function (n) {
        return esc(n.metric.replace(/_/g, " ")) + ' (' + esc(n.reason) + ')';
      }).join("; ") + '.</p>' : '') +
      (r.products && r.products.length ? '<p class="note"><b style="display:inline">Products from ' + esc(r.product_source) +
        ':</b> ' + r.products.map(function (p) { return esc(p.name) + (p.placeholder ? " (placeholder)" : ""); }).join(", ") + '</p>' : '') +
      '<p class="note">' + esc(r.disclaimer) + ' Evidence labels describe each ingredient in general, not a test of this routine.</p></div>';
    el.innerHTML = h;
  }

  /* ---- ingredient check ---- */
  function renderIngredientBox() {
    var el = $("x-ing"); if (!el) return;
    el.innerHTML = '<p class="tiny muted" style="margin-bottom:8px">Paste the ingredient list from a product label. ' +
      'It is checked against this scan, your answers above and, if you add it, what you already use.</p>' +
      '<textarea id="ing-text" placeholder="Aqua, Glycerin, Niacinamide, Salicylic Acid, ..."></textarea>' +
      '<details style="margin-top:8px"><summary class="tiny muted" style="cursor:pointer">Add what you already use (optional)</summary>' +
      '<textarea id="ing-routine" style="margin-top:6px" placeholder="e.g. Retinol serum: Aqua, Retinol, ..."></textarea></details>' +
      '<button class="btn small" id="ing-go" style="margin-top:10px">Check ingredients</button><div id="ing-out"></div>';
    $("ing-go").addEventListener("click", function () {
      var t = $("ing-text").value.trim(); if (!t) return;
      var btn = this; btn.disabled = true;
      fetch("/v2/ingredients/check", {
        method: "POST", headers: apiHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ ingredients: t, routine: $("ing-routine").value, scan_id: last && last.scan_id, skin_answers: used })
      }).then(function (r) { return r.json().then(function (d) { return { ok: r.ok, d: d }; }); }).then(function (r) {
        btn.disabled = false;
        var o = $("ing-out");
        if (!r.ok) { o.innerHTML = '<p class="flag caution">' + esc((r.d && r.d.detail) || "Check failed") + '</p>'; return; }
        var d = r.d, h = "";
        (d.flags || []).forEach(function (f) { h += '<p class="flag ' + esc(f.level) + '">' + esc(f.message) + '</p>'; });
        (d.good || []).forEach(function (g) { h += '<p class="flag good">' + esc(g.message) + '</p>'; });
        if (!h) h = '<p class="flag info">Nothing in this list matched a common caution for your scan.</p>';
        var found = Object.keys(d.found || {});
        h += '<p class="note">' + (found.length ? 'Recognised: ' + esc(found.join(", ").replace(/_/g, " ")) + '. ' : '') +
          esc(d.basis) + '.' + (d.scan_used ? '' : ' Your scan was not used (no usable result to compare with).') + '</p>';
        o.innerHTML = h;
      }).catch(function () { btn.disabled = false; $("ing-out").innerHTML = '<p class="flag caution">Could not reach the server.</p>'; });
    });
  }

  /* ---- progress ---- */
  function spark(points, lo, hi) {
    var W = 300, H = 64, pad = 6;
    if (points.length < 2) return '<svg viewBox="0 0 300 64" role="img" aria-label="Not enough scans yet"><text x="6" y="36" fill="var(--text-3)" font-size="12">One more usable scan draws a trend line</text></svg>';
    var t0 = points[0][0], t1 = points[points.length - 1][0], dt = Math.max(1, t1 - t0);
    var span = Math.max(1e-6, hi - lo);
    var xy = points.map(function (p) {
      return [pad + (W - 2 * pad) * (p[0] - t0) / dt, H - pad - (H - 2 * pad) * (p[1] - lo) / span];
    });
    var d = xy.map(function (p, i) { return (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1); }).join(" ");
    return '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none" role="img" aria-label="Trend">' +
      '<path d="' + d + '" fill="none" stroke="var(--accent)" stroke-width="2" vector-effect="non-scaling-stroke"/>' +
      xy.map(function (p) { return '<circle cx="' + p[0].toFixed(1) + '" cy="' + p[1].toFixed(1) + '" r="3" fill="var(--accent)"/>'; }).join("") + '</svg>';
  }
  function verdictText(c, unit) {
    if (!c) return "";
    var sign = c.delta > 0 ? "+" : "";
    var word = { better: "better", worse: "worse", within_noise: "within photo noise", higher: "higher", lower: "lower" }[c.verdict] || c.verdict;
    return '<span class="delta ' + esc(c.verdict) + '">' + sign + esc(c.delta) + unit + ' &middot; ' + esc(word) + '</span>';
  }
  function loadProgress() {
    var el = $("x-progress"), sid = subjectId(false); if (!el || !sid) return;
    fetch("/v2/subjects/" + encodeURIComponent(sid) + "/progress", { headers: apiHeaders() })
      .then(function (r) { return r.ok ? r.json() : null; }).then(function (p) {
        if (!p) { el.innerHTML = '<p class="tiny muted">History is unavailable on this server.</p>'; return; }
        var h = '<p class="tiny muted">' + p.usable_scans + ' usable scan' + (p.usable_scans === 1 ? '' : 's') +
          (p.excluded_scans ? ' &middot; ' + p.excluded_scans + ' left out because the photo failed the quality check' : '') + '</p>';
        [["acne", "", 0, 100], ["wrinkle", "", 0, 100], ["under_eye_darkness", "", 0, 100], ["age", " y", null, null]].forEach(function (m) {
          var e = p.metrics[m[0]]; if (!e || !e.points) return;
          var pts = p.timeline.filter(function (t) { return t.usable && t.values[m[0]] != null; })
            .map(function (t) { return [t.created_at, t.values[m[0]]]; });
          var vals = pts.map(function (q) { return q[1]; });
          var lo = m[2] != null ? m[2] : Math.min.apply(null, vals) - 5, hi = m[3] != null ? m[3] : Math.max.apply(null, vals) + 5;
          if (e.older_scans_not_compared) h += '<p class="tiny muted">' + esc(e.name) + ': ' + esc(e.older_scans_not_compared) +
            ' older scan' + (e.older_scans_not_compared === 1 ? ' was' : 's were') + ' scored in another way and not compared.</p>';
          h += '<div class="trend"><span class="nm">' + esc(e.name) + ' <span class="mono muted" style="font-weight:500">' +
            esc(e.latest) + m[1] + '</span></span>' + verdictText(e.change_since_previous, m[1]) + spark(pts, lo, hi) +
            (e.change_since_first ? '<span class="tiny muted" style="grid-column:1/-1">Since your first scan: ' +
              (e.change_since_first.delta > 0 ? "+" : "") + esc(e.change_since_first.delta) + m[1] + ' (' +
              esc(e.change_since_first.verdict.replace("_", " ")) + ')</span>' : '') + '</div>';
        });
        var diary = [];
        ["acne", "wrinkle", "under_eye_darkness"].forEach(function (k) {
          var dd = p.metrics[k] && p.metrics[k].diary; if (!dd) return;
          Object.keys(dd).forEach(function (t) {
            var v = dd[t];
            if (v.with_tag_mean === v.without_tag_mean) return;
            diary.push(esc(p.metrics[k].name) + ' with "' + esc(t.replace(/_/g, " ")) + '": ' + v.with_tag_mean + ' (' + v.with_tag_n +
              ' scans) vs ' + v.without_tag_mean + ' without (' + v.without_tag_n + ')');
          });
        });
        if (diary.length) h += '<p class="note"><b style="display:inline">Diary:</b> ' + diary.join("; ") + '. ' + esc(p.diary_note) + '</p>';
        h += '<p class="note">Changes smaller than the noise band count as &ldquo;within photo noise&rdquo;. Noise band: ' + esc(p.noise_source) + '.</p>' +
          '<div class="row" style="margin-top:10px"><button class="btn ghost small" id="p-export">Export my data</button>' +
          '<button class="btn ghost small" id="p-delete">Delete my data</button></div>';
        el.innerHTML = h;
        $("p-export").addEventListener("click", function () {
          fetch("/v2/subjects/" + encodeURIComponent(sid) + "/export", { headers: apiHeaders() }).then(function (r) { return r.json(); })
            .then(function (d) { save(JSON.stringify(d, null, 2), "skin-analyser-data.json", "application/json"); });
        });
        $("p-delete").addEventListener("click", function () {
          if (!window.confirm("Delete every saved score for this device? This cannot be undone.")) return;
          fetch("/v2/subjects/" + encodeURIComponent(sid), { method: "DELETE", headers: apiHeaders() }).then(function () {
            store("skin_subject", null); store("skin_track", null);
            el.innerHTML = '<p class="tiny muted">Deleted. Tracking is off for this device.</p>'; renderTrackBox();
          });
        });
      }).catch(function () { el.innerHTML = '<p class="tiny muted">Could not load your history.</p>'; });
  }

  /* ---- report ---- */
  function save(text, name, type) {
    var url = URL.createObjectURL(new Blob([text], { type: type }));
    var a = document.createElement("a"); a.href = url; a.download = name; document.body.appendChild(a); a.click();
    setTimeout(function () { URL.revokeObjectURL(url); a.remove(); }, 1000);
  }
  function downloadReport() {
    if (!last) return;
    var d = last.raw || {}, r = last.recommendations, q = d.image_quality || {}, rows = [];
    function row(k, v) { rows.push('<tr><th>' + esc(k) + '</th><td>' + v + '</td></tr>'); }
    if (d.skin_type) row("Skin type", esc(d.skin_type.label) + " (" + Math.round(d.skin_type.confidence * 100) + "% confidence)");
    if (r && r.skin_type) row("Skin type (your answers)", esc(r.skin_type.label || "not clear"));
    if (d.acne && d.acne.reader) row("Breakouts", Math.round(d.acne.score) + "/100 (" + esc(d.acne.display) + ")");
    else if (d.acne && d.acne.probabilities) {
      var o = ["mild", "moderate", "severe", "very_severe"], ex = 0;
      o.forEach(function (k, i) { ex += (d.acne.probabilities[k] || 0) * i; });
      var sc = Math.round(ex / 3 * 100), cat = ["clear to mild", "mild", "moderate", "marked"][Math.min(3, Math.floor(sc / 25))];
      row("Breakouts", sc + "/100 (" + cat + ")");
    }
    if (d.wrinkle) row("Lines", esc(d.wrinkle.label) + " &middot; " + esc(d.wrinkle.coverage_percent) + "% coverage (compared with the FFHQ dataset, not a clinical grade)");
    if (d.age) row("Perceived age", Math.round(d.age.predicted_age) + " years (typical error &plusmn;" + esc(d.age.mae_years) + ")");
    row("Photo quality", (q.usable ? "usable" : "not usable") + (typeof q.score === "number" ? " &middot; " + Math.round(q.score * 100) + "%" : ""));
    var rt = "";
    if (r && r.status === "ok") {
      rt = '<h2>Routine</h2><div class="g"><div><h3>Morning</h3><ol>' + r.routine.am.map(function (s) { return '<li>' + esc(s.name) + (s.when ? ' <i>' + esc(s.when) + '</i>' : '') + '</li>'; }).join("") +
        '</ol></div><div><h3>Night</h3><ol>' + r.routine.pm.map(function (s) { return '<li>' + esc(s.name) + (s.when ? ' <i>' + esc(s.when) + '</i>' : '') + '</li>'; }).join("") + '</ol></div></div>' +
        (r.refer ? '<p class="w">' + esc(r.refer) + '</p>' : '') +
        '<ul>' + r.ingredients.map(function (i) { return '<li><b>' + esc(i.name) + '</b> (' + esc(i.evidence) + ' evidence): ' + esc(i.role) + '. Because ' + esc(i.because) + '.' + (i.caution ? ' <span class="w">' + esc(i.caution) + '</span>' : '') + '</li>'; }).join("") + '</ul>';
    }
    var html = '<!doctype html><html><head><meta charset="utf-8"><title>Skin Analyser report</title><style>' +
      'body{font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:720px;margin:32px auto;padding:0 16px;color:#141a21}' +
      'h1{font-size:22px}h2{font-size:14px;text-transform:uppercase;letter-spacing:.06em;color:#7c8797;margin-top:28px}' +
      'table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:8px;border-bottom:1px solid #e0e4ea;vertical-align:top}' +
      'th{width:34%;color:#4d5866;font-weight:600}.g{display:grid;grid-template-columns:1fr 1fr;gap:16px}h3{font-size:14px;margin:0}' +
      'i{color:#7c8797;font-size:13px}.w{color:#9a6100}small{color:#7c8797}</style></head><body>' +
      '<h1>Skin Analyser report</h1><p><small>' + esc(new Date().toLocaleString()) + '</small></p>' +
      '<h2>Results</h2><table>' + rows.join("") + '</table>' + rt +
      '<p><small>' + esc((r && r.disclaimer) || "Research demo, not medical advice.") +
      ' Every number here comes from a model with the accuracy stated on the results page. No photo is included in this report.</small></p></body></html>';
    save(html, "skin-analyser-report.html", "text/html");
  }
})();
