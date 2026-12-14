/* HopeBridge UI behaviour. Global helpers used by templates: togglePassword, setupGeolocation. */

function togglePassword(fieldId, iconEl) {
  const input = document.getElementById(fieldId);
  if (!input) return;
  const show = input.type === "password";
  input.type = show ? "text" : "password";
  if (iconEl) {
    iconEl.classList.toggle("is-on", show);
    iconEl.setAttribute("aria-pressed", String(show));
    iconEl.setAttribute("aria-label", show ? "Hide password" : "Show password");
  }
}

function setupGeolocation(buttonId, fieldId, statusId) {
  const btn = document.getElementById(buttonId);
  const field = document.getElementById(fieldId);
  const status = document.getElementById(statusId);
  if (!btn) return;

  const say = (text, tone) => {
    status.textContent = text;
    status.className = "loc-status" + (tone ? " is-" + tone : "");
  };

  btn.addEventListener("click", () => {
    if (!navigator.geolocation) {
      say("Location is not supported on this browser.", "bad");
      return;
    }
    btn.classList.add("is-loading");
    say("Getting your location...");

    navigator.geolocation.getCurrentPosition((pos) => {
      const lat = pos.coords.latitude;
      const lon = pos.coords.longitude;

      fetch(`https://nominatim.openstreetmap.org/reverse?format=json&lat=${lat}&lon=${lon}`)
        .then(r => r.json())
        .then(data => {
          field.value = data.display_name || `${lat}, ${lon}`;
          field.dispatchEvent(new Event("input", { bubbles: true }));
          say("Location added. You can edit it if needed.", "ok");
        })
        .catch(() => {
          field.value = `${lat}, ${lon}`;
          field.dispatchEvent(new Event("input", { bubbles: true }));
          say("Got coordinates, but could not fetch address text.", "warn");
        })
        .finally(() => btn.classList.remove("is-loading"));
    }, () => {
      btn.classList.remove("is-loading");
      say("Could not get your location. Please type the address manually.", "bad");
    });
  });
}

(function () {
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));

  /* ---- sidebar collapse (remembered) ---- */
  $$("[data-sb-toggle]").forEach(b => b.addEventListener("click", () => {
    const on = document.documentElement.classList.toggle("sb-collapsed");
    try { localStorage.setItem("hb-sb", on ? "1" : "0"); } catch (e) {}
  }));

  /* ---- mobile account sheet ---- */
  const sheetOpen = (open) => document.body.classList.toggle("sheet-open", open);
  $$("[data-sheet-open]").forEach(b => b.addEventListener("click", () => sheetOpen(true)));
  $$("[data-sheet-close]").forEach(b => b.addEventListener("click", () => sheetOpen(false)));
  document.addEventListener("keydown", e => { if (e.key === "Escape") sheetOpen(false); });

  /* ---- toasts ---- */
  const dismiss = (t) => { t.classList.add("is-leaving"); setTimeout(() => t.remove(), 300); };
  $$(".toast").forEach(t => {
    const x = $(".toast-x", t);
    if (x) x.addEventListener("click", () => dismiss(t));
    setTimeout(() => dismiss(t), t.classList.contains("toast-error") ? 8000 : 5500);
  });

  /* ---- inline validation: show errors only after a field was touched ---- */
  $$(".field").forEach(f => {
    const ctl = $("input:not([type=radio]):not([type=file]), select, textarea", f);
    if (!ctl) return;
    let msg = $(".field-error", f);
    if (!msg) { msg = document.createElement("div"); msg.className = "field-error"; f.appendChild(msg); }
    const sync = () => { msg.textContent = ctl.validity.valid ? "" : ctl.validationMessage; };
    const touch = () => { f.setAttribute("data-touched", ""); sync(); };
    ctl.addEventListener("blur", touch);
    ctl.addEventListener("change", touch);
    ctl.addEventListener("input", () => { if (f.hasAttribute("data-touched")) sync(); });
  });
  $$("form").forEach(form => form.addEventListener("invalid", e => {
    const f = e.target.closest && e.target.closest(".field");
    if (f) { f.setAttribute("data-touched", ""); const m = $(".field-error", f); if (m) m.textContent = e.target.validationMessage; }
  }, true));

  /* ---- loading state on submit buttons ---- */
  $$("form").forEach(form => form.addEventListener("submit", () => {
    const b = $("button[type=submit]:not([data-no-loading])", form);
    if (b) setTimeout(() => b.classList.add("is-loading"), 0);
  }));

  /* ---- drop zone with preview ---- */
  $$(".drop").forEach(z => {
    const input = $("input[type=file]", z);
    const title = $(".drop-title", z);
    const img = $(".drop-preview", z);
    const idle = title ? title.textContent : "";
    const show = () => {
      const file = input.files && input.files[0];
      if (!file) { z.classList.remove("has-file"); if (title) title.textContent = idle; return; }
      if (title) title.textContent = file.name;
      z.classList.add("has-file");
      if (img && file.type.startsWith("image/")) img.src = URL.createObjectURL(file);
      z.closest(".field")?.setAttribute("data-touched", "");
    };
    input.addEventListener("change", show);
    ["dragenter", "dragover"].forEach(ev => z.addEventListener(ev, () => z.classList.add("is-over")));
    ["dragleave", "drop"].forEach(ev => z.addEventListener(ev, () => z.classList.remove("is-over")));
  });

  /* ---- password rules (mirrors the server check; purely visual) ---- */
  const rules = $("[data-pw-rules]");
  if (rules) {
    const pw = document.getElementById(rules.getAttribute("data-pw-rules"));
    const len = $("[data-rule=len]", rules), sp = $("[data-rule=special]", rules);
    const check = () => {
      len.classList.toggle("is-met", pw.value.length >= 6);
      sp.classList.toggle("is-met", /[!@#$%^&*(),.?":{}|<>]/.test(pw.value));
    };
    pw.addEventListener("input", check); check();
  }

  /* ---- confirm dialog for destructive links ---- */
  $$("a[data-confirm]").forEach(a => a.addEventListener("click", e => {
    e.preventDefault();
    const dlg = document.createElement("dialog");
    dlg.className = "dlg";
    dlg.innerHTML = '<div class="dlg-body"><h3></h3><p>This cannot be undone.</p></div>' +
      '<div class="dlg-foot"><button type="button" class="btn btn-secondary" data-no>Cancel</button>' +
      '<button type="button" class="btn btn-danger" data-yes>Delete</button></div>';
    $("h3", dlg).textContent = a.getAttribute("data-confirm");
    document.body.appendChild(dlg);
    const close = () => { dlg.close(); dlg.remove(); };
    $("[data-no]", dlg).addEventListener("click", close);
    $("[data-yes]", dlg).addEventListener("click", () => { window.location.href = a.href; });
    dlg.addEventListener("cancel", () => dlg.remove());
    dlg.addEventListener("click", ev => { if (ev.target === dlg) close(); });
    if (dlg.showModal) dlg.showModal(); else if (window.confirm(a.getAttribute("data-confirm"))) window.location.href = a.href;
  }));

  /* ---- count-up for big numerals ---- */
  const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  $$("[data-count]").forEach(el => {
    const end = parseInt(el.getAttribute("data-count"), 10);
    if (reduce || isNaN(end) || end < 2) return;
    const t0 = performance.now(), dur = 900;
    const tick = (t) => {
      const p = Math.min(1, (t - t0) / dur);
      el.textContent = Math.round(end * (1 - Math.pow(1 - p, 3)));
      if (p < 1) requestAnimationFrame(tick);
    };
    el.textContent = "0"; requestAnimationFrame(tick);
  });

  /* ---- reveal on scroll ---- */
  const rv = $$(".reveal");
  if ("IntersectionObserver" in window && rv.length) {
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: .12 });
    rv.forEach(el => io.observe(el));
  } else rv.forEach(el => el.classList.add("in"));
})();
