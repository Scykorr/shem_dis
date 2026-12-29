(function () {
  const root = document.querySelector("[data-run-id]");
  if (!root) return;
  const runId = root.getAttribute("data-run-id");
  const stateLabel = {
    waiting: "Ожидает",
    running: "Выполняется",
    done: "Завершён",
    skipped: "Пропущен",
    error: "Ошибка",
  };

  function fmtMs(ms) {
    if (ms == null) return "—";
    const sec = Math.round(ms / 1000);
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return m ? m + " мин " + s + " с" : s + " с";
  }

  function render(data) {
    const set = (id, value) => {
      const el = document.getElementById(id);
      if (el) el.textContent = value;
    };
    set("metric-stage", data.stage_label || data.stage);
    set("metric-percent", (data.percent || 0) + "%");
    set("metric-elapsed", fmtMs(data.elapsed_ms));
    set("metric-tokens", (data.tokens_in || 0) + " / " + (data.tokens_out || 0));
    set("metric-provider", (data.provider || "") + " / " + (data.model || ""));
    set("metric-counts", (data.artifacts || 0) + " артефактов · " + (data.hypotheses || 0) + " гипотез");
    const bar = document.getElementById("progress-bar");
    if (bar) bar.style.width = (data.percent || 0) + "%";

    const steps = document.getElementById("stage-list");
    if (steps) {
      steps.innerHTML = (data.stages || []).map((stage) => {
        const pulse = stage.state === "running" ? " pulse" : "";
        return '<div class="step ' + stage.state + '"><div class="name">' + stage.label +
          '</div><span class="pill ' + stage.state + pulse + '">' + (stage.state_label || stateLabel[stage.state]) +
          "</span></div>";
      }).join("");
    }

    const agents = document.getElementById("agent-list");
    if (agents) {
      agents.innerHTML = (data.agents || []).map((agent) => {
        const pulse = agent.state === "running" ? " pulse" : "";
        const batches = agent.batches ? " · пакеты: " + agent.batches : "";
        const err = agent.error
          ? "<details><summary>Показать причину</summary><pre>" + String(agent.error).replace(/[<>&]/g, "") + "</pre></details>"
          : "";
        return '<article class="agent"><header><div><h3>' + agent.id + " · " + agent.name +
          '</h3><div class="muted">' + agent.role + '</div></div><span class="pill ' + agent.state + pulse + '">' +
          agent.state_label + "</span></header><div class=\"meta\">Попытки: " + (agent.attempts || 0) +
          " · время: " + fmtMs(agent.duration_ms) + " · токены: " + (agent.tokens_in || 0) + " / " +
          (agent.tokens_out || 0) + batches + "</div>" + err + "</article>";
      }).join("");
    }

    const feed = document.getElementById("event-feed");
    if (feed) {
      feed.innerHTML = (data.events || []).map((event) => {
        return "<li><time>" + event.timestamp + "</time><strong>" + event.label + "</strong>" +
          (event.reason ? '<div class="muted">' + String(event.reason).replace(/[<>&]/g, "") + "</div>" : "") +
          "</li>";
      }).join("") || "<li class='muted'>Событий пока нет.</li>";
    }
  }

  async function poll() {
    try {
      const response = await fetch("/api/runs/" + runId + "/progress");
      if (response.ok) render(await response.json());
    } catch (err) {
      /* polling fallback stays silent and retries */
    }
  }

  function startPolling() {
    poll();
    setInterval(poll, 1800);
  }

  startPolling();
  if (window.EventSource) {
    const source = new EventSource("/api/runs/" + runId + "/events");
    source.onmessage = (event) => {
      try { render(JSON.parse(event.data)); } catch (err) { /* ignore malformed chunk */ }
    };
    source.addEventListener("end", () => source.close());
    source.onerror = () => source.close();
  }

  document.querySelectorAll("[data-scope]").forEach((button) => {
    button.addEventListener("click", async () => {
      button.disabled = true;
      await fetch("/api/runs/" + runId + "/background", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scope: button.getAttribute("data-scope") }),
      });
      button.disabled = false;
      poll();
    });
  });
})();

(function () {
  document.querySelectorAll("[data-json-toggle]").forEach((button) => {
    button.addEventListener("click", () => {
      const target = document.getElementById(button.getAttribute("data-json-toggle"));
      if (!target) return;
      const raw = target.getAttribute("data-raw") === "1";
      target.setAttribute("data-raw", raw ? "0" : "1");
      target.textContent = raw ? target.getAttribute("data-pretty") : target.getAttribute("data-json");
      button.textContent = raw ? "Показать JSON" : "Показать кратко";
    });
  });
})();
