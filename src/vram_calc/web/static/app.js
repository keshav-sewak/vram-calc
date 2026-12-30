(() => {
  const COMPONENT_META = [
    { key: "weights", label: "Base Weights", color: "#3b82f6" },
    { key: "lora_adapters", label: "LoRA Adapters", color: "#8b5cf6" },
    { key: "kv_cache", label: "KV Cache", color: "#06b6d4" },
    { key: "activations", label: "Activations", color: "#f59e0b" },
    { key: "gradients", label: "Gradients", color: "#ec4899" },
    { key: "optimizer", label: "Optimizer States", color: "#10b981" },
    { key: "cuda_overhead", label: "CUDA / Alloc Overhead", color: "#64748b" },
  ];

  const state = {
    model_id: "llama-3.1-8b",
    mode: "inference",
    precision: "int4",
    batch_size: 1,
    seq_len: 2048,
    kv_precision: "",
    lora_rank: 16,
    lora_targets: "all_linear",
    optimizer: "adamw_fp32",
    gradient_checkpointing: false,
    flash_attention: true,
    cuda_overhead_gb: 0.85,
  };

  let presets = null;
  let activeController = null;
  let themeMode = "auto";

  const els = {
    modelSelect: document.getElementById("model-select"),
    modelMeta: document.getElementById("model-meta"),
    modeGroup: document.getElementById("mode-group"),
    precisionGroup: document.getElementById("precision-group"),
    batchSize: document.getElementById("batch-size"),
    seqLen: document.getElementById("seq-len"),
    kvField: document.getElementById("kv-precision-field"),
    kvPrecision: document.getElementById("kv-precision"),
    trainingOptions: document.getElementById("training-options"),
    gradCkptRow: document.getElementById("grad-ckpt-row"),
    loraRank: document.getElementById("lora-rank"),
    loraTargets: document.getElementById("lora-targets"),
    optimizer: document.getElementById("optimizer"),
    gradCheckpoint: document.getElementById("grad-checkpoint"),
    flashAttention: document.getElementById("flash-attention"),
    cudaOverhead: document.getElementById("cuda-overhead"),
    customPanel: document.getElementById("custom-model-panel"),
    customHidden: document.getElementById("custom-hidden"),
    customLayers: document.getElementById("custom-layers"),
    customHeads: document.getElementById("custom-heads"),
    customKvHeads: document.getElementById("custom-kv-heads"),
    customFf: document.getElementById("custom-ff"),
    customVocab: document.getElementById("custom-vocab"),
    customTie: document.getElementById("custom-tie"),
    customQkvBias: document.getElementById("custom-qkv-bias"),
    kpiTotal: document.getElementById("kpi-total"),
    kpiTensors: document.getElementById("kpi-tensors"),
    kpiT4: document.getElementById("kpi-t4"),
    kpiT4Sub: document.getElementById("kpi-t4-sub"),
    kpi4090: document.getElementById("kpi-4090"),
    kpi4090Sub: document.getElementById("kpi-4090-sub"),
    kpiParams: document.getElementById("kpi-params"),
    kpiTrainable: document.getElementById("kpi-trainable"),
    breakdownPill: document.getElementById("breakdown-total-pill"),
    stackedBar: document.getElementById("stacked-bar"),
    stackedLegend: document.getElementById("stacked-legend"),
    componentTbody: document.getElementById("component-tbody"),
    gpuTbody: document.getElementById("gpu-tbody"),
    cliCommand: document.getElementById("cli-command"),
    notesList: document.getElementById("notes-list"),
    copyCliBtn: document.getElementById("copy-cli-btn"),
    copyLinkBtn: document.getElementById("copy-link-btn"),
    themeToggle: document.getElementById("theme-toggle"),
  };

  function formatParams(n) {
    if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
    return String(n);
  }

  function applyQueryParams() {
    const params = new URLSearchParams(window.location.search);
    for (const key of ["model_id", "mode", "precision", "kv_precision", "lora_targets", "optimizer"]) {
      if (params.has(key)) state[key] = params.get(key);
    }
    for (const key of ["batch_size", "seq_len", "lora_rank"]) {
      if (params.has(key)) state[key] = Math.max(1, parseInt(params.get(key), 10) || state[key]);
    }
    if (params.has("cuda_overhead_gb")) {
      const val = parseFloat(params.get("cuda_overhead_gb"));
      if (!Number.isNaN(val) && val >= 0) state.cuda_overhead_gb = val;
    }
    if (params.has("gradient_checkpointing")) {
      state.gradient_checkpointing = params.get("gradient_checkpointing") === "true";
    }
    if (params.has("flash_attention")) {
      state.flash_attention = params.get("flash_attention") !== "false";
    }
  }

  function syncInputsFromState() {
    els.modelSelect.value = state.model_id;
    els.batchSize.value = String(state.batch_size);
    els.seqLen.value = String(state.seq_len);
    els.kvPrecision.value = state.kv_precision;
    els.loraRank.value = String(state.lora_rank);
    els.loraTargets.value = state.lora_targets;
    els.optimizer.value = state.optimizer;
    els.gradCheckpoint.checked = state.gradient_checkpointing;
    els.flashAttention.checked = state.flash_attention;
    els.cudaOverhead.value = String(state.cuda_overhead_gb);

    setActiveSegment(els.modeGroup, state.mode);
    setActiveSegment(els.precisionGroup, state.precision);

    const isInf = state.mode === "inference";
    els.kvField.hidden = !isInf;
    els.trainingOptions.hidden = isInf;
    els.gradCkptRow.hidden = isInf;
    els.customPanel.open = state.model_id === "custom";
  }

  function setActiveSegment(groupEl, val) {
    for (const btn of groupEl.querySelectorAll(".seg-btn")) {
      const active = btn.dataset.value === val;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
  }

  function syncCustomInputsFromPreset(modelId) {
    if (!presets || modelId === "custom") return;
    const m = presets.models.find((item) => item.id === modelId);
    if (!m) return;
    els.customHidden.value = String(m.hidden_size);
    els.customLayers.value = String(m.num_hidden_layers);
    els.customHeads.value = String(m.num_attention_heads);
    els.customKvHeads.value = String(m.num_key_value_heads);
    els.customFf.value = String(m.intermediate_size);
    els.customVocab.value = String(m.vocab_size);
    els.customTie.checked = Boolean(m.tie_word_embeddings);
    els.customQkvBias.checked = Boolean(m.qkv_bias);
    els.modelMeta.textContent = `${m.family} • ${formatParams(m.total_params)} params`;
  }

  function buildPayload() {
    const payload = { ...state };
    if (!payload.kv_precision) delete payload.kv_precision;
    if (state.model_id === "custom") {
      payload.custom_model = {
        name: "Custom Transformer",
        hidden_size: parseInt(els.customHidden.value, 10) || 4096,
        num_hidden_layers: parseInt(els.customLayers.value, 10) || 32,
        num_attention_heads: parseInt(els.customHeads.value, 10) || 32,
        num_key_value_heads: parseInt(els.customKvHeads.value, 10) || 8,
        intermediate_size: parseInt(els.customFf.value, 10) || 14336,
        vocab_size: parseInt(els.customVocab.value, 10) || 128256,
        tie_word_embeddings: els.customTie.checked,
        qkv_bias: els.customQkvBias.checked,
      };
      els.modelMeta.textContent = "Custom Architecture";
    }
    return payload;
  }

  function buildCliString() {
    const parts = [
      "vram-calc check",
      `--model ${state.model_id}`,
      `--precision ${state.precision}`,
      `--mode ${state.mode}`,
      `--batch-size ${state.batch_size}`,
      `--seq-len ${state.seq_len}`,
    ];
    if (state.model_id === "custom") {
      parts.push(
        `--hidden-size ${parseInt(els.customHidden.value, 10) || 4096}`,
        `--num-layers ${parseInt(els.customLayers.value, 10) || 32}`,
        `--num-heads ${parseInt(els.customHeads.value, 10) || 32}`,
        `--num-kv-heads ${parseInt(els.customKvHeads.value, 10) || 8}`,
        `--intermediate-size ${parseInt(els.customFf.value, 10) || 14336}`,
        `--vocab-size ${parseInt(els.customVocab.value, 10) || 128256}`,
      );
      if (els.customTie.checked) parts.push("--tie-embeddings");
      if (els.customQkvBias.checked) parts.push("--qkv-bias");
    }
    if (state.mode === "inference" && state.kv_precision) {
      parts.push(`--kv-precision ${state.kv_precision}`);
    }
    if (state.mode !== "inference") {
      if (state.mode !== "full_ft") {
        parts.push(`--lora-rank ${state.lora_rank}`);
        parts.push(`--lora-targets ${state.lora_targets}`);
      }
      parts.push(`--optimizer ${state.optimizer}`);
      if (state.gradient_checkpointing) parts.push("--grad-checkpoint");
    }
    if (!state.flash_attention) parts.push("--no-flash-attention");
    return parts.join(" ");
  }

  function renderResult(data) {
    const gib = data.components_gib;
    els.kpiTotal.textContent = `${gib.total.toFixed(2)} GiB`;
    els.kpiTensors.textContent = `Theoretical tensors: ${gib.theoretical_tensors.toFixed(2)} GiB`;
    els.breakdownPill.textContent = `${gib.total.toFixed(2)} GiB total`;

    const verdictsById = {};
    for (const v of data.gpu_verdicts) verdictsById[v.gpu_id] = v;

    const t4 = verdictsById["t4-16gb"];
    if (t4) {
      els.kpiT4.textContent = t4.status;
      els.kpiT4.className = `kpi-value status-${t4.status.toLowerCase()}`;
      els.kpiT4Sub.textContent = `${t4.utilization_pct}% (${t4.headroom_gb >= 0 ? "+" : ""}${t4.headroom_gb.toFixed(2)} GiB)`;
    }

    const rtx = verdictsById["rtx-4090-24gb"];
    if (rtx) {
      els.kpi4090.textContent = rtx.status;
      els.kpi4090.className = `kpi-value status-${rtx.status.toLowerCase()}`;
      els.kpi4090Sub.textContent = `${rtx.utilization_pct}% (${rtx.headroom_gb >= 0 ? "+" : ""}${rtx.headroom_gb.toFixed(2)} GiB)`;
    }

    els.kpiParams.textContent = `${data.trainable_pct.toFixed(2)}%`;
    els.kpiTrainable.textContent = `${formatParams(data.trainable_params)} / ${formatParams(data.total_params)}`;

    // Stacked bar and legend (strictly DOM APIs, zero innerHTML)
    els.stackedBar.replaceChildren();
    els.stackedLegend.replaceChildren();
    els.componentTbody.replaceChildren();

    const totalBytes = data.components_bytes.total || 1;
    for (const item of COMPONENT_META) {
      const valBytes = data.components_bytes[item.key] || 0;
      const valGib = gib[item.key] || 0;
      if (valBytes <= 0 && item.key !== "weights" && item.key !== "activations") continue;

      const pct = (valBytes / totalBytes) * 100;
      if (pct > 0) {
        const seg = document.createElement("div");
        seg.className = "bar-seg";
        seg.style.width = `${Math.max(pct, 1.2)}%`;
        seg.style.backgroundColor = item.color;
        seg.title = `${item.label}: ${valGib.toFixed(2)} GiB (${pct.toFixed(1)}%)`;
        els.stackedBar.appendChild(seg);
      }

      const leg = document.createElement("span");
      leg.className = "legend-item";
      const dot = document.createElement("span");
      dot.className = "legend-dot";
      dot.style.backgroundColor = item.color;
      leg.append(dot, document.createTextNode(`${item.label} (${pct.toFixed(1)}%)`));
      els.stackedLegend.appendChild(leg);

      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      tdName.textContent = item.label;
      const tdGib = document.createElement("td");
      tdGib.className = "num";
      tdGib.textContent = `${valGib.toFixed(3)} GiB`;
      const tdPct = document.createElement("td");
      tdPct.className = "num";
      tdPct.textContent = `${pct.toFixed(1)}%`;
      tr.append(tdName, tdGib, tdPct);
      els.componentTbody.appendChild(tr);
    }

    els.gpuTbody.replaceChildren();
    for (const v of data.gpu_verdicts) {
      const tr = document.createElement("tr");
      const tdName = document.createElement("td");
      tdName.textContent = v.gpu_name;

      const tdStatus = document.createElement("td");
      const pill = document.createElement("span");
      pill.className = `badge badge-${v.status.toLowerCase()}`;
      pill.textContent = v.status;
      tdStatus.appendChild(pill);

      const tdReq = document.createElement("td");
      tdReq.className = "num";
      tdReq.textContent = `${v.total_required_gb.toFixed(2)} / ${v.usable_vram_gb.toFixed(1)} GiB (${v.utilization_pct}%)`;

      const tdHeadroom = document.createElement("td");
      tdHeadroom.className = "num";
      tdHeadroom.textContent = `${v.headroom_gb >= 0 ? "+" : ""}${v.headroom_gb.toFixed(2)} GiB`;

      tr.append(tdName, tdStatus, tdReq, tdHeadroom);
      els.gpuTbody.appendChild(tr);
    }

    els.cliCommand.textContent = buildCliString();

    els.notesList.replaceChildren();
    if (data.notes.length === 0) {
      const li = document.createElement("li");
      li.textContent = "Configuration matches standard precision and attention memory assumptions.";
      els.notesList.appendChild(li);
    } else {
      for (const note of data.notes) {
        const li = document.createElement("li");
        li.textContent = note;
        els.notesList.appendChild(li);
      }
    }
  }

  async function recalculate() {
    if (activeController) activeController.abort();
    activeController = new AbortController();
    try {
      const resp = await fetch("/api/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload()),
        signal: activeController.signal,
      });
      if (!resp.ok) return;
      const data = await resp.json();
      renderResult(data);
    } catch (err) {
      if (err.name !== "AbortError") console.error(err);
    }
  }

  function wireEvents() {
    els.modelSelect.addEventListener("change", () => {
      state.model_id = els.modelSelect.value;
      if (state.model_id === "custom") {
        els.customPanel.open = true;
      } else {
        syncCustomInputsFromPreset(state.model_id);
      }
      recalculate();
    });

    els.modeGroup.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      state.mode = btn.dataset.value;
      if (state.mode === "qlora") state.precision = "int4";
      if (state.mode === "full_ft" && (state.precision === "int4" || state.precision === "int8")) {
        state.precision = "bf16";
      }
      syncInputsFromState();
      recalculate();
    });

    els.precisionGroup.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      state.precision = btn.dataset.value;
      syncInputsFromState();
      recalculate();
    });

    const inputBindings = [
      [els.batchSize, "batch_size", (v) => Math.max(1, parseInt(v, 10) || 1)],
      [els.seqLen, "seq_len", (v) => Math.max(1, parseInt(v, 10) || 2048)],
      [els.kvPrecision, "kv_precision", (v) => v],
      [els.loraRank, "lora_rank", (v) => Math.max(1, parseInt(v, 10) || 16)],
      [els.loraTargets, "lora_targets", (v) => v],
      [els.optimizer, "optimizer", (v) => v],
      [els.cudaOverhead, "cuda_overhead_gb", (v) => Math.max(0, parseFloat(v) || 0)],
    ];

    for (const [el, key, parseFn] of inputBindings) {
      el.addEventListener("input", () => {
        state[key] = parseFn(el.value);
        recalculate();
      });
    }

    els.gradCheckpoint.addEventListener("change", () => {
      state.gradient_checkpointing = els.gradCheckpoint.checked;
      recalculate();
    });
    els.flashAttention.addEventListener("change", () => {
      state.flash_attention = els.flashAttention.checked;
      recalculate();
    });

    for (const el of [
      els.customHidden,
      els.customLayers,
      els.customHeads,
      els.customKvHeads,
      els.customFf,
      els.customVocab,
      els.customTie,
      els.customQkvBias,
    ]) {
      el.addEventListener("input", () => {
        state.model_id = "custom";
        els.modelSelect.value = "custom";
        recalculate();
      });
    }

    els.copyCliBtn.addEventListener("click", async () => {
      await navigator.clipboard.writeText(els.cliCommand.textContent);
      els.copyCliBtn.textContent = "Copied!";
      setTimeout(() => (els.copyCliBtn.textContent = "Copy Command"), 1400);
    });

    els.copyLinkBtn.addEventListener("click", async () => {
      const qs = new URLSearchParams();
      for (const [k, v] of Object.entries(state)) {
        if (v !== "" && v !== null) qs.set(k, String(v));
      }
      const shareUrl = `${window.location.origin}/?${qs.toString()}`;
      window.history.replaceState(null, "", `/?${qs.toString()}`);
      await navigator.clipboard.writeText(shareUrl);
      els.copyLinkBtn.textContent = "Link Copied!";
      setTimeout(() => (els.copyLinkBtn.textContent = "Share Config URL"), 1400);
    });

    els.themeToggle.addEventListener("click", () => {
      const order = ["auto", "dark", "light"];
      themeMode = order[(order.indexOf(themeMode) + 1) % order.length];
      if (themeMode === "auto") {
        document.documentElement.removeAttribute("data-theme");
      } else {
        document.documentElement.setAttribute("data-theme", themeMode);
      }
      els.themeToggle.textContent = `Theme: ${themeMode[0].toUpperCase()}${themeMode.slice(1)}`;
    });
  }

  async function init() {
    applyQueryParams();
    const resp = await fetch("/api/presets");
    presets = await resp.json();

    els.modelSelect.replaceChildren();
    for (const m of presets.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.name} (${formatParams(m.total_params)})`;
      els.modelSelect.appendChild(opt);
    }
    const customOpt = document.createElement("option");
    customOpt.value = "custom";
    customOpt.textContent = "Custom Transformer...";
    els.modelSelect.appendChild(customOpt);

    syncInputsFromState();
    syncCustomInputsFromPreset(state.model_id);
    wireEvents();
    recalculate();
  }

  init();
})();
