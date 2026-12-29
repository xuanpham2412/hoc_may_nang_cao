/* Logic tương tác Web Demo 3 Tab gọn nhẹ — ShoeGuard Flask */
const INITIAL_ORDERS = window.INITIAL_ORDERS || [];
const SUMMARY = window.SUMMARY || {};

let lossData = {
  train: (SUMMARY.sandbox && SUMMARY.sandbox.train_losses) || [],
  val: (SUMMARY.sandbox && SUMMARY.sandbox.val_losses) || [],
  bestEpoch: (SUMMARY.sandbox && SUMMARY.sandbox.best_epoch) || 1,
};
let lastBatchRows = [];
let currentQuickSource = "sample_20";
let currentOrderId = "";
let whatIfBaseline = null;
let whatIfBasePred = null;
let whatIfCurrentVal = null;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showBatchNotice(kind, html) {
  const el = document.getElementById("batch_notice");
  if (!el) return;
  if (!html) {
    el.style.display = "none";
    el.innerHTML = "";
    return;
  }
  el.className = `batch-notice ${kind}`;
  el.style.display = "flex";
  el.innerHTML = html;
}

function scrollToBatchTable() {
  const card = document.getElementById("batch_card");
  if (card) card.scrollIntoView({ behavior: "smooth", block: "start" });
}

function fmtVnd(val) {
  return Math.round(val).toLocaleString("vi-VN") + " đ";
}

function switchTab(tabId, btn) {
  document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
  document.getElementById(tabId).classList.add("active");
  btn.classList.add("active");
  if (tabId === "tab-eval") drawLossChart();
  if (tabId === "tab-roi") {
    drawMonthChart();
    calcRoi();
  }
  if (tabId === "tab-viz") renderAllVizCharts();
}

function fillFormFromOrder(order) {
  const f = order.features || {};
  document.getElementById("f_shoe_type").value = f.shoe_type || "Sneaker";
  document.getElementById("f_payment_method").value = f.payment_method || "COD";
  document.getElementById("f_ordered_size").value = f.ordered_size ?? 40;
  document.getElementById("f_usual_size").value = f.usual_size ?? 39;
  document.getElementById("f_order_price").value = f.order_price ?? 850000;
  document.getElementById("f_return_rate_pct").value = Math.round((f.customer_return_rate ?? 0.2) * 100);
  document.getElementById("f_past_orders").value = f.customer_past_orders ?? 3;
  document.getElementById("f_shipping_km").value = f.shipping_km ?? 15;
  document.getElementById("f_discount_pct").value = f.discount_pct ?? 10;
  document.getElementById("f_product_rating").value = f.product_rating ?? 4.2;
  document.getElementById("f_bought_same_model").value = String(f.bought_same_model ?? 0);

  currentOrderId = order.order_id || "";
  const pastOrd = f.customer_past_orders ?? 3;
  const sizeDiff = Math.abs((f.ordered_size ?? 40) - (f.usual_size ?? 39));
  const isNew = pastOrd <= 2 ? 1 : 0;
  const elDiff = document.getElementById("f_size_diff");
  const elNew = document.getElementById("f_is_new_customer");
  if (elDiff) elDiff.value = sizeDiff;
  if (elNew) elNew.value = String(isNew);
  document.getElementById("current_order_title").textContent =
    `Đơn hàng ${currentOrderId} — ${f.shoe_type} • Size ${f.ordered_size}/${f.usual_size} (lệch ${sizeDiff}) • ${f.payment_method}`;
}

function onSizeDiffEdited() {
  const diff = Math.max(0, Math.min(12, parseInt(document.getElementById("f_size_diff").value || "0", 10)));
  const usual = parseInt(document.getElementById("f_usual_size").value || "39", 10);
  const newOrd = usual + diff <= 46 ? usual + diff : Math.max(34, usual - diff);
  document.getElementById("f_ordered_size").value = newOrd;
  document.getElementById("f_size_diff").value = Math.abs(newOrd - usual);
  predictNow();
}

function onIsNewEdited() {
  const isNew = parseInt(document.getElementById("f_is_new_customer").value || "0", 10);
  const pastEl = document.getElementById("f_past_orders");
  const pastVal = parseInt(pastEl.value || "3", 10);
  if (isNew === 1 && pastVal > 2) {
    pastEl.value = 1;
  } else if (isNew === 0 && pastVal <= 2) {
    pastEl.value = 5;
  }
  predictNow();
}

function onSelectOrder() {
  const sel = document.getElementById("order_select").value;
  if (sel.startsWith("batch:")) {
    const bIdx = parseInt(sel.slice(6), 10);
    if (lastBatchRows[bIdx]) {
      fillFormFromOrder(lastBatchRows[bIdx]);
      predictNow();
    }
    return;
  }
  const idx = parseInt(sel, 10);
  if (INITIAL_ORDERS[idx]) {
    fillFormFromOrder(INITIAL_ORDERS[idx]);
    predictNow();
  }
}

function refreshOrderDropdownWithBatch(rows, sourceLabel) {
  const sel = document.getElementById("order_select");
  if (!sel || !rows.length) return;
  const batchOpts = rows
    .slice(0, 100)
    .map(
      (r, idx) =>
        `<option value="batch:${idx}">${escapeHtml(r.order_id)} — ${escapeHtml(r.shoe_type)} (Size ${r.ordered_size}/${r.usual_size}, ${r.probability_pct}%)</option>`
    )
    .join("");
  const defaultOpts = INITIAL_ORDERS.map(
    (o, idx) => `<option value="${idx}">${escapeHtml(o.title)}</option>`
  ).join("");
  sel.innerHTML =
    `<optgroup label="Đơn từ ${escapeHtml(sourceLabel)}">${batchOpts}</optgroup>` +
    `<optgroup label="Kịch bản &amp; Đơn mẫu mặc định">${defaultOpts}</optgroup>`;
  sel.value = "batch:0";
}

function onModelChange() {
  predictNow();
  uploadBatch(true);
}

function collectFormFeatures() {
  const orderedSize = parseInt(document.getElementById("f_ordered_size").value || "40", 10);
  const usualSize = parseInt(document.getElementById("f_usual_size").value || "39", 10);
  const pastOrders = parseInt(document.getElementById("f_past_orders").value || "3", 10);
  const ratePct = parseFloat(document.getElementById("f_return_rate_pct").value || "20");
  const sizeDiff = Math.abs(orderedSize - usualSize);
  const isNew = pastOrders <= 2 ? 1 : 0;
  const elDiff = document.getElementById("f_size_diff");
  const elNew = document.getElementById("f_is_new_customer");
  if (elDiff) elDiff.value = sizeDiff;
  if (elNew) elNew.value = String(isNew);
  document.getElementById("current_order_title").textContent =
    `Đơn hàng ${currentOrderId || "TÙY CHỈNH"} — ${document.getElementById("f_shoe_type").value} • Size ${orderedSize}/${usualSize} (lệch ${sizeDiff}) • ${document.getElementById("f_payment_method").value}`;
  return {
    shoe_type: document.getElementById("f_shoe_type").value,
    payment_method: document.getElementById("f_payment_method").value,
    ordered_size: orderedSize,
    usual_size: usualSize,
    size_diff: sizeDiff,
    customer_return_rate: Math.max(0, Math.min(1, ratePct / 100.0)),
    customer_past_orders: pastOrders,
    order_price: parseFloat(document.getElementById("f_order_price").value || "850000"),
    shipping_km: parseFloat(document.getElementById("f_shipping_km").value || "15"),
    discount_pct: parseFloat(document.getElementById("f_discount_pct").value || "10"),
    is_new_customer: isNew,
    product_rating: parseFloat(document.getElementById("f_product_rating").value || "4.2"),
    bought_same_model: parseInt(document.getElementById("f_bought_same_model").value || "0", 10),
  };
}

async function predictNow() {
  const features = collectFormFeatures();
  const modelName = document.getElementById("model_select").value;

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features, model_name: modelName, use_model_threshold: true }),
  });
  const d = await res.json();

  document.getElementById("res_prob").textContent = d.probability_pct + "%";
  document.getElementById("res_conclusion").textContent = d.conclusion;
  document.getElementById("res_formula").textContent =
    `p = ${d.probability} ${d.label === 1 ? "≥" : "<"} θ (${d.threshold.toFixed(2)}) • ${d.model_name}`;

  const tierPill = document.getElementById("res_tier_pill");
  if (tierPill) {
    tierPill.textContent = `Mức rủi ro ${d.tier}`;
    tierPill.style.color = d.tier_color || "#0f2942";
    tierPill.style.background = d.tier_bg || "#e2e8f0";
  }
  const thrRef = document.getElementById("res_thr_ref");
  if (thrRef) thrRef.textContent = `θ* = ${d.threshold.toFixed(2)}`;

  const oodEl = document.getElementById("ood_badge");
  if (d.ood && d.ood.is_ood) {
    oodEl.style.display = "inline-block";
    oodEl.textContent = "Ngoài miền Train (OOD)";
  } else {
    oodEl.style.display = "none";
  }

  const card = document.getElementById("result_card");
  card.className = "card result-card" + (d.label === 0 ? " safe" : "");
  const fill = document.getElementById("gauge_fill");
  fill.style.width = Math.max(2, d.probability_pct) + "%";
  fill.style.background =
    d.label === 1
      ? "linear-gradient(90deg, #f87171 0%, #dc2626 100%)"
      : "linear-gradient(90deg, #34d399 0%, #059669 100%)";

  const bullets = [...(d.ood?.warnings || []).map((w) => `[OOD] ${w}`), ...(d.risk_factors || [])];
  if (bullets.length === 0) {
    bullets.push("Các chỉ số đơn hàng nằm trong vùng an toàn.");
  }
  document.getElementById("warn_list").innerHTML = bullets.slice(0, 5).map((w) => `<li>${escapeHtml(w)}</li>`).join("");

  const protWrap = document.getElementById("prot_wrap");
  const protList = document.getElementById("prot_list");
  const protFactors = d.protective_factors || [];
  if (protWrap && protList) {
    if (protFactors.length > 0) {
      protWrap.style.display = "block";
      protList.innerHTML = protFactors.slice(0, 4).map((p) => `<li>${escapeHtml(p)}</li>`).join("");
    } else {
      protWrap.style.display = "none";
      protList.innerHTML = "";
    }
  }

  document.getElementById("res_action").textContent = d.action || "";

  // Render SHAP mini-bars
  const shap = d.shap || {};
  const factors = shap.factors || [];
  document.getElementById("shap_meta").textContent =
    `${shap.method || "SHAP"} (${shap.unit || "log-odds"}) • Sai số ${shap.abs_error || "0"}`;
  const maxAbs = Math.max(...factors.map((x) => Math.abs(x.shap)), 0.1);
  document.getElementById("shap_rows").innerHTML = factors
    .map((f) => {
      const pct = Math.min(48, Math.max(2, (Math.abs(f.shap) / maxAbs) * 48));
      const cls = f.direction === "up" ? "up" : "down";
      return `
        <div class="shap-row">
          <span class="shap-lbl" title="${escapeHtml(f.label)} (${escapeHtml(f.value)})">${escapeHtml(f.label)} (${escapeHtml(f.value)})</span>
          <div class="shap-track"><div class="shap-mid"></div><div class="shap-bar ${cls}" style="width:${pct}%;"></div></div>
          <span class="shap-val ${cls}">${escapeHtml(f.display)}</span>
        </div>`;
    })
    .join("");

  // Render 3-model compact pills
  document.getElementById("cmp_pills").innerHTML = (d.model_compare || [])
    .map((m) => {
      const cls = `${m.active ? "active " : ""}${m.label === 1 ? "risk" : "safe"}`;
      return `<span class="cmp-pill ${cls}">${escapeHtml(m.name)}: ${m.prob_pct}%</span>`;
    })
    .join("");

  whatIfBaseline = { ...features };
  whatIfBasePred = d;
  renderWhatIfControl();
}

const WHATIF_OPTIONS = {
  shoe_type: ["Sneaker", "Sandals", "Boots", "Loafers", "Running"],
  payment_method: [
    { value: "COD", label: "Thanh toán khi nhận hàng (COD)" },
    { value: "BankTransfer", label: "Chuyển khoản ngân hàng" },
    { value: "EWallet", label: "Ví điện tử" },
  ],
  sizes: [34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46],
};

function _formatWhatIfValue(featKey, val) {
  if (featKey === "customer_return_rate") return `${Math.round(Number(val) * 100)}%`;
  if (featKey === "discount_pct") return `${Math.round(Number(val))}%`;
  if (featKey === "shipping_km") return `${Number(val)} km`;
  if (featKey === "order_price") return fmtVnd(Number(val));
  if (featKey === "customer_past_orders") return `${Math.round(Number(val))} đơn`;
  if (featKey === "product_rating") return `${Number(val).toFixed(1)} ★`;
  if (featKey === "bought_same_model") return Number(val) === 1 ? "Đã từng mua" : "Chưa từng mua";
  if (featKey === "ordered_size" || featKey === "usual_size") return `Size ${val}`;
  if (featKey === "payment_method") {
    const found = WHATIF_OPTIONS.payment_method.find((x) => x.value === val);
    return found ? found.label : String(val);
  }
  return String(val);
}

function renderWhatIfControl() {
  const slot = document.getElementById("wi_control_slot");
  const featSel = document.getElementById("wi_feature");
  if (!slot || !featSel || !whatIfBaseline) return;

  const key = featSel.value;
  const baseVal = whatIfBaseline[key];

  if (key === "customer_return_rate") {
    const pct = Math.round(Number(baseVal) * 100);
    whatIfCurrentVal = pct / 100;
    slot.innerHTML = `<div class="wi-range-row"><input type="range" id="wi_value" min="0" max="100" step="1" value="${pct}" oninput="onWhatIfInput()" /><strong id="wi_range_lbl">${pct}%</strong></div>`;
  } else if (key === "discount_pct") {
    const pct = Math.round(Number(baseVal));
    whatIfCurrentVal = pct;
    slot.innerHTML = `<div class="wi-range-row"><input type="range" id="wi_value" min="0" max="70" step="5" value="${pct}" oninput="onWhatIfInput()" /><strong id="wi_range_lbl">${pct}%</strong></div>`;
  } else if (key === "product_rating") {
    const rat = Number(baseVal).toFixed(1);
    whatIfCurrentVal = Number(rat);
    slot.innerHTML = `<div class="wi-range-row"><input type="range" id="wi_value" min="1.0" max="5.0" step="0.1" value="${rat}" oninput="onWhatIfInput()" /><strong id="wi_range_lbl">${rat} ★</strong></div>`;
  } else if (key === "shoe_type") {
    whatIfCurrentVal = String(baseVal);
    slot.innerHTML = `<select id="wi_value" onchange="onWhatIfInput()">${WHATIF_OPTIONS.shoe_type.map((o) => `<option value="${o}" ${o === baseVal ? "selected" : ""}>${o}</option>`).join("")}</select>`;
  } else if (key === "payment_method") {
    whatIfCurrentVal = String(baseVal);
    slot.innerHTML = `<select id="wi_value" onchange="onWhatIfInput()">${WHATIF_OPTIONS.payment_method.map((o) => `<option value="${o.value}" ${o.value === baseVal ? "selected" : ""}>${escapeHtml(o.label)}</option>`).join("")}</select>`;
  } else if (key === "ordered_size" || key === "usual_size") {
    const cur = Math.round(Number(baseVal));
    whatIfCurrentVal = cur;
    slot.innerHTML = `<select id="wi_value" onchange="onWhatIfInput()">${WHATIF_OPTIONS.sizes.map((s) => `<option value="${s}" ${s === cur ? "selected" : ""}>Size ${s}</option>`).join("")}</select>`;
  } else if (key === "bought_same_model") {
    const cur = Number(baseVal) === 1 ? 1 : 0;
    whatIfCurrentVal = cur;
    slot.innerHTML = `<select id="wi_value" onchange="onWhatIfInput()"><option value="0" ${cur === 0 ? "selected" : ""}>0 - Chưa từng mua</option><option value="1" ${cur === 1 ? "selected" : ""}>1 - Đã từng mua</option></select>`;
  } else if (key === "customer_past_orders") {
    const cur = Math.round(Number(baseVal));
    whatIfCurrentVal = cur;
    slot.innerHTML = `<input type="number" id="wi_value" min="0" max="200" step="1" value="${cur}" onchange="onWhatIfInput()" />`;
  } else if (key === "shipping_km") {
    const cur = Number(baseVal);
    whatIfCurrentVal = cur;
    slot.innerHTML = `<input type="number" id="wi_value" min="0.5" max="2000" step="1" value="${cur}" onchange="onWhatIfInput()" />`;
  } else if (key === "order_price") {
    const cur = Math.round(Number(baseVal));
    whatIfCurrentVal = cur;
    slot.innerHTML = `<input type="number" id="wi_value" min="100000" max="20000000" step="50000" value="${cur}" onchange="onWhatIfInput()" />`;
  }

  runWhatIf();
}

function onWhatIfInput() {
  const featSel = document.getElementById("wi_feature");
  const input = document.getElementById("wi_value");
  if (!featSel || !input) return;
  const key = featSel.value;
  const lbl = document.getElementById("wi_range_lbl");

  if (key === "customer_return_rate") {
    const pct = Math.max(0, Math.min(100, parseFloat(input.value || "0")));
    whatIfCurrentVal = pct / 100.0;
    if (lbl) lbl.textContent = `${Math.round(pct)}%`;
  } else if (key === "discount_pct") {
    const pct = Math.max(0, Math.min(70, parseFloat(input.value || "0")));
    whatIfCurrentVal = pct;
    if (lbl) lbl.textContent = `${Math.round(pct)}%`;
  } else if (key === "product_rating") {
    const rat = Math.max(1.0, Math.min(5.0, parseFloat(input.value || "4.2")));
    whatIfCurrentVal = rat;
    if (lbl) lbl.textContent = `${rat.toFixed(1)} ★`;
  } else if (key === "shoe_type" || key === "payment_method") {
    whatIfCurrentVal = input.value;
  } else {
    whatIfCurrentVal = parseFloat(input.value || "0");
  }
  runWhatIf();
}

async function runWhatIf() {
  if (!whatIfBaseline || !whatIfBasePred) return;
  const key = document.getElementById("wi_feature").value;
  const scenario = { ...whatIfBaseline, [key]: whatIfCurrentVal };

  if (key === "ordered_size" || key === "usual_size") {
    scenario.size_diff = Math.abs(Number(scenario.ordered_size) - Number(scenario.usual_size));
  }
  if (key === "customer_past_orders") {
    scenario.is_new_customer = Number(scenario.customer_past_orders) <= 2 ? 1 : 0;
  }

  const modelName = document.getElementById("model_select").value;
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features: scenario, model_name: modelName, use_model_threshold: true }),
  });
  const d = await res.json();

  const baseProb = Number(whatIfBasePred.probability_pct);
  const scenProb = Number(d.probability_pct);
  const delta = scenProb - baseProb;

  document.getElementById("wi_base_prob").textContent = `${baseProb.toFixed(1)}%`;
  document.getElementById("wi_base_meta").textContent =
    `Rủi ro ${whatIfBasePred.tier} · Giá trị gốc: ${_formatWhatIfValue(key, whatIfBaseline[key])}`;

  document.getElementById("wi_scen_label").textContent = `Kịch bản (${_formatWhatIfValue(key, whatIfCurrentVal)})`;
  document.getElementById("wi_scen_prob").textContent = `${scenProb.toFixed(1)}%`;
  document.getElementById("wi_scen_meta").textContent =
    `Rủi ro ${d.tier} (${d.label === 1 ? "Cần xác nhận" : "An toàn"})`;

  const badge = document.getElementById("wi_delta_badge");
  const sign = delta >= 0 ? "+" : "";
  badge.textContent = `${sign}${delta.toFixed(1)} điểm %`;
  badge.className = "wi-delta " + (delta > 0.05 ? "up" : delta < -0.05 ? "down" : "flat");
}

function applyWhatIfToForm() {
  if (!whatIfBaseline) return;
  const key = document.getElementById("wi_feature").value;
  const mapIds = {
    shoe_type: "f_shoe_type",
    payment_method: "f_payment_method",
    ordered_size: "f_ordered_size",
    usual_size: "f_usual_size",
    order_price: "f_order_price",
    customer_past_orders: "f_past_orders",
    shipping_km: "f_shipping_km",
    discount_pct: "f_discount_pct",
    product_rating: "f_product_rating",
    bought_same_model: "f_bought_same_model",
  };
  if (key === "customer_return_rate") {
    document.getElementById("f_return_rate_pct").value = Math.round(Number(whatIfCurrentVal) * 100);
  } else if (mapIds[key]) {
    document.getElementById(mapIds[key]).value = String(whatIfCurrentVal);
  }
  predictNow();
}

function onBatchFilePicked() {
  const fileInput = document.getElementById("batch_file");
  if (fileInput && fileInput.files.length > 0) {
    uploadBatch(false);
  }
}

function loadQuickSource(tag) {
  currentQuickSource = tag;
  document.getElementById("batch_file").value = "";
  uploadBatch(false);
}

async function uploadBatch(silent = false) {
  const btn = document.getElementById("btn_screen");
  if (!silent && btn) {
    btn.disabled = true;
    btn.textContent = "Đang sàng lọc...";
  }

  const formData = new FormData();
  const fileInput = document.getElementById("batch_file");
  const hasFile = Boolean(fileInput && fileInput.files.length > 0);
  if (hasFile) formData.append("file", fileInput.files[0]);
  formData.append("model_name", document.getElementById("model_select").value);
  formData.append("quick_source", currentQuickSource);

  try {
    const res = await fetch("/api/predict_batch", { method: "POST", body: formData });
    const out = await res.json();
    if (!out.ok) {
      showBatchNotice("err", `<span><strong>Không thể sàng lọc file:</strong> ${escapeHtml(out.error)}</span>`);
      if (!silent) alert(out.error);
      return;
    }

    lastBatchRows = out.results || [];
    document.getElementById("batch_summary").innerHTML =
      `<strong>${escapeHtml(out.source_label)}</strong> — <strong>${out.total} đơn</strong>: ` +
      `<span style="color:#dc2626;">${out.high_risk_count} nguy cơ (≥ ${out.threshold.toFixed(2)})</span> • ` +
      `<span style="color:#059669;">${out.safe_count} an toàn</span>` +
      (out.ood_count > 0 ? ` • <span style="color:#b45309;">${out.ood_count} OOD</span>` : "");

    renderBatchAnalytics(out);
    renderBatchTable();

    if (!silent && lastBatchRows.length > 0) {
      const topRow = lastBatchRows[0];
      refreshOrderDropdownWithBatch(lastBatchRows, out.source_label);
      fillFormFromOrder(topRow);
      await predictNow();

      const notesHtml =
        out.notes && out.notes.length
          ? `<div style="width:100%;font-size:12px;color:#92400e;margin-top:4px;">Ghi chú chuẩn hóa: ${out.notes.map(escapeHtml).join(" ")}</div>`
          : "";
      showBatchNotice(
        "ok",
        `<div>✓ Đã sàng lọc xong <strong>${escapeHtml(out.source_label)}</strong> — <strong>${out.total} đơn</strong> ` +
          `(${out.high_risk_count} nguy cơ, ${out.safe_count} an toàn${out.ood_count > 0 ? `, ${out.ood_count} OOD` : ""}). ` +
          `Đang hiển thị đơn rủi ro cao nhất: <strong>${escapeHtml(topRow.order_id)} (${topRow.probability_pct}%)</strong>.${notesHtml}</div>` +
          `<button type="button" class="btn-outline" onclick="scrollToBatchTable()">Xem bảng ${out.total} đơn ↓</button>`
      );
    }
  } catch (err) {
    if (!silent) {
      showBatchNotice("err", `<span><strong>Lỗi kết nối khi sàng lọc:</strong> ${escapeHtml(err.message || err)}</span>`);
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Sàng lọc";
    }
  }
}

function renderBatchAnalytics(out) {
  const wrap = document.getElementById("batch_analytics");
  const barsEl = document.getElementById("batch_dist_bars");
  if (!wrap || !barsEl) return;
  const total = Math.max(0, Number(out.total || 0));
  if (!total) {
    wrap.style.display = "none";
    return;
  }
  const counts = out.tier_counts || { Cao: 0, "Trung bình": 0, Thấp: 0 };
  const tierHigh = Number(counts["Cao"] || 0);
  const tierMed = Number(counts["Trung bình"] || 0);
  const tierLow = Number(counts["Thấp"] || 0);

  wrap.style.display = "grid";
  document.getElementById("bk_total").textContent = total.toLocaleString("vi-VN");
  document.getElementById("bk_high").textContent = tierHigh.toLocaleString("vi-VN");
  document.getElementById("bk_rate").textContent = `${((tierHigh / total) * 100).toFixed(1)}%`;

  const distItems = [
    { label: "Thấp (< 35%)", count: tierLow, cls: "low" },
    { label: "Trung bình (35–65%)", count: tierMed, cls: "med" },
    { label: "Cao (≥ 65%)", count: tierHigh, cls: "high" },
  ];
  barsEl.innerHTML = distItems
    .map((item) => {
      const pct = (item.count / total) * 100;
      return `
        <div class="dist-row">
          <span>${item.label}</span>
          <div class="dist-track"><div class="dist-fill ${item.cls}" style="width:${pct.toFixed(1)}%;"></div></div>
          <strong style="text-align:right;">${item.count} (${pct.toFixed(0)}%)</strong>
        </div>`;
    })
    .join("");
}

function renderBatchTable() {
  const filter = document.getElementById("batch_filter").value;
  const sortEl = document.getElementById("batch_sort");
  const sortDir = sortEl ? sortEl.value : "desc";
  const rows = lastBatchRows
    .map((r, idx) => ({ r, idx }))
    .filter(({ r }) => {
      if (filter === "high") return r.label === 1;
      if (filter === "tier_high") return r.tier === "Cao";
      if (filter === "tier_med") return r.tier === "Trung bình";
      if (filter === "tier_low") return r.tier === "Thấp";
      if (filter === "ood") return r.is_ood;
      return true;
    })
    .sort((a, b) =>
      sortDir === "asc"
        ? a.r.probability_pct - b.r.probability_pct
        : b.r.probability_pct - a.r.probability_pct
    );

  const countEl = document.getElementById("batch_view_count");
  if (countEl) {
    const shown = Math.min(200, rows.length);
    countEl.textContent = `Đang hiển thị ${shown} / ${rows.length} đơn khớp bộ lọc (Tổng lô: ${lastBatchRows.length} đơn). Nhấn vào một dòng để xem giải thích SHAP & What-If.`;
  }

  document.getElementById("batch_tbody").innerHTML = rows
    .slice(0, 200)
    .map(
      ({ r, idx }) => {
        const tierBadge =
          r.tier === "Cao"
            ? `<span class="tag-hi">Cao</span>`
            : r.tier === "Trung bình"
              ? `<span class="tag-med">Trung bình</span>`
              : `<span class="tag-ok">Thấp</span>`;
        const decisionBadge = r.label === 1 ? '<span class="tag-hi">CẦN XÁC NHẬN</span>' : '<span class="tag-ok">AN TOÀN</span>';
        return `
      <tr onclick="inspectBatchRow(${idx})">
        <td><strong>${escapeHtml(r.order_id)}</strong></td>
        <td>${escapeHtml(r.shoe_type)}</td>
        <td>${r.ordered_size}/${r.usual_size}${r.size_diff > 0 ? ` (lệch ${r.size_diff})` : ""}</td>
        <td>${escapeHtml(r.payment_short)}</td>
        <td>${escapeHtml(r.order_price_fmt)}</td>
        <td><strong>${r.probability_pct}%</strong> ${tierBadge}</td>
        <td>${decisionBadge}</td>
      </tr>`;
      }
    )
    .join("");
}

function inspectBatchRow(idx) {
  const r = lastBatchRows[idx];
  if (!r) return;
  fillFormFromOrder({ order_id: r.order_id, features: r.features });
  predictNow();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function exportBatch(fmt) {
  if (!lastBatchRows.length) return;
  const res = await fetch("/api/export_batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fmt, rows: lastBatchRows }),
  });
  if (!res.ok) return;
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fmt === "xlsx" ? "shoeguard_ket_qua_du_doan.xlsx" : "shoeguard_ket_qua_du_doan.csv";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/* ==================== TAB 2: ĐÁNH GIÁ & MA TRẬN NHẦM LẪN ==================== */
function onEvalModelChange() {
  const m = document.getElementById("eval_model").value;
  const optThr = (SUMMARY.model_thresholds && SUMMARY.model_thresholds[m]) || 0.25;
  document.getElementById("f_thr").value = optThr.toFixed(2);
  updateConfusionMatrix();
}

function updateConfusionMatrix() {
  const m = document.getElementById("eval_model").value;
  const split = document.getElementById("eval_split").value;
  const thr = parseFloat(document.getElementById("f_thr").value);
  document.getElementById("lbl_thr").textContent = thr.toFixed(2);

  const bundle = (SUMMARY.eval_bundle && SUMMARY.eval_bundle[split]) || {};
  const yTrue = bundle.y_true || [];
  const probs = (bundle.probs && bundle.probs[m]) || [];
  if (!yTrue.length || !probs.length) return;

  let tn = 0, fp = 0, fn = 0, tp = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const pred = probs[i] >= thr ? 1 : 0;
    const yt = yTrue[i];
    if (yt === 0 && pred === 0) tn++;
    else if (yt === 0 && pred === 1) fp++;
    else if (yt === 1 && pred === 0) fn++;
    else tp++;
  }
  const total = Math.max(1, yTrue.length);
  const acc = (tn + tp) / total;
  const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
  const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;

  document.getElementById("cm_tn").textContent = tn;
  document.getElementById("cm_fp").textContent = fp;
  document.getElementById("cm_fn").textContent = fn;
  document.getElementById("cm_tp").textContent = tp;
  document.getElementById("k_acc").textContent = (acc * 100).toFixed(1) + "%";
  document.getElementById("k_prec").textContent = (prec * 100).toFixed(1) + "%";
  document.getElementById("k_rec").textContent = (rec * 100).toFixed(1) + "%";
  document.getElementById("k_f1").textContent = (f1 * 100).toFixed(1) + "%";
}

function _setupCanvas(canvasId) {
  const c = document.getElementById(canvasId);
  if (!c) return null;
  if (!c.dataset.logicalW) {
    c.dataset.logicalW = String(c.width);
    c.dataset.logicalH = String(c.height);
  }
  const W = Number(c.dataset.logicalW);
  const H = Number(c.dataset.logicalH);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) {
    c.width = Math.round(W * dpr);
    c.height = Math.round(H * dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  return { c, ctx, W, H };
}

function _roundTopRect(ctx, x, y, w, h, r = 5) {
  if (h <= 0 || w <= 0) return;
  const rad = Math.min(r, w / 2, h);
  ctx.beginPath();
  ctx.moveTo(x, y + h);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h);
  ctx.closePath();
}

function _drawDashedGrid(ctx, pL, pR, pT, pB, W, H, steps = 4) {
  const plotH = H - pT - pB;
  ctx.save();
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  for (let i = 0; i <= steps; i++) {
    const y = pT + (i / steps) * plotH;
    ctx.beginPath();
    ctx.moveTo(pL, y);
    ctx.lineTo(W - pR, y);
    ctx.stroke();
  }
  ctx.restore();
}

function drawLossChart() {
  const cv = _setupCanvas("lossCanvas");
  if (!cv) return;
  const { ctx, W, H } = cv;
  const pL = 44, pR = 16, pT = 28, pB = 26;
  const tr = lossData.train, va = lossData.val, n = tr.length;
  if (!n) return;
  const maxY = Math.min(1.5, Math.max(...tr, ...va) * 1.08);
  const xOf = (i) => pL + (i / Math.max(1, n - 1)) * (W - pL - pR);
  const yOf = (v) => H - pB - (Math.min(maxY, v) / Math.max(0.01, maxY)) * (H - pT - pB);

  _drawDashedGrid(ctx, pL, pR, pT, pB, W, H, 4);
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI";
  for (let k = 0; k <= 4; k++) {
    const val = (k / 4) * maxY, y = yOf(val);
    ctx.fillText(val.toFixed(2), 6, y + 4);
  }
  const line = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.lineJoin = "round"; ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
    ctx.stroke();
  };
  line(tr, "#2563eb"); line(va, "#dc2626");

  if (lossData.bestEpoch >= 1 && lossData.bestEpoch <= n) {
    const bx = xOf(lossData.bestEpoch - 1);
    ctx.strokeStyle = "#059669"; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(bx, pT); ctx.lineTo(bx, H - pB); ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.font = "600 11px Segoe UI";
  ctx.fillStyle = "#2563eb"; ctx.fillText("● Train Loss", pL + 6, 16);
  ctx.fillStyle = "#dc2626"; ctx.fillText("● Val Loss", pL + 95, 16);
  ctx.fillStyle = "#059669"; ctx.fillText(`| Best Epoch ${lossData.bestEpoch}`, pL + 172, 16);
}

async function retrainModel() {
  const btn = document.getElementById("btn_retrain");
  btn.disabled = true; btn.textContent = "Đang học...";
  const res = await fetch("/api/retrain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      lr: parseFloat(document.getElementById("rt_lr").value),
      epochs: parseInt(document.getElementById("rt_ep").value, 10),
    }),
  });
  const out = await res.json();
  lossData = { train: out.train_losses, val: out.val_losses, bestEpoch: out.best_epoch };
  document.getElementById("lbl_best_ep").textContent = `MLP Sandbox Best: Ep ${out.best_epoch} / ${out.epochs_ran}`;
  document.getElementById("lbl_grad").textContent =
    `${SUMMARY.checks_passed}/${SUMMARY.checks_total} ĐẠT • ${out.grad_check.max_error}`;
  drawLossChart();
  document.getElementById("rt_status").textContent =
    `Đã huấn luyện xong MLP NumPy (lr=${out.lr}, dừng ep ${out.epochs_ran}, Holdout AUC=${out.final_auc}, F1=${out.final_f1}%).`;
  btn.disabled = false; btn.textContent = "Huấn luyện lại";
}

/* ==================== TAB 3: TỔNG QUAN & ROI ==================== */
function drawMonthChart() {
  const cv = _setupCanvas("monthCanvas");
  if (!cv) return;
  const { ctx, W, H } = cv;
  const pL = 44, pR = 20, pT = 26, pB = 30;
  const stats = (SUMMARY.dashboard && SUMMARY.dashboard.monthly_stats) || [];
  if (!stats.length) return;

  const rates = stats.map((s) => s.return_rate * 100);
  const minY = Math.max(0, Math.floor(Math.min(...rates) - 4));
  const maxY = Math.ceil(Math.max(...rates) + 4);
  const xStart = pL + 18, xEnd = W - pR - 18;
  const xOf = (i) => xStart + (i / Math.max(1, stats.length - 1)) * (xEnd - xStart);
  const yOf = (v) => H - pB - ((v - minY) / Math.max(1, maxY - minY)) * (H - pT - pB);

  _drawDashedGrid(ctx, pL, pR, pT, pB, W, H, 4);
  ctx.fillStyle = "#64748b"; ctx.font = "11px Segoe UI";
  for (let k = 0; k <= 4; k++) {
    const val = minY + (k / 4) * (maxY - minY), y = yOf(val);
    ctx.fillText(val.toFixed(0) + "%", 6, y + 4);
  }

  const areaGrad = ctx.createLinearGradient(0, pT, 0, H - pB);
  areaGrad.addColorStop(0, "rgba(37, 99, 235, 0.22)");
  areaGrad.addColorStop(1, "rgba(37, 99, 235, 0.01)");
  ctx.beginPath();
  rates.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
  ctx.lineTo(xOf(rates.length - 1), H - pB);
  ctx.lineTo(xOf(0), H - pB);
  ctx.closePath();
  ctx.fillStyle = areaGrad;
  ctx.fill();

  ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 2.6; ctx.lineJoin = "round"; ctx.beginPath();
  rates.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
  ctx.stroke();

  rates.forEach((v, i) => {
    const x = xOf(i), y = yOf(v);
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(x, y, 4.2, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#0f2342"; ctx.font = "600 11px Segoe UI";
    ctx.fillText(v.toFixed(1) + "%", x - 14, y - 10);
    ctx.fillStyle = "#475569"; ctx.font = "11px Segoe UI";
    ctx.fillText(stats[i].order_month, x - 7, H - 8);
  });
}

function calcRoi() {
  const orders = Math.max(0, parseFloat(document.getElementById("roi_orders").value || "6000"));
  const baseRate = Math.max(0, Math.min(100, parseFloat(document.getElementById("roi_base").value || "20.3")));
  const red = Math.max(0, Math.min(100, parseFloat(document.getElementById("roi_red").value || "35")));
  const cost = Math.max(0, parseFloat(document.getElementById("roi_cost").value || "50000"));
  const alertCost = Math.max(0, parseFloat(document.getElementById("roi_alert_cost").value || "0"));
  const alertShare = SUMMARY.n_final ? (SUMMARY.flagged_final / SUMMARY.n_final) : 0.286;

  const beforeRet = orders * (baseRate / 100);
  const prevented = beforeRet * (red / 100);
  const afterRet = Math.max(0, beforeRet - prevented);
  const beforeCost = beforeRet * cost;
  const afterCost = afterRet * cost + orders * alertShare * alertCost;
  const netMonth = beforeCost - afterCost;
  const netYear = netMonth * 12;

  document.getElementById("roi_before_n").textContent = `${Math.round(beforeRet).toLocaleString("vi-VN")} đơn/tháng`;
  document.getElementById("roi_after_n").textContent = `${Math.round(afterRet).toLocaleString("vi-VN")} đơn/tháng`;
  document.getElementById("roi_prev_n").textContent = `${Math.round(prevented).toLocaleString("vi-VN")} đơn/tháng`;
  document.getElementById("roi_before_c").textContent = fmtVnd(beforeCost);
  document.getElementById("roi_after_c").textContent = fmtVnd(afterCost);
  document.getElementById("roi_bar_after").style.width =
    beforeCost > 0 ? Math.min(100, Math.max(4, (afterCost / beforeCost) * 100)).toFixed(1) + "%" : "0%";
  document.getElementById("roi_net_month").textContent = fmtVnd(netMonth);
  document.getElementById("roi_net_year").textContent = `Tương đương ${fmtVnd(netYear)} / năm`;
}

/* ==================== TAB 4: TRỰC QUAN HÓA DỮ LIỆU (EDA) ==================== */
let currentVizData = SUMMARY.viz_default || null;

const VIZ_DATASET_NAMES = {
  raw: "Dữ liệu gốc (3.000 đơn)",
  train: "Tập Train (1.800 đơn)",
  val: "Tập Validation (600 đơn)",
  test: "Final Holdout (1.000 đơn)",
  all: "Toàn bộ (4.000 đơn)",
};

function _clearCanvasWithEmptyMsg(canvasId, msg) {
  const cv = _setupCanvas(canvasId);
  if (!cv) return null;
  const { ctx, W, H } = cv;
  if (msg) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText(msg, W / 2, H / 2);
    ctx.textAlign = "left";
  }
  return ctx;
}

async function loadVizData() {
  const ds = document.getElementById("viz_dataset").value;
  const shoe = document.getElementById("viz_shoe_type").value;
  const pay = document.getElementById("viz_payment").value;
  const params = new URLSearchParams({ dataset: ds, shoe_type: shoe, payment_method: pay });
  const res = await fetch(`/api/viz_data?${params.toString()}`);
  currentVizData = await res.json();
  renderAllVizCharts();
}

function resetVizFilters() {
  document.getElementById("viz_dataset").value = "raw";
  document.getElementById("viz_shoe_type").value = "all";
  document.getElementById("viz_payment").value = "all";
  loadVizData();
}

function renderAllVizCharts() {
  if (!currentVizData) return;
  const k = currentVizData.kpis || {};
  const total = Number(k.total || 0);
  document.getElementById("vz_total").textContent = total.toLocaleString("vi-VN");
  document.getElementById("vz_returned").textContent = Number(k.returned_count || 0).toLocaleString("vi-VN");
  document.getElementById("vz_ret_rate").textContent = `Tỷ lệ hoàn: ${Number(k.return_rate_pct || 0).toFixed(1)}%`;
  document.getElementById("vz_mismatch").textContent = `${Number(k.size_mismatch_pct || 0).toFixed(1)}%`;
  document.getElementById("vz_cod").textContent = `${Number(k.cod_pct || 0).toFixed(1)}% COD`;
  document.getElementById("vz_avg_price").textContent = `Giá trị TB: ${fmtVnd(k.avg_price_vnd || 0)}`;

  const parts = [VIZ_DATASET_NAMES[currentVizData.dataset] || "Dữ liệu"];
  if (currentVizData.shoe_type && currentVizData.shoe_type !== "all") parts.push(currentVizData.shoe_type);
  if (currentVizData.payment_method && currentVizData.payment_method !== "all") parts.push(currentVizData.payment_method);
  document.getElementById("vz_scope_note").textContent = parts.join(" · ");

  renderVizShoeChart();
  renderVizGroupChart();
  renderVizHistChart();
  renderVizCorrChart();
  renderVizHeatmap();
  renderVizStatsTable();
}

function renderVizShoeChart() {
  const stats = (currentVizData && currentVizData.shoe_type_stats) || [];
  if (!stats.length) {
    _clearCanvasWithEmptyMsg("vizShoeCanvas", "Không có dữ liệu khớp bộ lọc.");
    return;
  }
  const cv = _setupCanvas("vizShoeCanvas");
  if (!cv) return;
  const { ctx, W, H } = cv;
  const pL = 44, pR = 42, pT = 28, pB = 34;

  const maxCnt = Math.max(...stats.map((s) => s.count), 1) * 1.18;
  const maxRate = Math.max(35, Math.ceil(Math.max(...stats.map((s) => s.return_rate_pct)) / 10) * 10);
  const plotW = W - pL - pR;
  const plotH = H - pT - pB;
  const slotW = plotW / stats.length;
  const barW = Math.min(46, slotW * 0.52);

  _drawDashedGrid(ctx, pL, pR, pT, pB, W, H, 4);
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI";
  for (let i = 0; i <= 4; i++) {
    const y = pT + (i / 4) * plotH;
    const cntVal = Math.round(((4 - i) / 4) * maxCnt);
    const rateVal = ((4 - i) / 4) * maxRate;
    ctx.fillText(String(cntVal), 6, y + 4);
    ctx.fillText(`${rateVal.toFixed(0)}%`, W - pR + 6, y + 4);
  }

  const pts = [];
  stats.forEach((s, idx) => {
    const cx = pL + (idx + 0.5) * slotW;
    const bh = (s.count / maxCnt) * plotH;
    const bx = cx - barW / 2;
    const by = H - pB - bh;
    const grad = ctx.createLinearGradient(0, by, 0, H - pB);
    grad.addColorStop(0, "#60a5fa");
    grad.addColorStop(1, "#bfdbfe");
    ctx.fillStyle = grad;
    _roundTopRect(ctx, bx, by, barW, bh, 6);
    ctx.fill();

    ctx.fillStyle = "#1e3a8a";
    ctx.font = "600 11px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText(String(s.count), cx, Math.max(pT + 10, by - 4));
    ctx.fillStyle = "#334155";
    ctx.font = "600 11px Segoe UI";
    ctx.fillText(s.label, cx, H - 12);

    const ry = H - pB - (s.return_rate_pct / maxRate) * plotH;
    pts.push({ x: cx, y: ry, rate: s.return_rate_pct });
  });

  ctx.strokeStyle = "#ea580c";
  ctx.lineWidth = 2.5;
  ctx.lineJoin = "round";
  ctx.beginPath();
  pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
  ctx.stroke();

  pts.forEach((p) => {
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(p.x, p.y, 4.8, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#ea580c";
    ctx.beginPath(); ctx.arc(p.x, p.y, 3.6, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#9a3412";
    ctx.font = "bold 11px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText(`${p.rate.toFixed(1)}%`, p.x, Math.max(pT + 10, p.y - 9));
  });
  ctx.textAlign = "left";
}

function renderVizGroupChart() {
  const key = document.getElementById("viz_group_by").value;
  const stats = (currentVizData && currentVizData.groups && currentVizData.groups[key]) || [];
  if (!stats.length) {
    _clearCanvasWithEmptyMsg("vizGroupCanvas", "Không có dữ liệu khớp bộ lọc.");
    return;
  }
  const cv = _setupCanvas("vizGroupCanvas");
  if (!cv) return;
  const { ctx, W, H } = cv;
  const pL = 44, pR = 16, pT = 28, pB = 38;

  const maxRate = Math.max(30, Math.ceil(Math.max(...stats.map((s) => s.return_rate_pct)) / 10) * 10);
  const plotW = W - pL - pR;
  const plotH = H - pT - pB;
  const slotW = plotW / stats.length;
  const barW = Math.min(54, slotW * 0.56);

  _drawDashedGrid(ctx, pL, pR, pT, pB, W, H, 4);
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI";
  for (let i = 0; i <= 4; i++) {
    const y = pT + (i / 4) * plotH;
    ctx.fillText(`${(((4 - i) / 4) * maxRate).toFixed(0)}%`, 6, y + 4);
  }

  stats.forEach((s, idx) => {
    const cx = pL + (idx + 0.5) * slotW;
    const bh = (s.return_rate_pct / maxRate) * plotH;
    const bx = cx - barW / 2;
    const by = H - pB - bh;
    const grad = ctx.createLinearGradient(0, by, 0, H - pB);
    if (s.return_rate_pct >= 30) {
      grad.addColorStop(0, "#ef4444");
      grad.addColorStop(1, "#b91c1c");
    } else if (s.return_rate_pct >= 20) {
      grad.addColorStop(0, "#f59e0b");
      grad.addColorStop(1, "#d97706");
    } else {
      grad.addColorStop(0, "#14b8a6");
      grad.addColorStop(1, "#0f766e");
    }
    ctx.fillStyle = grad;
    _roundTopRect(ctx, bx, by, barW, bh, 6);
    ctx.fill();

    ctx.fillStyle = "#0f2342";
    ctx.font = "bold 11px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText(`${s.return_rate_pct.toFixed(1)}%`, cx, Math.max(pT + 10, by - 4));

    ctx.fillStyle = "#334155";
    ctx.font = "600 10.5px Segoe UI";
    const shortLbl = s.label.length > 15 ? s.label.slice(0, 14) + "…" : s.label;
    ctx.fillText(shortLbl, cx, H - 18);
    ctx.fillStyle = "#64748b";
    ctx.font = "10.5px Segoe UI";
    ctx.fillText(`(${s.count})`, cx, H - 5);
  });
  ctx.textAlign = "left";
}

function renderVizHistChart() {
  const hist = (currentVizData && currentVizData.return_rate_hist) || {};
  const labels = hist.labels || [];
  if (!labels.length) {
    _clearCanvasWithEmptyMsg("vizHistCanvas", "Không có dữ liệu khớp bộ lọc.");
    return;
  }
  const cv = _setupCanvas("vizHistCanvas");
  if (!cv) return;
  const { ctx, W, H } = cv;
  const pL = 42, pR = 16, pT = 28, pB = 34;

  const c0 = hist.not_returned || [];
  const c1 = hist.returned || [];
  const totals = labels.map((_, i) => (c0[i] || 0) + (c1[i] || 0));
  const maxTot = Math.max(...totals, 1) * 1.14;
  const plotW = W - pL - pR;
  const plotH = H - pT - pB;
  const slotW = plotW / labels.length;
  const barW = Math.max(12, slotW * 0.66);

  _drawDashedGrid(ctx, pL, pR, pT, pB, W, H, 4);
  ctx.fillStyle = "#64748b";
  ctx.font = "11px Segoe UI";
  for (let i = 0; i <= 4; i++) {
    const y = pT + (i / 4) * plotH;
    ctx.fillText(String(Math.round(((4 - i) / 4) * maxTot)), 6, y + 4);
  }

  labels.forEach((lbl, idx) => {
    const cx = pL + (idx + 0.5) * slotW;
    const bx = cx - barW / 2;
    const h0 = ((c0[idx] || 0) / maxTot) * plotH;
    const h1 = ((c1[idx] || 0) / maxTot) * plotH;
    const y0 = H - pB - h0;
    const y1 = y0 - h1;

    ctx.fillStyle = "#cbd5e1";
    ctx.fillRect(bx, y0, barW, h0);
    ctx.fillStyle = "#dc2626";
    _roundTopRect(ctx, bx, y1, barW, h1, 4);
    ctx.fill();

    ctx.fillStyle = "#475569";
    ctx.font = "10px Segoe UI";
    ctx.textAlign = "center";
    ctx.fillText(lbl.replace("%", ""), cx, H - 12);
    if (totals[idx] > 0) {
      ctx.fillStyle = "#991b1b";
      ctx.font = "600 10px Segoe UI";
      ctx.fillText(`${hist.return_rate_pct[idx].toFixed(0)}%`, cx, Math.max(pT + 9, y1 - 3));
    }
  });

  ctx.textAlign = "left";
  ctx.font = "600 11px Segoe UI";
  ctx.fillStyle = "#64748b"; ctx.fillText("■ Không hoàn", pL + 6, 16);
  ctx.fillStyle = "#dc2626"; ctx.fillText("■ Có hoàn (% hoàn thực tế trên đỉnh cột)", pL + 95, 16);
}

function renderVizCorrChart() {
  const rows = ((currentVizData && currentVizData.pearson_with_returned) || []).slice(0, 9);
  if (!rows.length) {
    _clearCanvasWithEmptyMsg("vizCorrCanvas", "Không có dữ liệu khớp bộ lọc.");
    return;
  }
  const cv = _setupCanvas("vizCorrCanvas");
  if (!cv) return;
  const { ctx, W, H } = cv;
  const pL = 140, pR = 48, pT = 20, pB = 20;

  const maxAbs = Math.max(0.35, ...rows.map((r) => Math.abs(r.r)));
  const plotW = W - pL - pR;
  const midX = pL + plotW * 0.42;
  const halfNeg = midX - pL;
  const halfPos = W - pR - midX;
  const rowH = (H - pT - pB) / rows.length;
  const barH = Math.min(16, rowH * 0.62);

  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(midX, pT); ctx.lineTo(midX, H - pB); ctx.stroke();

  rows.forEach((item, idx) => {
    const cy = pT + (idx + 0.5) * rowH;
    const by = cy - barH / 2;
    const val = Number(item.r || 0);
    const scale = Math.abs(val) / maxAbs;
    const w = val >= 0 ? scale * halfPos : scale * halfNeg;

    ctx.fillStyle = "#334155";
    ctx.font = "500 11px Segoe UI";
    ctx.textAlign = "right";
    const lbl = item.label.length > 20 ? item.label.slice(0, 19) + "…" : item.label;
    ctx.fillText(lbl, pL - 8, cy + 4);

    if (val >= 0) {
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(midX, by, w, barH);
      ctx.fillStyle = "#991b1b";
      ctx.font = "600 11px Segoe UI";
      ctx.textAlign = "left";
      ctx.fillText(`+${val.toFixed(3)}`, midX + w + 5, cy + 4);
    } else {
      ctx.fillStyle = "#10b981";
      ctx.fillRect(midX - w, by, w, barH);
      ctx.fillStyle = "#065f46";
      ctx.font = "600 11px Segoe UI";
      ctx.textAlign = "right";
      ctx.fillText(val.toFixed(3), midX - w - 5, cy + 4);
    }
  });
  ctx.textAlign = "left";
}

function renderVizHeatmap() {
  const wrap = document.getElementById("viz_heatmap_wrap");
  if (!wrap) return;
  const cm = (currentVizData && currentVizData.correlation_matrix) || {};
  const labels = cm.labels || [];
  const mat = cm.matrix || [];
  if (!labels.length || !mat.length) {
    wrap.innerHTML = '<div class="muted">Không đủ dữ liệu để tính ma trận tương quan.</div>';
    return;
  }

  const head = `<tr><th class="hm-row-hdr">Biến</th>${labels.map((l) => `<th title="${escapeHtml(l)}">${escapeHtml(l)}</th>`).join("")}</tr>`;
  const body = mat
    .map((row, i) => {
      const cells = row
        .map((v, j) => {
          const val = Number(v || 0);
          let bg = "#ffffff";
          let fg = "#1e293b";
          if (i === j) {
            bg = "#0f2942";
            fg = "#ffffff";
          } else if (val > 0) {
            const alpha = Math.min(0.85, Math.abs(val) * 1.15);
            bg = `rgba(220, 38, 38, ${alpha.toFixed(2)})`;
            fg = alpha > 0.45 ? "#ffffff" : "#7f1d1d";
          } else if (val < 0) {
            const alpha = Math.min(0.85, Math.abs(val) * 1.15);
            bg = `rgba(37, 99, 235, ${alpha.toFixed(2)})`;
            fg = alpha > 0.45 ? "#ffffff" : "#1e3a8a";
          }
          return `<td style="background:${bg};color:${fg};" title="${escapeHtml(labels[i])} vs ${escapeHtml(labels[j])}: r = ${val.toFixed(2)}">${val.toFixed(2)}</td>`;
        })
        .join("");
      return `<tr><th class="hm-row-hdr">${escapeHtml(labels[i])}</th>${cells}</tr>`;
    })
    .join("");
  wrap.innerHTML = `<table class="hm-tbl"><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

function renderVizStatsTable() {
  const tbody = document.getElementById("viz_stats_tbody");
  if (!tbody) return;
  const rows = (currentVizData && currentVizData.numeric_summary) || [];
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="9" class="muted">Không có dữ liệu khớp bộ lọc.</td></tr>';
    return;
  }
  const fmtStat = (key, val) => {
    if (key === "order_price") return Math.round(val).toLocaleString("vi-VN");
    if (key === "customer_return_rate") return `${(val * 100).toFixed(1)}%`;
    return Number(val).toFixed(2);
  };
  tbody.innerHTML = rows
    .map((r) => {
      const rCol = r.r > 0.05 ? "#b91c1c" : r.r < -0.05 ? "#047857" : "#334155";
      return `
        <tr>
          <td style="text-align:left;"><strong>${escapeHtml(r.label)}</strong></td>
          <td>${fmtStat(r.key, r.mean)}</td>
          <td>${fmtStat(r.key, r.std)}</td>
          <td>${fmtStat(r.key, r.min)}</td>
          <td>${fmtStat(r.key, r.q25)}</td>
          <td>${fmtStat(r.key, r.median)}</td>
          <td>${fmtStat(r.key, r.q75)}</td>
          <td>${fmtStat(r.key, r.max)}</td>
          <td style="color:${rCol};font-weight:700;">${r.r >= 0 ? "+" : ""}${Number(r.r).toFixed(3)}</td>
        </tr>`;
    })
    .join("");
}

window.addEventListener("DOMContentLoaded", () => {
  onSelectOrder();
  uploadBatch(true);
  updateConfusionMatrix();
  calcRoi();
  renderAllVizCharts();
});
