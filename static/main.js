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
  fill.style.background = d.label === 1 ? "#dc2626" : "#059669";

  const bullets = [...(d.ood?.warnings || []).map((w) => `[OOD] ${w}`), ...(d.risk_factors || [])];
  if (bullets.length === 0) {
    bullets.push("Các chỉ số đơn hàng nằm trong vùng an toàn.");
  }
  document.getElementById("warn_list").innerHTML = bullets.slice(0, 5).map((w) => `<li>${w}</li>`).join("");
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
          <span class="shap-lbl" title="${f.label} (${f.value})">${f.label} (${f.value})</span>
          <div class="shap-track"><div class="shap-mid"></div><div class="shap-bar ${cls}" style="width:${pct}%;"></div></div>
          <span class="shap-val ${cls}">${f.display}</span>
        </div>`;
    })
    .join("");

  // Render 6-model compact pills
  document.getElementById("cmp_pills").innerHTML = (d.model_compare || [])
    .map((m) => {
      const cls = `${m.active ? "active " : ""}${m.label === 1 ? "risk" : "safe"}`;
      return `<span class="cmp-pill ${cls}">${m.name}: ${m.prob_pct}%</span>`;
    })
    .join("");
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

function renderBatchTable() {
  const filter = document.getElementById("batch_filter").value;
  const rows = lastBatchRows
    .map((r, idx) => ({ r, idx }))
    .filter(({ r }) => {
      if (filter === "high") return r.label === 1;
      if (filter === "ood") return r.is_ood;
      return true;
    });

  document.getElementById("batch_tbody").innerHTML = rows
    .slice(0, 200)
    .map(
      ({ r, idx }) => `
      <tr onclick="inspectBatchRow(${idx})">
        <td><strong>${r.order_id}</strong></td>
        <td>${r.shoe_type}</td>
        <td>${r.ordered_size}/${r.usual_size}${r.size_diff > 0 ? ` (lệch ${r.size_diff})` : ""}</td>
        <td>${r.payment_short}</td>
        <td>${r.order_price_fmt}</td>
        <td><strong>${r.probability_pct}%</strong></td>
        <td>${r.label === 1 ? '<span class="tag-hi">CẦN XÁC NHẬN</span>' : '<span class="tag-ok">AN TOÀN</span>'}</td>
      </tr>`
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

function drawLossChart() {
  const c = document.getElementById("lossCanvas");
  if (!c) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 42, pR = 14, pT = 26, pB = 26;
  ctx.clearRect(0, 0, W, H);
  const tr = lossData.train, va = lossData.val, n = tr.length;
  if (!n) return;
  const maxY = Math.min(1.5, Math.max(...tr, ...va) * 1.08);
  const xOf = (i) => pL + (i / Math.max(1, n - 1)) * (W - pL - pR);
  const yOf = (v) => H - pB - (Math.min(maxY, v) / Math.max(0.01, maxY)) * (H - pT - pB);

  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "11px Segoe UI";
  for (let k = 0; k <= 4; k++) {
    const val = (k / 4) * maxY, y = yOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.fillText(val.toFixed(2), 6, y + 4);
  }
  const line = (arr, col) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
    ctx.stroke();
  };
  line(tr, "#2563eb"); line(va, "#dc2626");

  if (lossData.bestEpoch >= 1 && lossData.bestEpoch <= n) {
    const bx = xOf(lossData.bestEpoch - 1);
    ctx.strokeStyle = "#059669"; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(bx, pT); ctx.lineTo(bx, H - pB); ctx.stroke();
    ctx.setLineDash([]);
  }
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
  const c = document.getElementById("monthCanvas");
  if (!c) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height, pL = 44, pR = 20, pT = 26, pB = 30;
  ctx.clearRect(0, 0, W, H);
  const stats = (SUMMARY.dashboard && SUMMARY.dashboard.monthly_stats) || [];
  if (!stats.length) return;

  const rates = stats.map((s) => s.return_rate * 100);
  const minY = Math.max(0, Math.floor(Math.min(...rates) - 4));
  const maxY = Math.ceil(Math.max(...rates) + 4);
  const xStart = pL + 16, xEnd = W - pR - 16;
  const xOf = (i) => xStart + (i / Math.max(1, stats.length - 1)) * (xEnd - xStart);
  const yOf = (v) => H - pB - ((v - minY) / Math.max(1, maxY - minY)) * (H - pT - pB);

  ctx.strokeStyle = "#e2e8f0"; ctx.fillStyle = "#64748b"; ctx.font = "11px Segoe UI";
  for (let k = 0; k <= 4; k++) {
    const val = minY + (k / 4) * (maxY - minY), y = yOf(val);
    ctx.beginPath(); ctx.moveTo(pL, y); ctx.lineTo(W - pR, y); ctx.stroke();
    ctx.fillText(val.toFixed(0) + "%", 6, y + 4);
  }
  ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 2.5; ctx.beginPath();
  rates.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
  ctx.stroke();

  rates.forEach((v, i) => {
    const x = xOf(i), y = yOf(v);
    ctx.fillStyle = "#2563eb";
    ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#0f2942";
    ctx.fillText(v.toFixed(1) + "%", x - 14, y - 9);
    ctx.fillStyle = "#475569";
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

window.addEventListener("DOMContentLoaded", () => {
  onSelectOrder();
  uploadBatch(true);
  updateConfusionMatrix();
  calcRoi();
});
