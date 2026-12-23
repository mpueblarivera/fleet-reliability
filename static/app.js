(() => {
  "use strict";

  const I18N = {
    en: {
      nav_docs: "API Docs",
      health_checking: "CHECKING /health",
      health_healthy: "HEALTHY",
      health_unhealthy: "UNHEALTHY",
      health_offline: "UNREACHABLE",
      control_title: "Telemetry Input",
      control_subtitle: "Sensor parameters for real-time failure risk inference.",
      presets_label: "Verified regimes",
      preset_normal: "Normal",
      preset_inspection: "Inspection / HDF Risk",
      preset_critical: "Critical / OSF Risk",
      label_machine_id: "Machine ID",
      hint_machine_id: "1 to 64 characters. Asset identifier on site.",
      label_machine_type: "Machine type",
      hint_machine_type: "Quality / criticality tier: L (Low), M (Medium), H (High).",
      label_air_temp: "Air temperature (K)",
      label_process_temp: "Process temperature (K)",
      label_rpm: "Rotational speed (RPM)",
      label_torque: "Torque (Nm)",
      label_tool_wear: "Tool wear (min)",
      submit_btn: "Evaluate risk",
      submit_loading: "Evaluating…",
      output_title: "Condition Assessment",
      output_subtitle: "Calibrated failure probability, decision thresholds, and derived physical diagnostics.",
      empty_heading: "Awaiting telemetry submission",
      empty_body: "Submit asset sensor parameters or select a verified regime on the left rail to run POST /predict and inspect the operational assessment.",
      empty_item_1: "Operational status badge, criticality level, model version, and UTC timestamp",
      empty_item_2: "Calibrated failure risk score plotted against active warning and critical thresholds",
      empty_item_3: "Prescriptive Condition-Based Maintenance (CBM) directive",
      empty_item_4: "Derived physics ledger (power, thermal delta, strain index, heat stress ratio)",
      meta_machine: "Asset",
      meta_criticality: "Criticality",
      meta_version: "Model",
      meta_timestamp: "UTC Timestamp",
      kpi_label: "Calibrated failure risk score",
      directive_label: "Recommended CBM action",
      physics_label: "Derived physics ledger",
      th_variable: "Variable",
      th_limit: "Reference limit",
      th_value: "Value",
      th_unit: "Unit",
      var_power: "Mechanical power",
      lim_power: "PWF range: 3.5 – 9.0",
      var_temp_diff: "Temperature difference",
      lim_temp_diff: "HDF limit: ≥ 8.6",
      var_strain: "Strain index",
      lim_strain: "OSF: L:11k / M:12k / H:13k",
      var_heat: "Heat stress ratio",
      lim_heat: "Speed-normalized",
      status_NORMAL: "Normal operation",
      status_INSPECTION_REQUIRED: "Inspection required",
      status_CRITICAL_INTERVENTION: "Critical intervention",
      err_validation_title: "Validation error (HTTP 422)",
      err_service_title: "Service unavailable (HTTP 503)",
      err_server_title: "Inference error",
      err_network_title: "Network error",
      err_network_detail: "Could not reach the inference API. Verify the server is running.",
    },
    es: {
      nav_docs: "Docs API",
      health_checking: "VERIFICANDO /health",
      health_healthy: "OPERATIVO",
      health_unhealthy: "NO DISPONIBLE",
      health_offline: "SIN CONEXIÓN",
      control_title: "Entrada de Telemetría",
      control_subtitle: "Parámetros de sensores para inferencia de riesgo de falla en tiempo real.",
      presets_label: "Regímenes verificados",
      preset_normal: "Normal",
      preset_inspection: "Inspección / Riesgo HDF",
      preset_critical: "Crítico / Riesgo OSF",
      label_machine_id: "ID de equipo",
      hint_machine_id: "1 a 64 caracteres. Identificador del activo en faena.",
      label_machine_type: "Tipo de equipo",
      hint_machine_type: "Nivel de calidad / criticidad: L (Baja), M (Media), H (Alta).",
      label_air_temp: "Temperatura del aire (K)",
      label_process_temp: "Temperatura de proceso (K)",
      label_rpm: "Velocidad rotacional (RPM)",
      label_torque: "Torque (Nm)",
      label_tool_wear: "Desgaste de herramienta (min)",
      submit_btn: "Evaluar riesgo",
      submit_loading: "Evaluando…",
      output_title: "Evaluación de Condición",
      output_subtitle: "Probabilidad calibrada de falla, umbrales de decisión y diagnóstico físico derivado.",
      empty_heading: "Esperando envío de telemetría",
      empty_body: "Ingrese los parámetros del activo o seleccione un régimen verificado en el panel izquierdo para ejecutar POST /predict e inspeccionar la evaluación operativa.",
      empty_item_1: "Estado operativo, nivel de criticidad, versión del modelo y marca temporal UTC",
      empty_item_2: "Probabilidad calibrada de falla graficada contra los umbrales de alerta y crítico",
      empty_item_3: "Directiva prescriptiva de Mantenimiento Basado en Condición (CBM)",
      empty_item_4: "Registro de física derivada (potencia, delta térmico, índice de esfuerzo, estrés térmico)",
      meta_machine: "Activo",
      meta_criticality: "Criticidad",
      meta_version: "Modelo",
      meta_timestamp: "Fecha UTC",
      kpi_label: "Probabilidad calibrada de falla",
      directive_label: "Acción CBM recomendada",
      physics_label: "Registro de física derivada",
      th_variable: "Variable",
      th_limit: "Límite de referencia",
      th_value: "Valor",
      th_unit: "Unidad",
      var_power: "Potencia mecánica",
      lim_power: "Rango PWF: 3.5 – 9.0",
      var_temp_diff: "Diferencia térmica",
      lim_temp_diff: "Límite HDF: ≥ 8.6",
      var_strain: "Índice de esfuerzo",
      lim_strain: "OSF: L:11k / M:12k / H:13k",
      var_heat: "Razón de estrés térmico",
      lim_heat: "Normalizado por velocidad",
      status_NORMAL: "Operación normal",
      status_INSPECTION_REQUIRED: "Inspección requerida",
      status_CRITICAL_INTERVENTION: "Intervención crítica",
      err_validation_title: "Error de validación (HTTP 422)",
      err_service_title: "Servicio no disponible (HTTP 503)",
      err_server_title: "Error de inferencia",
      err_network_title: "Error de red",
      err_network_detail: "No fue posible conectar con la API de inferencia. Verifique que el servidor esté activo.",
    },
  };

  const PRESETS = {
    normal: {
      machine_id: "PUMP-NORMAL-01",
      machine_type: "M",
      air_temperature_k: 298.1,
      process_temperature_k: 308.6,
      rotational_speed_rpm: 1551,
      torque_nm: 42.8,
      tool_wear_min: 10,
    },
    inspection: {
      machine_id: "PUMP-INSPECT-02",
      machine_type: "L",
      air_temperature_k: 301.0,
      process_temperature_k: 309.5,
      rotational_speed_rpm: 1380,
      torque_nm: 45.0,
      tool_wear_min: 200,
    },
    critical: {
      machine_id: "MILL-SAG-CRITICAL",
      machine_type: "H",
      air_temperature_k: 304.5,
      process_temperature_k: 313.8,
      rotational_speed_rpm: 1200,
      torque_nm: 95.0,
      tool_wear_min: 240,
    },
  };

  const state = {
    lang: "en",
    health: {
      status: "loading",
      model_version: null,
      theta_warning: 0.01,
      theta_critical: 0.76,
    },
    lastPrediction: null,
  };

  const els = {
    healthIndicator: document.getElementById("health-indicator"),
    healthText: document.getElementById("health-text"),
    healthMeta: document.getElementById("health-meta"),
    langToggle: document.getElementById("lang-toggle"),
    form: document.getElementById("telemetry-form"),
    presetButtons: document.querySelectorAll(".preset-btn"),
    errorBox: document.getElementById("error-box"),
    errorTitle: document.getElementById("error-title"),
    errorDetail: document.getElementById("error-detail"),
    submitBtn: document.getElementById("submit-btn"),
    submitLabel: document.getElementById("submit-label"),
    emptyState: document.getElementById("empty-state"),
    resultPanel: document.getElementById("result-panel"),
    resStatusBadge: document.getElementById("res-status-badge"),
    resStatusLabel: document.getElementById("res-status-label"),
    resMachineId: document.getElementById("res-machine-id"),
    resCriticality: document.getElementById("res-criticality"),
    resModelVersion: document.getElementById("res-model-version"),
    resTimestamp: document.getElementById("res-timestamp"),
    resScore: document.getElementById("res-score"),
    gaugeFill: document.getElementById("gauge-fill"),
    gaugeWarn: document.getElementById("gauge-thresh-warn"),
    gaugeWarnLabel: document.getElementById("gauge-warn-label"),
    gaugeCrit: document.getElementById("gauge-thresh-crit"),
    gaugeCritLabel: document.getElementById("gauge-crit-label"),
    gaugeMarker: document.getElementById("gauge-marker"),
    directiveBlock: document.getElementById("directive-block"),
    resAction: document.getElementById("res-action"),
    physPower: document.getElementById("phys-power"),
    physTempDiff: document.getElementById("phys-temp-diff"),
    physStrain: document.getElementById("phys-strain"),
    physHeat: document.getElementById("phys-heat"),
  };

  function t(key) {
    return (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
  }

  function applyTranslations() {
    document.documentElement.lang = state.lang;
    document.querySelectorAll("[data-i18n]").forEach((node) => {
      const key = node.getAttribute("data-i18n");
      node.textContent = t(key);
    });

    document.querySelectorAll(".lang-option").forEach((opt) => {
      opt.classList.toggle(
        "lang-option--active",
        opt.getAttribute("data-lang") === state.lang
      );
    });

    renderHealthStatus();
    if (state.lastPrediction) {
      renderPrediction(state.lastPrediction);
    }
  }

  function renderHealthStatus() {
    const h = state.health;
    els.healthIndicator.className = "health-status";

    if (h.status === "HEALTHY") {
      els.healthIndicator.classList.add("health-status--healthy");
      els.healthText.textContent = t("health_healthy");
      const warn = Number(h.theta_warning).toFixed(2);
      const crit = Number(h.theta_critical).toFixed(2);
      els.healthMeta.textContent = `${h.model_version} · θw=${warn} · θc=${crit}`;
      els.healthMeta.hidden = false;
    } else if (h.status === "UNHEALTHY") {
      els.healthIndicator.classList.add("health-status--unhealthy");
      els.healthText.textContent = t("health_unhealthy");
      els.healthMeta.hidden = true;
    } else if (h.status === "OFFLINE") {
      els.healthIndicator.classList.add("health-status--unhealthy");
      els.healthText.textContent = t("health_offline");
      els.healthMeta.hidden = true;
    } else {
      els.healthIndicator.classList.add("health-status--loading");
      els.healthText.textContent = t("health_checking");
      els.healthMeta.hidden = true;
    }
  }

  async function hydrateHealth() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      if (res.ok && data.status === "HEALTHY") {
        state.health = {
          status: "HEALTHY",
          model_version: data.model_version || "unknown",
          theta_warning: Number(data.thresholds?.theta_warning ?? 0.01),
          theta_critical: Number(data.thresholds?.theta_critical ?? 0.76),
        };
      } else {
        state.health = {
          ...state.health,
          status: "UNHEALTHY",
        };
      }
    } catch (err) {
      console.error("Health check failed:", err);
      state.health = {
        ...state.health,
        status: "OFFLINE",
      };
    }
    renderHealthStatus();
  }

  function showError(title, detail) {
    els.errorTitle.textContent = title;
    els.errorDetail.textContent = detail;
    els.errorBox.hidden = false;
  }

  function clearError() {
    els.errorBox.hidden = true;
    els.errorTitle.textContent = "";
    els.errorDetail.textContent = "";
  }

  function formatValidationDetail(body) {
    if (!body) return "Request rejected.";
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((item) => {
          const loc = Array.isArray(item.loc)
            ? item.loc.filter((p) => p !== "body").join(".")
            : "field";
          return `${loc}: ${item.msg}`;
        })
        .join(" | ");
    }
    return JSON.stringify(body);
  }

  function applyPreset(presetKey) {
    const preset = PRESETS[presetKey];
    if (!preset) return;

    els.form.elements.machine_id.value = preset.machine_id;
    els.form.elements.air_temperature_k.value = preset.air_temperature_k;
    els.form.elements.process_temperature_k.value = preset.process_temperature_k;
    els.form.elements.rotational_speed_rpm.value = preset.rotational_speed_rpm;
    els.form.elements.torque_nm.value = preset.torque_nm;
    els.form.elements.tool_wear_min.value = preset.tool_wear_min;

    const radio = els.form.querySelector(
      `input[name="machine_type"][value="${preset.machine_type}"]`
    );
    if (radio) radio.checked = true;

    els.presetButtons.forEach((btn) => {
      btn.classList.toggle(
        "preset-btn--active",
        btn.getAttribute("data-preset") === presetKey
      );
    });
    clearError();
  }

  function renderPrediction(data) {
    state.lastPrediction = data;
    els.emptyState.hidden = true;
    els.resultPanel.hidden = false;

    const status = data.operational_status;
    els.resStatusBadge.textContent = status;
    els.resStatusBadge.className = "status-badge";
    els.directiveBlock.className = "directive-block";
    els.gaugeFill.className = "gauge-fill";

    if (status === "NORMAL") {
      els.resStatusBadge.classList.add("status-badge--normal");
      els.resStatusLabel.textContent = t("status_NORMAL");
    } else if (status === "INSPECTION_REQUIRED") {
      els.resStatusBadge.classList.add("status-badge--inspection");
      els.directiveBlock.classList.add("directive-block--inspection");
      els.gaugeFill.classList.add("gauge-fill--inspection");
      els.resStatusLabel.textContent = t("status_INSPECTION_REQUIRED");
    } else {
      els.resStatusBadge.classList.add("status-badge--critical");
      els.directiveBlock.classList.add("directive-block--critical");
      els.gaugeFill.classList.add("gauge-fill--critical");
      els.resStatusLabel.textContent = t("status_CRITICAL_INTERVENTION");
    }

    els.resMachineId.textContent = data.machine_id;
    els.resCriticality.textContent = data.criticality_level;
    els.resModelVersion.textContent = data.model_version;
    els.resTimestamp.textContent = data.timestamp;

    const score = Math.min(Math.max(Number(data.failure_risk_score), 0), 1);
    els.resScore.textContent = score.toFixed(4);

    const warn = Math.min(Math.max(Number(state.health.theta_warning), 0), 1);
    const crit = Math.min(Math.max(Number(state.health.theta_critical), 0), 1);
    const pct = (score * 100).toFixed(2) + "%";

    els.gaugeFill.style.width = pct;
    els.gaugeMarker.style.left = pct;
    els.gaugeWarn.style.left = (warn * 100).toFixed(2) + "%";
    els.gaugeWarnLabel.textContent = `θw ${warn.toFixed(2)}`;
    els.gaugeCrit.style.left = (crit * 100).toFixed(2) + "%";
    els.gaugeCritLabel.textContent = `θc ${crit.toFixed(2)}`;

    els.resAction.textContent = data.recommended_cbm_action;

    const phys = data.derived_physics || {};
    els.physPower.textContent = Number(phys.mechanical_power_kw ?? 0).toFixed(4);
    els.physTempDiff.textContent = Number(phys.temperature_difference_k ?? 0).toFixed(2);
    els.physStrain.textContent = Number(phys.strain_index_min_nm ?? 0).toFixed(2);
    els.physHeat.textContent = Number(phys.heat_stress_ratio ?? 0).toFixed(6);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    clearError();

    const checkedType = els.form.querySelector('input[name="machine_type"]:checked');
    const payload = {
      machine_id: els.form.elements.machine_id.value.trim(),
      machine_type: checkedType ? checkedType.value : "M",
      air_temperature_k: Number(els.form.elements.air_temperature_k.value),
      process_temperature_k: Number(els.form.elements.process_temperature_k.value),
      rotational_speed_rpm: Number(els.form.elements.rotational_speed_rpm.value),
      torque_nm: Number(els.form.elements.torque_nm.value),
      tool_wear_min: Number(els.form.elements.tool_wear_min.value),
    };

    els.submitBtn.disabled = true;
    els.submitLabel.textContent = t("submit_loading");

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const body = await res.json().catch(() => null);
      if (!res.ok) {
        if (res.status === 422) {
          showError(t("err_validation_title"), formatValidationDetail(body));
        } else if (res.status === 503) {
          showError(t("err_service_title"), formatValidationDetail(body));
        } else {
          showError(
            `${t("err_server_title")} (HTTP ${res.status})`,
            formatValidationDetail(body)
          );
        }
        return;
      }

      renderPrediction(body);
    } catch (_err) {
      showError(t("err_network_title"), t("err_network_detail"));
    } finally {
      els.submitBtn.disabled = false;
      els.submitLabel.textContent = t("submit_btn");
    }
  }

  const themeToggleBtn = document.getElementById("theme-toggle");

  function updateThemeAria() {
    if (!themeToggleBtn) return;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const label =
      state.lang === "es"
        ? isDark
          ? "Cambiar a modo claro"
          : "Cambiar a modo oscuro"
        : isDark
          ? "Switch to light mode"
          : "Switch to dark mode";
    themeToggleBtn.setAttribute("aria-label", label);
    themeToggleBtn.setAttribute("title", label);
  }

  function applyTheme(theme) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    updateThemeAria();
    try {
      window.localStorage.setItem("fr_theme", resolved);
    } catch (_err) {
      // Ignore storage errors in restricted browsing contexts.
    }
  }

  let initialTheme = "light";
  try {
    const savedTheme = window.localStorage.getItem("fr_theme");
    if (savedTheme === "dark" || savedTheme === "light") {
      initialTheme = savedTheme;
    }
  } catch (_err) {
    initialTheme = "light";
  }
  applyTheme(initialTheme);

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });
  }

  els.langToggle.addEventListener("click", () => {
    state.lang = state.lang === "en" ? "es" : "en";
    applyTranslations();
    updateThemeAria();
  });

  els.presetButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      applyPreset(btn.getAttribute("data-preset"));
    });
  });

  els.form.addEventListener("input", () => {
    els.presetButtons.forEach((btn) => btn.classList.remove("preset-btn--active"));
  });

  els.form.addEventListener("submit", handleSubmit);

  applyTranslations();
  hydrateHealth();
})();
