(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };

  var els = {
    healthBadge: $("healthBadge"),
    healthText: $("healthText"),
    uploadLimits: $("uploadLimits"),
    dropzone: $("dropzone"),
    fileInput: $("fileInput"),
    filePreview: $("filePreview"),
    previewImg: $("previewImg"),
    fileName: $("fileName"),
    fileMeta: $("fileMeta"),
    removeFile: $("removeFile"),
    modelVariant: $("modelVariant"),
    variantHint: $("variantHint"),
    overlayAlpha: $("overlayAlpha"),
    alphaValue: $("alphaValue"),
    minArea: $("minArea"),
    minAreaValue: $("minAreaValue"),
    drawBoxes: $("drawBoxes"),
    submitBtn: $("submitBtn"),
    errorBox: $("errorBox"),
    errorTitle: $("errorTitle"),
    errorMessage: $("errorMessage"),
    errorMeta: $("errorMeta"),
    emptyState: $("emptyState"),
    resultsContent: $("resultsContent"),
    dominantCard: $("dominantCard"),
    dominantSwatch: $("dominantSwatch"),
    dominantName: $("dominantName"),
    dominantEn: $("dominantEn"),
    dominantShare: $("dominantShare"),
    dominantCi: $("dominantCi"),
    dominantMeter: $("dominantMeter"),
    dominantConfidence: $("dominantConfidence"),
    inferenceTime: $("inferenceTime"),
    totalTime: $("totalTime"),
    timingBreakdown: $("timingBreakdown"),
    modelVersion: $("modelVersion"),
    modelVariantLabel: $("modelVariantLabel"),
    modelOpset: $("modelOpset"),
    viewerSub: $("viewerSub"),
    viewerCaption: $("viewerCaption"),
    resultImage: $("resultImage"),
    viewerLoader: $("viewerLoader"),
    classList: $("classList"),
    recommendations: $("recommendations"),
    bboxBlock: $("bboxBlock"),
    bboxChips: $("bboxChips"),
    techDetails: $("techDetails"),
    techList: $("techList"),
    sourceList: $("sourceList")
  };

  var state = {
    file: null,
    previewDataUrl: null,
    imageWidth: 0,
    imageHeight: 0,
    lastResult: null,
    activeView: "overlay",
    loading: false,
    limits: {
      maxUploadMb: 10,
      maxImagePixels: 16000000,
      minImageSide: 32,
      allowedFormats: ["JPEG", "PNG", "WEBP", "BMP"]
    },
    health: null,
    modelUnavailable: false,
    initialHealthApplied: false
  };

  var VIEW_CAPTIONS = {
    overlay: "Наложение маски на исходное изображение. Вне центральной анализируемой области кадр затемнён; рамки объектных классов нарисованы поверх.",
    mask: "Цветная маска классов в координатах исходного кадра. Тёмные поля — область, не попавшая в центральный кроп 352×480.",
    original: "Исходное изображение без обработки."
  };

  function formatNumber(value, digits) {
    var number = Number(value);
    if (!isFinite(number)) return "—";
    return number.toLocaleString("ru-RU", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits
    });
  }

  function formatPercent(value, digits) {
    return formatNumber(value, digits) + "%";
  }

  function formatBytes(bytes) {
    var value = Number(bytes);
    if (!isFinite(value) || value < 0) return "—";
    if (value < 1024) return formatNumber(value, 0) + " Б";
    if (value < 1024 * 1024) return formatNumber(value / 1024, 1) + " КБ";
    return formatNumber(value / (1024 * 1024), 2) + " МБ";
  }

  function setHidden(element, hidden) {
    element.hidden = Boolean(hidden);
  }

  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function showError(message, options) {
    var opts = options || {};
    els.errorTitle.textContent = opts.title || "Не удалось обработать запрос";
    els.errorMessage.textContent = message || "Произошла неизвестная ошибка.";
    if (opts.requestId) {
      els.errorMeta.textContent = "Идентификатор запроса: " + opts.requestId;
      setHidden(els.errorMeta, false);
    } else {
      els.errorMeta.textContent = "";
      setHidden(els.errorMeta, true);
    }
    setHidden(els.errorBox, false);
  }

  function hideError() {
    setHidden(els.errorBox, true);
  }

  function updateSubmitState() {
    els.submitBtn.disabled = state.loading || !state.file || state.modelUnavailable;
    els.submitBtn.classList.toggle("is-loading", state.loading);
    var label = els.submitBtn.querySelector(".btn__label");
    if (label) label.textContent = state.loading ? "Сегментируем…" : "Сегментировать сцену";
  }

  function resetResult() {
    state.lastResult = null;
    state.activeView = "overlay";
    setHidden(els.resultsContent, true);
    setHidden(els.emptyState, false);
  }

  function clearFile() {
    state.file = null;
    state.previewDataUrl = null;
    state.imageWidth = 0;
    state.imageHeight = 0;
    els.fileInput.value = "";
    els.previewImg.removeAttribute("src");
    setHidden(els.filePreview, true);
    els.dropzone.classList.remove("has-file");
    resetResult();
    updateSubmitState();
  }

  function formatFromFile(file) {
    var name = (file.name || "").toLowerCase();
    var extension = name.indexOf(".") >= 0 ? name.split(".").pop() : "";
    var byExtension = ["jpg", "jpeg", "png", "webp", "bmp"].indexOf(extension) >= 0;
    var acceptedMime = ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/x-ms-bmp"];
    return byExtension || acceptedMime.indexOf(file.type) >= 0;
  }

  function handleFile(file) {
    if (!file) return;
    hideError();

    if (!formatFromFile(file)) {
      clearFile();
      showError("Формат файла не поддерживается. Допустимые форматы: JPEG, PNG, WebP, BMP.", {
        title: "Неподдерживаемый формат"
      });
      return;
    }

    var maxBytes = state.limits.maxUploadMb * 1024 * 1024;
    if (file.size > maxBytes) {
      clearFile();
      showError("Размер файла " + formatBytes(file.size) + " превышает лимит " + formatNumber(state.limits.maxUploadMb, 0) + " МБ.", {
        title: "Файл слишком большой"
      });
      return;
    }

    if (file.size === 0) {
      clearFile();
      showError("Файл пустой. Выберите другое изображение.", { title: "Пустой файл" });
      return;
    }

    var reader = new FileReader();
    reader.onerror = function () {
      clearFile();
      showError("Не удалось прочитать файл на стороне браузера. Попробуйте выбрать другой файл.", {
        title: "Ошибка чтения файла"
      });
    };
    reader.onload = function () {
      var dataUrl = String(reader.result || "");
      var probe = new Image();
      probe.onload = function () {
        var width = probe.naturalWidth;
        var height = probe.naturalHeight;
        var pixels = width * height;
        if (pixels > state.limits.maxImagePixels) {
          clearFile();
          showError(
            "Изображение содержит " + pixels.toLocaleString("ru-RU") + " пикселей, что больше лимита " +
            state.limits.maxImagePixels.toLocaleString("ru-RU") + ". Уменьшите изображение.",
            { title: "Слишком большое изображение" }
          );
          return;
        }
        if (Math.min(width, height) < state.limits.minImageSide) {
          clearFile();
          showError(
            "Изображение слишком маленькое (" + width + "×" + height + " px). Минимальная сторона — " +
            state.limits.minImageSide + " px.",
            { title: "Слишком маленькое изображение" }
          );
          return;
        }

        state.file = file;
        state.previewDataUrl = dataUrl;
        state.imageWidth = width;
        state.imageHeight = height;
        els.previewImg.src = dataUrl;
        els.previewImg.alt = "Предпросмотр изображения " + (file.name || "");
        els.fileName.textContent = file.name || "изображение";
        els.fileMeta.textContent = width + "×" + height + " px · " + formatBytes(file.size);
        els.dropzone.classList.add("has-file");
        setHidden(els.filePreview, false);
        resetResult();
        hideError();
        updateSubmitState();
      };
      probe.onerror = function () {
        clearFile();
        showError("Браузер не смог декодировать изображение. Файл повреждён или имеет неподдерживаемый формат.", {
          title: "Повреждённое изображение"
        });
      };
      probe.src = dataUrl;
    };
    reader.readAsDataURL(file);
  }

  function applyLimits(limits) {
    if (!limits) return;
    state.limits.maxUploadMb = Number(limits.max_upload_mb) || 10;
    state.limits.maxImagePixels = Number(limits.max_image_pixels) || 16000000;
    state.limits.minImageSide = Number(limits.min_image_side) || 32;
    var formats = Array.isArray(limits.allowed_formats) ? limits.allowed_formats : ["JPEG", "PNG", "WEBP", "BMP"];
    var readable = formats.map(function (item) {
      if (item === "WEBP") return "WebP";
      if (item === "BMP") return "BMP";
      if (item === "JPEG") return "JPEG";
      if (item === "PNG") return "PNG";
      return item;
    }).join(", ");
    var megapixels = Math.round(state.limits.maxImagePixels / 1000000);
    els.uploadLimits.textContent = readable + " · до " + formatNumber(state.limits.maxUploadMb, 0) +
      " МБ · до " + megapixels + " Мп";
  }

  function applyHealth(payload) {
    state.health = payload;
    var loaded = Boolean(payload && payload.model_loaded);
    state.modelUnavailable = Boolean(payload) && !loaded;
    els.healthBadge.classList.remove("is-ok", "is-error");
    if (!payload) {
      els.healthBadge.classList.add("is-error");
      els.healthText.textContent = "Сервис недоступен";
      updateSubmitState();
      return;
    }
    if (loaded) {
      els.healthBadge.classList.add("is-ok");
      var variant = payload.model && payload.model.default_variant ? payload.model.default_variant.toUpperCase() : "ONNX";
      els.healthText.textContent = "Сервис доступен · " + variant;
    } else {
      els.healthBadge.classList.add("is-error");
      els.healthText.textContent = "Модель не загружена";
    }

    var variants = (payload.model && Array.isArray(payload.model.variants)) ? payload.model.variants : [];
    var descriptions = {};
    variants.forEach(function (variant) {
      descriptions[variant.name] = variant.description || "";
      var option = els.modelVariant.querySelector('option[value="' + variant.name + '"]');
      if (option) {
        option.disabled = !variant.available;
        var baseLabel = variant.name === "fp32" ? "FP32 — быстрее на CPU" : "INT8 — компактнее";
        option.textContent = variant.available ? baseLabel : baseLabel + " (недоступен)";
      }
    });
    state.variantDescriptions = descriptions;

    if (!state.initialHealthApplied) {
      var preferred = payload.model && payload.model.default_variant ? payload.model.default_variant : "fp32";
      var preferredOption = els.modelVariant.querySelector('option[value="' + preferred + '"]');
      if (preferredOption && !preferredOption.disabled) els.modelVariant.value = preferred;
      state.initialHealthApplied = true;
    }
    if (els.modelVariant.selectedOptions && els.modelVariant.selectedOptions[0] && els.modelVariant.selectedOptions[0].disabled) {
      var firstAvailable = variants.find(function (variant) { return variant.available; });
      if (firstAvailable) els.modelVariant.value = firstAvailable.name;
    }
    updateVariantHint();
    updateSubmitState();
  }

  function updateVariantHint() {
    var variant = els.modelVariant.value;
    var descriptions = state.variantDescriptions || {};
    if (descriptions[variant]) {
      els.variantHint.textContent = descriptions[variant];
    } else if (!state.health) {
      els.variantHint.textContent = "Загрузка сведений о модели…";
    } else {
      els.variantHint.textContent = variant === "fp32"
        ? "Полноточная модель: минимальное время ответа на CPU."
        : "Компактная модель: меньше весов, но медленнее на CPU.";
    }
  }

  function loadHealth() {
    fetch("/health", { cache: "no-store", headers: { "Accept": "application/json" } })
      .then(function (response) {
        return response.json().then(function (payload) { return payload; }).catch(function () { return null; });
      })
      .then(function (payload) { applyHealth(payload); })
      .catch(function () { applyHealth(null); });
  }

  function loadInfo() {
    fetch("/api/info", { cache: "no-store", headers: { "Accept": "application/json" } })
      .then(function (response) { return response.ok ? response.json() : null; })
      .then(function (payload) {
        if (payload && payload.limits) applyLimits(payload.limits);
      })
      .catch(function () {  });
  }

  function renderSummary(data) {
    var result = data.result;
    var model = data.model;
    var timings = data.timings_ms;
    var dominant = result.dominant_class;

    els.dominantCard.style.setProperty("--accent", dominant.color);
    els.dominantSwatch.style.setProperty("--swatch", dominant.color);
    els.dominantName.textContent = dominant.name_ru;
    els.dominantEn.textContent = dominant.name_en + " · класс " + dominant.id;
    els.dominantShare.textContent = formatPercent(dominant.share_percent, 1);
    els.dominantCi.textContent = "95% ДИ " + formatNumber(dominant.share_ci95_percent[0], 1) + "–" +
      formatNumber(dominant.share_ci95_percent[1], 1) + "%";
    els.dominantMeter.style.width = clamp(Number(dominant.share_percent), 0, 100) + "%";
    els.dominantConfidence.textContent = formatPercent(dominant.mean_confidence_percent, 1);

    els.inferenceTime.textContent = formatNumber(timings.inference_ms, 1);
    els.totalTime.textContent = formatNumber(timings.total_ms, 1);
    els.timingBreakdown.textContent = "препроцессинг " + formatNumber(timings.preprocess_ms, 1) +
      " · постобработка " + formatNumber(timings.postprocess_ms, 1) + " мс";
    els.modelVersion.textContent = model.version;
    els.modelVariantLabel.textContent = model.variant.toUpperCase() + " · " + model.precision +
      " · " + formatNumber(model.size_mb, 1) + " МБ";
    els.modelOpset.textContent = model.opset;
  }

  function renderViewer(data) {
    var masks = data.result.masks;
    var presentCount = data.result.classes.filter(function (item) { return item.pixel_count > 0; }).length;
    var boxesCount = data.result.bboxes.length;

    state.activeView = "overlay";
    els.resultImage.src = masks.overlay_data_url;
    els.resultImage.alt = "Наложение маски сегментации на исходное изображение";
    setHidden(els.resultImage, false);
    setHidden(els.viewerLoader, true);

    var originalTab = $("tabOriginal");
    originalTab.disabled = !state.previewDataUrl;

    els.viewerSub.textContent = "Кадр " + data.input.width + "×" + data.input.height + " px · классов в кадре: " +
      presentCount + " · рамок: " + boxesCount + (data.result.masks.boxes_drawn ? " (нарисованы)" : "");
    els.viewerCaption.textContent = VIEW_CAPTIONS.overlay;
    updateTabs();
  }

  function updateTabs() {
    var tabs = document.querySelectorAll(".tab");
    tabs.forEach(function (tab) {
      var active = tab.getAttribute("data-view") === state.activeView;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });
  }

  function switchView(view) {
    if (!state.lastResult) return;
    var masks = state.lastResult.result.masks;
    var src = "";
    var alt = "";
    if (view === "overlay") {
      src = masks.overlay_data_url;
      alt = "Наложение маски сегментации на исходное изображение";
    } else if (view === "mask") {
      src = masks.mask_data_url;
      alt = "Цветная маска классов сегментации";
    } else if (view === "original") {
      if (!state.previewDataUrl) return;
      src = state.previewDataUrl;
      alt = "Исходное изображение";
    } else {
      return;
    }
    state.activeView = view;
    els.resultImage.src = src;
    els.resultImage.alt = alt;
    els.viewerCaption.textContent = VIEW_CAPTIONS[view] || "";
    updateTabs();
  }

  function renderClasses(data) {
    clearNode(els.classList);
    var present = data.result.classes.filter(function (item) { return item.pixel_count > 0; });
    present.forEach(function (item) {
      var row = document.createElement("div");
      row.className = "class-row";

      var swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.setProperty("--swatch", item.color);
      swatch.setAttribute("aria-hidden", "true");

      var main = document.createElement("div");
      main.className = "class-row__main";

      var top = document.createElement("div");
      top.className = "class-row__top";
      var name = document.createElement("span");
      name.className = "class-row__name";
      name.textContent = item.name_ru;
      var small = document.createElement("small");
      small.textContent = item.name_en;
      name.appendChild(small);
      var share = document.createElement("span");
      share.className = "class-row__share";
      share.textContent = item.share_percent === 0 && item.pixel_count > 0
        ? "<0,01%"
        : formatPercent(item.share_percent, item.share_percent >= 10 ? 1 : 2);
      top.appendChild(name);
      top.appendChild(share);

      var meter = document.createElement("div");
      meter.className = "meter";
      meter.setAttribute("aria-hidden", "true");
      meter.style.setProperty("--bar-color", item.color);
      var fill = document.createElement("span");
      fill.style.width = clamp(Number(item.share_percent), 0, 100) + "%";
      meter.appendChild(fill);

      var meta = document.createElement("div");
      meta.className = "class-row__meta";
      var ci = document.createElement("span");
      ci.textContent = "95% ДИ " + formatNumber(item.share_ci95_percent[0], 1) + "–" +
        formatNumber(item.share_ci95_percent[1], 1) + "%";
      var conf = document.createElement("span");
      conf.textContent = "уверенность " + formatNumber(item.mean_confidence_percent, 1) + "%";
      meta.appendChild(ci);
      meta.appendChild(conf);

      main.appendChild(top);
      main.appendChild(meter);
      main.appendChild(meta);
      row.appendChild(swatch);
      row.appendChild(main);
      els.classList.appendChild(row);
    });
  }

  function renderRecommendations(data) {
    clearNode(els.recommendations);
    (data.result.recommendations || []).forEach(function (text) {
      var li = document.createElement("li");
      li.textContent = text;
      els.recommendations.appendChild(li);
    });
  }

  function renderBboxes(data) {
    var boxes = data.result.bboxes || [];
    clearNode(els.bboxChips);
    if (!boxes.length) {
      setHidden(els.bboxBlock, true);
      return;
    }
    boxes.forEach(function (box) {
      var chip = document.createElement("span");
      chip.className = "chip";
      chip.title = "x=" + box.x + ", y=" + box.y + ", " + box.width + "×" + box.height + " px";
      var swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.setProperty("--swatch", box.color);
      swatch.setAttribute("aria-hidden", "true");
      var label = document.createElement("span");
      label.textContent = box.class_name_ru + " · " + formatPercent(box.area_percent, 2) + " кадра";
      chip.appendChild(swatch);
      chip.appendChild(label);
      els.bboxChips.appendChild(chip);
    });
    setHidden(els.bboxBlock, false);
  }

  function addKv(list, key, value) {
    var row = document.createElement("div");
    var dt = document.createElement("dt");
    dt.textContent = key;
    var dd = document.createElement("dd");
    dd.textContent = value;
    row.appendChild(dt);
    row.appendChild(dd);
    list.appendChild(row);
  }

  function renderTech(data) {
    clearNode(els.techList);
    var model = data.model;
    var input = data.input;
    var timings = data.timings_ms;
    var present = data.result.classes.filter(function (item) { return item.pixel_count > 0; }).length;

    addKv(els.techList, "Модель", model.name + " · " + model.version);
    addKv(els.techList, "Вариант", model.variant + " · " + model.precision + " · " + formatNumber(model.size_mb, 2) + " МБ");
    addKv(els.techList, "SHA-256", model.sha256);
    addKv(els.techList, "ONNX Runtime", model.runtime.version + " · " + model.runtime.provider);
    addKv(els.techList, "Вход", input.width + "×" + input.height + " px · " + input.format + " · " + formatBytes(input.bytes));
    addKv(
      els.techList,
      "Препроцессинг",
      "resize ×" + formatNumber(input.resize_scale, 3) + " → " + input.resized_width + "×" + input.resized_height +
      ", crop (" + input.crop_left + ", " + input.crop_top + ") → " + input.analyzed_width + "×" + input.analyzed_height
    );
    addKv(
      els.techList,
      "Тайминги, мс",
      "pre " + formatNumber(timings.preprocess_ms, 2) + " · inference " + formatNumber(timings.inference_ms, 2) +
      " · post " + formatNumber(timings.postprocess_ms, 2) + " · total " + formatNumber(timings.total_ms, 2)
    );
    addKv(els.techList, "Классов в кадре", present + " из 11");
    addKv(els.techList, "Request ID", data.request_id);
  }

  function renderSources(data) {
    clearNode(els.sourceList);
    (data.result.sources || []).forEach(function (source) {
      var li = document.createElement("li");
      var link = document.createElement("a");
      var url = String(source.url || "");
      if (/^https?:\/\//i.test(url)) {
        link.href = url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
      }
      link.textContent = source.title || url;
      li.appendChild(link);
      els.sourceList.appendChild(li);
    });
  }

  function renderResult(data) {
    state.lastResult = data;
    renderSummary(data);
    renderViewer(data);
    renderClasses(data);
    renderRecommendations(data);
    renderBboxes(data);
    renderTech(data);
    renderSources(data);
    setHidden(els.emptyState, true);
    setHidden(els.resultsContent, false);
    if (window.matchMedia("(max-width: 1080px)").matches) {
      els.resultsContent.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function setViewerLoading(loading) {
    if (state.lastResult && !els.resultsContent.hidden) {
      setHidden(els.viewerLoader, !loading);
      setHidden(els.resultImage, loading);
      if (loading) els.viewerCaption.textContent = "Выполняем инференс…";
      else els.viewerCaption.textContent = VIEW_CAPTIONS[state.activeView] || "";
    }
  }

  function submit() {
    if (state.loading) return;
    if (!state.file) {
      showError("Сначала загрузите изображение в формате JPEG, PNG, WebP или BMP.", { title: "Нет изображения" });
      return;
    }
    if (state.modelUnavailable) {
      showError("Модель на сервере не загружена. Обратитесь к администратору или проверьте /health.", {
        title: "Модель недоступна"
      });
      return;
    }

    hideError();
    state.loading = true;
    updateSubmitState();
    setViewerLoading(true);

    var formData = new FormData();
    formData.append("file", state.file, state.file.name || "image");
    formData.append("model_variant", els.modelVariant.value);
    formData.append("overlay_alpha", els.overlayAlpha.value);
    formData.append("min_area_percent", els.minArea.value);
    formData.append("draw_boxes", els.drawBoxes.checked ? "true" : "false");

    var controller = new AbortController();
    var timeoutId = window.setTimeout(function () { controller.abort(); }, 60000);

    fetch("/predict", {
      method: "POST",
      body: formData,
      headers: { "Accept": "application/json" },
      signal: controller.signal
    })
      .then(function (response) {
        return response.json().catch(function () { return null; }).then(function (payload) {
          return { response: response, payload: payload };
        });
      })
      .then(function (result) {
        var response = result.response;
        var payload = result.payload;
        if (!response.ok) {
          var error = payload && payload.error ? payload.error : {};
          var message = error.message || "Сервер вернул ошибку " + response.status + ".";
          if (Array.isArray(error.details) && error.details.length) {
            var extra = error.details.map(function (item) { return item.message; }).filter(function (text, index, arr) {
              return text && text !== message && arr.indexOf(text) === index;
            });
            if (extra.length) message += " " + extra.join(" ");
          }
          showError(message, {
            title: "Запрос отклонён",
            requestId: error.request_id || response.headers.get("X-Request-ID") || null
          });
          return;
        }
        if (!payload || !payload.result || !payload.model) {
          showError("Сервер вернул ответ неожиданного формата.", { title: "Некорректный ответ" });
          return;
        }
        renderResult(payload);
      })
      .catch(function (error) {
        if (error && error.name === "AbortError") {
          showError("Превышено время ожидания ответа (60 с). Попробуйте уменьшить изображение или повторить запрос.", {
            title: "Сервер не ответил вовремя"
          });
        } else {
          showError("Не удалось связаться с сервером. Проверьте соединение и повторите попытку.", {
            title: "Сеть недоступна"
          });
        }
      })
      .finally(function () {
        window.clearTimeout(timeoutId);
        state.loading = false;
        setViewerLoading(false);
        updateSubmitState();
      });
  }

  function bindEvents() {
    els.dropzone.addEventListener("click", function () { els.fileInput.click(); });
    els.dropzone.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        els.fileInput.click();
      }
    });
    els.fileInput.addEventListener("change", function () {
      var file = els.fileInput.files && els.fileInput.files[0] ? els.fileInput.files[0] : null;
      if (file) handleFile(file);
    });
    els.removeFile.addEventListener("click", function () {
      hideError();
      clearFile();
    });

    ["dragenter", "dragover"].forEach(function (name) {
      els.dropzone.addEventListener(name, function (event) {
        event.preventDefault();
        event.stopPropagation();
        els.dropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "dragend"].forEach(function (name) {
      els.dropzone.addEventListener(name, function (event) {
        event.preventDefault();
        event.stopPropagation();
        els.dropzone.classList.remove("is-dragover");
      });
    });
    els.dropzone.addEventListener("drop", function (event) {
      event.preventDefault();
      event.stopPropagation();
      els.dropzone.classList.remove("is-dragover");
      var files = event.dataTransfer && event.dataTransfer.files ? event.dataTransfer.files : null;
      if (files && files[0]) handleFile(files[0]);
    });

    els.overlayAlpha.addEventListener("input", function () {
      els.alphaValue.textContent = Math.round(Number(els.overlayAlpha.value) * 100) + "%";
    });
    els.minArea.addEventListener("input", function () {
      els.minAreaValue.textContent = formatNumber(Number(els.minArea.value), 1) + "%";
    });
    els.modelVariant.addEventListener("change", updateVariantHint);
    els.submitBtn.addEventListener("click", submit);

    document.querySelectorAll(".tab").forEach(function (tab) {
      tab.addEventListener("click", function () {
        if (tab.disabled) return;
        switchView(tab.getAttribute("data-view"));
      });
      tab.addEventListener("keydown", function (event) {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        var tabs = Array.prototype.slice.call(document.querySelectorAll(".tab:not(:disabled)"));
        var index = tabs.indexOf(tab);
        var step = event.key === "ArrowRight" ? 1 : -1;
        var next = tabs[(index + step + tabs.length) % tabs.length];
        if (next) {
          event.preventDefault();
          next.focus();
          switchView(next.getAttribute("data-view"));
        }
      });
    });
  }

  function init() {
    bindEvents();
    updateSubmitState();
    updateVariantHint();
    loadHealth();
    loadInfo();
    window.setInterval(loadHealth, 30000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
