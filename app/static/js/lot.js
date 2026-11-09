/**
 * Logika Unggah Berurutan Mode Lot / Batch Grading (T8.10 / F-13):
 * - Pilih 2–20 foto atau drag & drop
 * - Pratinjau grid thumbnail & hapus foto individual
 * - Validasi ukuran/format & pengiriman berurutan ke /api/lot -> /api/predict -> /api/lot/<id>/selesai
 */
(function () {
  "use strict";

  var MAX_FILE_BYTES = 5 * 1024 * 1024;
  var ALLOWED_MIMES = ["image/jpeg", "image/png", "image/webp"];
  var ALLOWED_EXTS = ["jpg", "jpeg", "png", "webp"];

  document.addEventListener("DOMContentLoaded", function () {
    var form = document.getElementById("lot-form");
    var fileInput = document.getElementById("lot-file-input");
    var dropzone = document.getElementById("lot-dropzone");
    var selectedWrap = document.getElementById("lot-selected-wrap");
    var selectedCaption = document.getElementById("lot-selected-caption");
    var thumbGrid = document.getElementById("lot-thumb-grid");
    var progressWrap = document.getElementById("lot-progress-wrap");
    var progressText = document.getElementById("lot-progress-text");
    var progressBar = document.getElementById("lot-progress-bar");
    var progressFill = document.getElementById("lot-progress-fill");
    var failedLive = document.getElementById("lot-failed-live");
    var submitBtn = document.getElementById("btn-lot-submit");
    var pickBtn = document.getElementById("btn-lot-pick");

    if (!form || !fileInput || !submitBtn) return;

    var minImages = parseInt(fileInput.getAttribute("data-min") || "2", 10);
    var maxImages = parseInt(fileInput.getAttribute("data-max") || "20", 10);
    var selectedFiles = [];
    var objectUrls = [];
    var isProcessing = false;

    // Saat JS aktif, tombol submit dikontrol oleh jumlah foto terpilih
    updateSelectionUI();

    function cleanupUrls() {
      objectUrls.forEach(function (u) {
        try {
          URL.revokeObjectURL(u);
        } catch (_) {}
      });
      objectUrls = [];
    }

    function updateSelectionUI() {
      cleanupUrls();
      if (thumbGrid) thumbGrid.innerHTML = "";
      var count = selectedFiles.length;

      if (count === 0) {
        if (selectedWrap) selectedWrap.hidden = true;
        submitBtn.textContent = "Analisis lot";
        submitBtn.disabled = true;
        return;
      }

      if (selectedWrap) selectedWrap.hidden = false;
      if (selectedCaption) {
        selectedCaption.textContent = count + " foto dipilih";
      }
      submitBtn.textContent = "Analisis lot (" + count + " foto)";
      submitBtn.disabled = count < minImages || isProcessing;

      selectedFiles.forEach(function (file, idx) {
        var tile = document.createElement("div");
        tile.className = "thumb-tile";

        var img = document.createElement("img");
        img.className = "thumb-tile__img";
        img.alt = "Foto " + (idx + 1);
        var url = URL.createObjectURL(file);
        objectUrls.push(url);
        img.src = url;

        var rmBtn = document.createElement("button");
        rmBtn.type = "button";
        rmBtn.className = "thumb-tile__remove";
        rmBtn.setAttribute("aria-label", "Hapus foto " + (idx + 1));
        rmBtn.disabled = isProcessing;

        var rmIcon = document.createElement("span");
        rmIcon.className = "thumb-tile__remove-icon";
        rmIcon.setAttribute("aria-hidden", "true");
        rmIcon.textContent = "×";
        rmBtn.appendChild(rmIcon);

        rmBtn.addEventListener("click", function () {
          if (isProcessing) return;
          selectedFiles.splice(idx, 1);
          updateSelectionUI();
        });

        tile.appendChild(img);
        tile.appendChild(rmBtn);
        if (thumbGrid) thumbGrid.appendChild(tile);
      });
    }

    function addFiles(fileList) {
      if (!fileList || isProcessing) return;
      var incoming = Array.prototype.slice.call(fileList);
      var overflowed = false;

      for (var i = 0; i < incoming.length; i++) {
        if (selectedFiles.length >= maxImages) {
          overflowed = true;
          break;
        }
        selectedFiles.push(incoming[i]);
      }

      if (overflowed && window.KopiGrade) {
        window.KopiGrade.showToast("Maksimal " + maxImages + " foto per lot.");
      }
      updateSelectionUI();
    }

    fileInput.addEventListener("change", function () {
      if (fileInput.files && fileInput.files.length > 0) {
        addFiles(fileInput.files);
        fileInput.value = "";
      }
    });

    if (dropzone) {
      ["dragenter", "dragover"].forEach(function (evName) {
        dropzone.addEventListener(evName, function (ev) {
          ev.preventDefault();
          ev.stopPropagation();
          if (!isProcessing) dropzone.classList.add("dropzone--dragover");
        });
      });

      ["dragleave", "drop"].forEach(function (evName) {
        dropzone.addEventListener(evName, function (ev) {
          ev.preventDefault();
          ev.stopPropagation();
          dropzone.classList.remove("dropzone--dragover");
        });
      });

      dropzone.addEventListener("drop", function (ev) {
        if (isProcessing) return;
        var dt = ev.dataTransfer;
        if (dt && dt.files && dt.files.length > 0) {
          addFiles(dt.files);
        }
      });
    }

    function checkClientFileCode(file) {
      var name = (file.name || "").toLowerCase();
      var ext = name.indexOf(".") !== -1 ? name.split(".").pop() : "";
      var mimeOk = ALLOWED_MIMES.indexOf(file.type) !== -1;
      var extOk = ALLOWED_EXTS.indexOf(ext) !== -1;
      if (!mimeOk && !extOk) {
        return { code: "bad_type", reason: "Format tidak didukung. Gunakan JPG, PNG, atau WEBP." };
      }
      if (file.size > MAX_FILE_BYTES) {
        return { code: "too_large", reason: "Ukuran file maksimal 5 MB." };
      }
      return null;
    }

    function appendFailedCaption(name, reason) {
      if (!failedLive) return;
      failedLive.hidden = false;
      var p = document.createElement("p");
      p.className = "text-caption";
      var shortName = (name || "file").slice(0, 40);
      p.textContent = shortName + ": " + reason;
      failedLive.appendChild(p);
    }

    form.addEventListener("submit", async function (ev) {
      ev.preventDefault();
      if (isProcessing) return;
      if (selectedFiles.length < minImages) {
        if (window.KopiGrade) {
          window.KopiGrade.showToast("Minimal 2 foto berhasil dianalisis untuk membuat ringkasan lot.");
        }
        return;
      }

      isProcessing = true;
      submitBtn.disabled = true;
      if (pickBtn) pickBtn.setAttribute("aria-disabled", "true");
      if (failedLive) {
        failedLive.innerHTML = "";
        failedLive.hidden = true;
      }
      if (progressWrap) progressWrap.hidden = false;

      var total = selectedFiles.length;
      var failedItems = [];

      try {
        var createRes = await window.KopiGrade.fetchJSON("/api/lot", {
          method: "POST",
        });
        if (!createRes.ok || !createRes.data || !createRes.data.id) {
          var initErr =
            (createRes.data && createRes.data.error && createRes.data.error.message) ||
            "Gagal memulai sesi lot.";
          throw new Error(initErr);
        }

        var batchId = createRes.data.id;

        for (var i = 0; i < total; i++) {
          var file = selectedFiles[i];
          var stepNum = i + 1;
          var pct = Math.round((i / total) * 100);
          if (progressText) {
            progressText.textContent = "Menganalisis " + stepNum + " dari " + total + "…";
          }
          if (progressBar) progressBar.setAttribute("aria-valuenow", String(pct));
          if (progressFill) progressFill.style.width = pct + "%";

          var clientErr = checkClientFileCode(file);
          if (clientErr) {
            failedItems.push({ name: file.name || "file", code: clientErr.code });
            appendFailedCaption(file.name, clientErr.reason);
            continue;
          }

          var fd = new FormData();
          fd.append("batch_id", batchId);
          fd.append("image", file, file.name || "biji.jpg");

          var predRes = await window.KopiGrade.fetchJSON("/api/predict", {
            method: "POST",
            body: fd,
          });

          if (!predRes.ok) {
            var errObj = (predRes.data && predRes.data.error) || {};
            var code = errObj.code || "corrupt";
            var msg = errObj.message || "Foto tidak dapat dibaca.";
            failedItems.push({ name: file.name || "file", code: code });
            appendFailedCaption(file.name, msg);
          }
        }

        if (progressBar) progressBar.setAttribute("aria-valuenow", "100");
        if (progressFill) progressFill.style.width = "100%";

        var finRes = await window.KopiGrade.fetchJSON("/api/lot/" + batchId + "/selesai", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ failed: failedItems }),
        });

        if (finRes.ok && finRes.data && finRes.data.result_url) {
          window.location.href = finRes.data.result_url;
          return;
        }

        var finErrMsg =
          (finRes.data && finRes.data.error && finRes.data.error.message) ||
          "Minimal 2 foto berhasil dianalisis untuk membuat ringkasan lot.";
        throw new Error(finErrMsg);
      } catch (err) {
        isProcessing = false;
        submitBtn.disabled = selectedFiles.length < minImages;
        if (pickBtn) pickBtn.removeAttribute("aria-disabled");
        if (window.KopiGrade) {
          window.KopiGrade.showToast((err && err.message) || "Terjadi kesalahan saat menganalisis lot.");
        }
      }
    });
  });
})();
