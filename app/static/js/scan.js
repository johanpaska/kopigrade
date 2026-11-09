/**
 * Logika kamera WebRTC, crop persegi tengah, upload Galeri, dan Sheet Tips pada Layar Scan (T4.4 & T4.5).
 */
(function () {
  "use strict";

  var MAX_FILE_BYTES = 5 * 1024 * 1024;
  var ALLOWED_MIMES = ["image/jpeg", "image/png", "image/webp"];
  var ALLOWED_EXTS = ["jpg", "jpeg", "png", "webp"];
  var REQUEST_TIMEOUT_MS = 30000;

  document.addEventListener("DOMContentLoaded", function () {
    var video = document.getElementById("camera-video");
    var canvas = document.getElementById("camera-canvas");
    var placeholder = document.getElementById("camera-placeholder");
    var statusText = document.getElementById("camera-status");
    var loadingOverlay = document.getElementById("scan-loading");
    var fileInput = document.getElementById("image-input");
    var galleryBtn = document.getElementById("btn-gallery");
    var shutterBtn = document.getElementById("btn-shutter");
    var tipsBtn = document.getElementById("btn-tips");
    var tipsDialog = document.getElementById("tips-dialog");
    var tipsCloseBtn = document.getElementById("btn-tips-close");

    if (!fileInput || !shutterBtn) return;

    var activeStream = null;
    var cameraReady = false;
    var isSubmitting = false;

    function setStatus(msg) {
      if (statusText) {
        statusText.textContent = msg;
      }
    }

    function setLoading(busy) {
      isSubmitting = busy;
      if (loadingOverlay) {
        loadingOverlay.hidden = !busy;
        loadingOverlay.setAttribute("aria-busy", busy ? "true" : "false");
      }
      if (galleryBtn) galleryBtn.disabled = busy;
      if (shutterBtn) shutterBtn.disabled = busy;
      if (tipsBtn) tipsBtn.disabled = busy;
    }

    function stopCamera() {
      cameraReady = false;
      if (activeStream) {
        activeStream.getTracks().forEach(function (track) {
          try {
            track.stop();
          } catch (_) {}
        });
        activeStream = null;
      }
      if (video) {
        video.srcObject = null;
        video.hidden = true;
      }
      if (placeholder) {
        placeholder.hidden = false;
      }
    }

    async function startCamera() {
      var canUseMedia =
        window.isSecureContext &&
        navigator.mediaDevices &&
        typeof navigator.mediaDevices.getUserMedia === "function";

      if (!canUseMedia) {
        stopCamera();
        setStatus("Kamera tidak tersedia, gunakan Galeri");
        fileInput.setAttribute("capture", "environment");
        return;
      }

      try {
        var stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: "environment" },
            width: { ideal: 1280 },
            height: { ideal: 1280 },
          },
          audio: false,
        });
        activeStream = stream;
        if (video) {
          video.srcObject = stream;
          await video.play();
          video.hidden = false;
        }
        if (placeholder) {
          placeholder.hidden = true;
        }
        cameraReady = true;
        fileInput.removeAttribute("capture");
        setStatus("Arahkan kamera ke 1 biji kopi");
      } catch (_) {
        stopCamera();
        setStatus("Kamera tidak tersedia, gunakan Galeri");
        fileInput.setAttribute("capture", "environment");
      }
    }

    function validateClientFile(file) {
      if (!file) {
        return "Pilih atau ambil foto terlebih dahulu.";
      }
      var name = (file.name || "").toLowerCase();
      var ext = name.indexOf(".") !== -1 ? name.split(".").pop() : "";
      var mimeOk = ALLOWED_MIMES.indexOf(file.type) !== -1;
      var extOk = ALLOWED_EXTS.indexOf(ext) !== -1;
      if (!mimeOk && !extOk) {
        return "Format tidak didukung. Gunakan JPG, PNG, atau WEBP.";
      }
      if (file.size > MAX_FILE_BYTES) {
        return "Ukuran file maksimal 5 MB.";
      }
      return null;
    }

    async function submitImageBlob(blob, filename) {
      if (isSubmitting) return;
      setLoading(true);

      var formData = new FormData();
      formData.append("image", blob, filename || "capture.jpg");

      var controller = new AbortController();
      var timer = setTimeout(function () {
        controller.abort();
      }, REQUEST_TIMEOUT_MS);

      try {
        var res = await window.KopiGrade.fetchJSON("/api/predict", {
          method: "POST",
          body: formData,
          signal: controller.signal,
        });
        clearTimeout(timer);

        if (res.ok && res.data && res.data.result_url) {
          stopCamera();
          window.location.href = res.data.result_url;
          return;
        }

        var errMsg =
          (res.data && res.data.error && res.data.error.message) ||
          "Terjadi kesalahan, coba lagi.";
        setLoading(false);
        window.KopiGrade.showToast(errMsg);
      } catch (err) {
        clearTimeout(timer);
        setLoading(false);
        if (err && err.name === "AbortError") {
          window.KopiGrade.showToast("Server lambat merespons, coba lagi.");
        } else {
          window.KopiGrade.showToast("Terjadi kesalahan jaringan, coba lagi.");
        }
      }
    }

    // Tombol Galeri
    if (galleryBtn) {
      galleryBtn.addEventListener("click", function (ev) {
        ev.preventDefault();
        if (isSubmitting) return;
        fileInput.removeAttribute("capture");
        fileInput.click();
      });
    }

    // Input file berubah (dari Galeri atau fallback kamera mobile)
    fileInput.addEventListener("change", function () {
      if (isSubmitting) return;
      var file = fileInput.files && fileInput.files[0];
      if (!file) return;
      var err = validateClientFile(file);
      if (err) {
        window.KopiGrade.showToast(err);
        fileInput.value = "";
        return;
      }
      submitImageBlob(file, file.name);
    });

    // Tombol Shutter (Ambil foto dari video stream atau fallback ke Galeri)
    shutterBtn.addEventListener("click", function (ev) {
      ev.preventDefault();
      if (isSubmitting) return;

      if (cameraReady && video && video.videoWidth > 0 && video.videoHeight > 0 && canvas) {
        var vw = video.videoWidth;
        var vh = video.videoHeight;
        var side = Math.min(vw, vh);
        var sx = Math.floor((vw - side) / 2);
        var sy = Math.floor((vh - side) / 2);

        canvas.width = side;
        canvas.height = side;
        var ctx = canvas.getContext("2d");
        ctx.drawImage(video, sx, sy, side, side, 0, 0, side, side);

        canvas.toBlob(
          function (blob) {
            if (!blob) {
              window.KopiGrade.showToast("Gagal mengambil gambar dari kamera.");
              return;
            }
            submitImageBlob(blob, "kamera.jpg");
          },
          "image/jpeg",
          0.92
        );
      } else {
        fileInput.setAttribute("capture", "environment");
        fileInput.click();
      }
    });

    // Sheet Tips (<dialog>)
    if (tipsBtn && tipsDialog) {
      tipsBtn.addEventListener("click", function () {
        if (typeof tipsDialog.showModal === "function") {
          tipsDialog.showModal();
        } else {
          tipsDialog.setAttribute("open", "open");
        }
      });

      if (tipsCloseBtn) {
        tipsCloseBtn.addEventListener("click", function () {
          tipsDialog.close();
        });
      }

      tipsDialog.addEventListener("click", function (ev) {
        if (ev.target === tipsDialog) {
          tipsDialog.close();
        }
      });

      tipsDialog.addEventListener("close", function () {
        tipsBtn.focus();
      });

      var sampleForms = tipsDialog.querySelectorAll(".sample-chip-form");
      sampleForms.forEach(function (form) {
        form.addEventListener("submit", function () {
          try {
            tipsDialog.close();
          } catch (_) {}
          setLoading(true);
        });
      });
    }

    // Lifecycle cleanup stream kamera
    window.addEventListener("pagehide", stopCamera);
    document.addEventListener("visibilitychange", function () {
      if (document.hidden) {
        stopCamera();
      } else if (!isSubmitting) {
        startCamera();
      }
    });

    // Inisialisasi kamera saat halaman Scan dimuat
    startCamera();
  });
})();
