/**
 * Interaksi Panduan Interaktif (T8.8 / F-15):
 * - Toggle Confusion Matrix (Jumlah / Persentase) tanpa reload
 * - Toggle Kurva Pelatihan (Perbandingan / Kurva S2) tanpa reload
 * - Dialog zoom gambar Confusion Matrix & Kurva
 */
(function () {
  "use strict";

  function bindViewToggle(toggleId, previewImgId, dialogImgId) {
    var nav = document.getElementById(toggleId);
    var previewImg = document.getElementById(previewImgId);
    var dialogImg = document.getElementById(dialogImgId);
    if (!nav || !previewImg) return;

    var links = nav.querySelectorAll("a[data-view]");
    links.forEach(function (link) {
      link.addEventListener("click", function (ev) {
        var targetSrc = link.getAttribute("data-src");
        var targetAlt = link.getAttribute("data-alt");
        if (!targetSrc) return;
        ev.preventDefault();

        previewImg.src = targetSrc;
        if (targetAlt) previewImg.alt = targetAlt;
        if (dialogImg) {
          dialogImg.src = targetSrc;
          if (targetAlt) dialogImg.alt = targetAlt;
        }

        links.forEach(function (item) {
          item.classList.remove("chip-filter--active");
          item.removeAttribute("aria-current");
        });
        link.classList.add("chip-filter--active");
        link.setAttribute("aria-current", "true");

        if (window.history && window.history.replaceState) {
          window.history.replaceState(null, "", link.href);
        }
      });
    });
  }

  function bindZoomDialog(openBtnId, closeBtnId, dialogId) {
    var openBtn = document.getElementById(openBtnId);
    var closeBtn = document.getElementById(closeBtnId);
    var dlg = document.getElementById(dialogId);
    if (!openBtn || !dlg) return;

    openBtn.addEventListener("click", function () {
      if (typeof dlg.showModal === "function") {
        dlg.showModal();
      } else {
        dlg.setAttribute("open", "open");
      }
    });
    if (closeBtn) {
      closeBtn.addEventListener("click", function () {
        dlg.close();
      });
    }
    dlg.addEventListener("click", function (ev) {
      if (ev.target === dlg) {
        dlg.close();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    bindViewToggle("cm-view-toggle", "cm-preview-img", "cm-dialog-img");
    bindViewToggle("kurva-view-toggle", "kurva-preview-img", "kurva-dialog-img");
    bindZoomDialog("btn-open-cm", "btn-close-cm", "cm-dialog");
    bindZoomDialog("btn-open-kurva", "btn-close-kurva", "kurva-dialog");
  });
})();
