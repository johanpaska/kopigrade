/**
 * Interaksi tambahan Layar Hasil (T4.6 + T8.3):
 * - Konfirmasi hapus dari riwayat
 * - Toggle tanpa reload antara Foto & Area fokus AI (Grad-CAM)
 */
(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", function () {
    var deleteForm = document.getElementById("delete-history-form");
    if (deleteForm) {
      deleteForm.addEventListener("submit", function (ev) {
        var confirmed = window.confirm("Hapus hasil ini dari riwayat?");
        if (!confirmed) {
          ev.preventDefault();
        }
      });
    }

    var toggleNav = document.getElementById("hasil-view-toggle");
    var mainImg = document.getElementById("hasil-main-img");
    var heatWrap = document.getElementById("hasil-heat-wrap");

    if (toggleNav && mainImg) {
      var links = toggleNav.querySelectorAll("a[data-view]");
      links.forEach(function (link) {
        link.addEventListener("click", function (ev) {
          var targetSrc = link.getAttribute("data-src");
          var targetAlt = link.getAttribute("data-alt");
          var viewMode = link.getAttribute("data-view");
          if (!targetSrc) {
            return;
          }
          ev.preventDefault();

          mainImg.style.display = "";
          if (mainImg.nextElementSibling) {
            mainImg.nextElementSibling.setAttribute("hidden", "");
          }
          mainImg.src = targetSrc;
          if (targetAlt) {
            mainImg.alt = targetAlt;
          }

          links.forEach(function (item) {
            item.classList.remove("chip-filter--active");
            item.removeAttribute("aria-current");
          });
          link.classList.add("chip-filter--active");
          link.setAttribute("aria-current", "true");

          if (heatWrap) {
            if (viewMode === "fokus") {
              heatWrap.removeAttribute("hidden");
            } else {
              heatWrap.setAttribute("hidden", "");
            }
          }

          if (window.history && window.history.replaceState) {
            window.history.replaceState(null, "", link.href);
          }
        });
      });
    }
  });
})();
