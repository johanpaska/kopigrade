/**
 * Interaksi Layar Riwayat (T4.7): menjaga chip filter aktif tetap terlihat di tengah.
 */
(function () {
  "use strict";

  document.addEventListener("DOMContentLoaded", function () {
    var activeChip = document.querySelector(".chip-filter--active");
    if (activeChip && typeof activeChip.scrollIntoView === "function") {
      try {
        activeChip.scrollIntoView({ inline: "center", block: "nearest" });
      } catch (_) {}
    }
  });
})();
