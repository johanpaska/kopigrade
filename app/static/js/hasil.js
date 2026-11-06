/**
 * Interaksi tambahan Layar Hasil (T4.6): konfirmasi hapus dari riwayat.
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
  });
})();
