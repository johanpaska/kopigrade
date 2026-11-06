/**
 * Utilitas JavaScript umum KopiGrade (T4.2).
 */
(function () {
  "use strict";

  function getCsrfToken() {
    var meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") || "" : "";
  }

  function formatPercent(prob, decimals) {
    var d = typeof decimals === "number" ? decimals : 1;
    var pct = (Number(prob) * 100).toFixed(d).replace(".", ",");
    return pct + "%";
  }

  function showToast(message, durationMs) {
    if (!message) return;
    var container = document.getElementById("toast-container");
    if (!container) return;

    var toast = document.createElement("div");
    toast.className = "toast";
    toast.setAttribute("role", "alert");
    toast.textContent = message;
    container.appendChild(toast);

    var ttl = typeof durationMs === "number" ? durationMs : 4000;
    setTimeout(function () {
      toast.classList.add("toast--hidden");
      setTimeout(function () {
        if (toast.parentNode) {
          toast.parentNode.removeChild(toast);
        }
      }, 280);
    }, ttl);
  }

  async function fetchJSON(url, options) {
    var opts = Object.assign({}, options || {});
    var headers = Object.assign({}, opts.headers || {});
    var csrf = getCsrfToken();
    if (csrf) {
      headers["X-CSRF-Token"] = csrf;
    }
    opts.headers = headers;

    var response = await fetch(url, opts);
    var data = null;
    try {
      data = await response.json();
    } catch (_) {
      data = null;
    }
    return { ok: response.ok, status: response.status, data: data };
  }

  // Auto-dismiss server-rendered flash toasts after 4 seconds
  document.addEventListener("DOMContentLoaded", function () {
    var existing = document.querySelectorAll(".toast[data-autodismiss='true']");
    existing.forEach(function (toast) {
      setTimeout(function () {
        toast.classList.add("toast--hidden");
        setTimeout(function () {
          if (toast.parentNode) {
            toast.parentNode.removeChild(toast);
          }
        }, 280);
      }, 4000);
    });
  });

  window.KopiGrade = {
    getCsrfToken: getCsrfToken,
    formatPercent: formatPercent,
    showToast: showToast,
    fetchJSON: fetchJSON,
  };
})();
