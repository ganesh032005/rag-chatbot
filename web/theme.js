// Runs before the page is drawn, so a saved theme never flashes the wrong colours.
(() => {
  let theme = "system";
  try { theme = localStorage.getItem("theme") || "system"; } catch {}
  if (theme !== "system") document.documentElement.dataset.theme = theme;
})();
