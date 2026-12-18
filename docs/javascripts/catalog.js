(() => {
  function initializeCatalog() {
    const catalog = document.querySelector("[data-model-catalog]");
    if (!catalog || catalog.dataset.initialized) return;

    const controls = catalog.querySelector("[data-catalog-controls]");
    const filters = Array.from(controls.querySelectorAll("[data-catalog-filter]"));
    const rows = Array.from(catalog.querySelectorAll("tbody tr[data-status]"));
    const count = catalog.querySelector("[data-catalog-count]");
    const empty = catalog.querySelector("[data-catalog-empty]");

    function applyFilters() {
      const selected = filters.map((filter) => [
        filter.dataset.catalogFilter,
        filter.value.trim().toLowerCase(),
      ]);
      let visible = 0;

      for (const row of rows) {
        row.hidden = !selected.every(([key, value]) => {
          if (!value) return true;
          const field = row.dataset[key].toLowerCase();
          if (key === "search") {
            return value.split(/\s+/).every((term) => field.includes(term));
          }
          if (key === "target") return field.split(" ").includes(value);
          return field === value;
        });
        if (!row.hidden) visible += 1;
      }

      count.textContent = `${visible} of ${rows.length} examples`;
      empty.hidden = visible !== 0;
    }

    for (const filter of filters) {
      filter.addEventListener(filter.type === "search" ? "input" : "change", applyFilters);
    }
    catalog.dataset.initialized = "true";
    controls.hidden = false;
    applyFilters();
  }

  if (typeof document$ !== "undefined") {
    document$.subscribe(initializeCatalog);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initializeCatalog);
  } else {
    initializeCatalog();
  }
})();
