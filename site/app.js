(() => {
  const ROWS = [
    { cat: "384d", win: true,  model: "bge-small-en-v1.5 (Dual Grayskull, prod)", prec: "bfp8_hifi2", tput: "2,631–2,814", energy: "38.8–42.6", auroc: "0.9147", sep: "+0.3145", slab: "322.3 MB" },
    { cat: "384d", win: false, model: "all-MiniLM-L6-v2 (Dual Grayskull)",       prec: "bfp8_hifi2", tput: "3,720–4,130", energy: "23.1–27.4", auroc: "0.8533", sep: "+0.2932", slab: "322.3 MB" },
    { cat: "384d", win: false, model: "e5-small-v2 (Dual Grayskull)",            prec: "bfp8_hifi2", tput: "2,558.1",     energy: "40.65",     auroc: "0.8427", sep: "+0.2470", slab: "322.3 MB" },
    { cat: "768d", win: false, model: "bge-base-en-v1.5 (BF16 rescue)",          prec: "bf16_hifi2", tput: "1,055.4",     energy: "—",         auroc: "0.7765", sep: "+0.3270", slab: "644.5 MB" },
    { cat: "768d", win: false, model: "bge-base-en-v1.5 (BFP8 cone collapse)",   prec: "bfp8_hifi2", tput: "1,153.0",     energy: "94.54",     auroc: "0.6511", sep: "+0.0310", slab: "644.5 MB" },
    { cat: "hw",   win: false, model: "NVIDIA RTX 3080 (bge-small baseline)",    prec: "fp16",       tput: "2,784.0",     energy: "88.70",     auroc: "0.9147", sep: "+0.3145", slab: "322.3 MB" },
    { cat: "hw",   win: false, model: "Ryzen 9 5950X 16c CPU (bge-small)",       prec: "fp32",       tput: "42.0",        energy: "215.0+",    auroc: "0.9147", sep: "+0.3145", slab: "322.3 MB" },
  ];

  const tbody = document.getElementById("paretoBody");
  const renderRows = (filter) => {
    if (!tbody) return;
    while (tbody.firstChild) tbody.removeChild(tbody.firstChild);
    ROWS.filter((r) => filter === "all" || r.cat === filter).forEach((r) => {
      const tr = document.createElement("tr");
      if (r.win) tr.className = "row-win";
      [r.model, r.prec, r.tput, r.energy, r.auroc, r.sep, r.slab].forEach((val, idx) => {
        const td = document.createElement("td");
        td.textContent = val;
        if (idx >= 1) td.classList.add("mono");
        if (r.win && (idx === 4 || idx === 5)) td.classList.add("good");
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  };

  document.querySelectorAll("#paretoFilters .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#paretoFilters .chip").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderRows(btn.getAttribute("data-filter") || "all");
    });
  });
  renderRows("all");

  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lbImg");
  const lbTitle = document.getElementById("lbTitle");
  const lbClose = document.getElementById("lbClose");
  document.querySelectorAll(".gal-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!lb || !lbImg || !lbTitle) return;
      lbImg.src = btn.getAttribute("data-src") || "";
      lbTitle.textContent = btn.getAttribute("data-title") || "Diagram";
      lb.showModal();
    });
  });
  if (lbClose && lb) lbClose.addEventListener("click", () => lb.close());

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.getAttribute("data-copy-target");
      const el = id ? document.getElementById(id) : null;
      if (!el) return;
      try {
        await navigator.clipboard.writeText(el.textContent || "");
        btn.textContent = "Copied ✓";
        window.setTimeout(() => { btn.textContent = "Copy"; }, 1400);
      } catch (_e) {
        btn.textContent = "Unavailable";
      }
    });
  });
})();
