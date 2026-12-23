// A note under every figure, kept in this browser, and one button that exports all notes as Markdown.
(() => {
  const KEY = "brainplot-notes";
  const read = () => JSON.parse(localStorage.getItem(KEY) || "{}");
  const button = document.createElement("button");
  button.className = "notes-export";

  const count = () => {
    const n = Object.keys(read()).length;
    button.textContent = n ? `导出问题（${n}）` : "";
    button.hidden = !n;
  };

  const page = location.pathname.match(/figures\/(\w+)\/plot_(\w+)\.html/);
  if (page) {
    document.querySelectorAll("img.figure").forEach((img) => {
      const heading = img.closest("section").querySelector("h1, h2");
      const state = heading.tagName === "H1" ? "shortest call" : heading.firstChild.textContent.trim();
      const id = `bp.${page[1]}.${page[2]} / ${state}`;
      const note = document.createElement("textarea");
      note.className = "note";
      note.rows = 1;
      note.placeholder = "记问题";
      note.setAttribute("aria-label", `记问题：${id}`);
      note.value = read()[id] || "";
      const fit = () => {
        note.style.height = "auto";
        note.style.height = `${note.scrollHeight + 2}px`;
      };
      note.addEventListener("input", () => {
        const all = read();
        if (note.value.trim()) all[id] = note.value.trim();
        else delete all[id];
        localStorage.setItem(KEY, JSON.stringify(all));
        fit();
        count();
      });
      const size = img.closest("section").querySelector("p.size");
      (size || img).after(note);
      fit();
    });
  }

  button.addEventListener("click", () => {
    const text = Object.entries(read())
      .map(([id, note]) => `- ${id}\n  ${note.replace(/\n/g, "\n  ")}`)
      .join("\n");
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([text + "\n"], { type: "text/markdown" }));
    link.download = "brainplot-notes.md";
    link.click();
    URL.revokeObjectURL(link.href);
  });
  document.body.append(button);
  count();
  addEventListener("storage", count);
})();
