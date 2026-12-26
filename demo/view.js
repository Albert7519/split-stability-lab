let seed = "100";
function update() {
  const rows = Object.entries(DATA.synthetic[seed]).sort((a, b) => b[1] - a[1]);
  write("context", "480 observations · synthetic");
  write("current", seed);
  $("ranking").innerHTML = rows
    .map(
      ([model, score], i) =>
        `<div class="line ${i === 0 ? "green" : i === 1 ? "yellow" : ""}"><span>${model}</span><div class="ruler"><i style="width:${((score - 0.7) / 0.16) * 100}%"></i></div><em>${fmt(score, 4)}</em></div>`,
    )
    .join("");
  write("axis", "Axis 0.70 – 0.86   /   Each interval = 0.04 AP");
  write("winning", fmt(rows[0][1], 4));
  write("lead", fmt(rows[0][1] - rows[1][1], 4));
  write("outer", fmt(DATA.assessment.pooled_ap, 3));
  write(
    "info",
    `${rows[0][0]} leads ${rows[1][0]} on split ${seed}. Compare the same families on another partition.`,
  );
  write(
    "caption",

    "The positive rate is " +
      fmt(100 * DATA.assessment.prevalence, 1) +
      "%. Change the seed to compare four models on a new three-fold partition.",
  );
}
$("seed").oninput = (e) => {
  seed = e.target.value;
  update();
};
const counts = {};
for (const r of Object.values(DATA.synthetic)) {
  const name = Object.keys(r).sort((a, b) => r[b] - r[a])[0];
  counts[name] = (counts[name] || 0) + 1;
}
write(
  "counts",
  Object.entries(counts)
    .map(([name, n]) => name + " · " + n)
    .join("   /   "),
);
$("audit").innerHTML = DATA.assessment.folds
  .map(
    (f) =>
      `<tr><td>${f.fold}</td><td>${f.model}</td><td>${f.size}</td><td>${fmt(f.ap, 4)}</td></tr>`,
  )
  .join("");
update();
