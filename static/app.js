const $ = (id) => document.getElementById(id);
const inr = (n) => "₹" + Math.round(n).toLocaleString("en-IN");
const num = (n) => Math.round(n).toLocaleString("en-IN");
let excluded = [];

async function makePlan(followUp = "") {
  $("error").textContent = "";
  $("planBtn").textContent = "Thinking...";
  try {
    const res = await fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        goal: $("goal").value,
        budget: Number($("budget").value) || null,
        follow_up: followUp,
        exclude_ids: excluded,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong");
    render(data);
  } catch (e) {
    $("error").textContent = e.message;
  } finally {
    $("planBtn").textContent = "Make my plan";
  }
}

function render(d) {
  $("result").classList.remove("hidden");
  const p = d.parsed_goal, t = d.totals;
  $("budget").value = t.budget;
  $("understood").textContent =
    `Understood: a ${p.product} for ${p.audience}. Best-fit creator categories: ` +
    `${p.primary_categories.join(", ")} (also considering ${p.adjacent_categories.join(", ")}). ` +
    `Budget ${inr(t.budget)}.`;
  $("stats").innerHTML = [
    [inr(t.spend), "planned spend (simulated prices)"],
    [inr(t.reserve), "kept in reserve"],
    [`${t.creators} creators · ${t.posts} posts`, "in this plan"],
    [`${num(t.expected_engagement)}`, `expected engagements (${num(t.expected_engagement_low)}–${num(t.expected_engagement_high)} range)`],
    [`${num(t.expected_views)}`, "expected views"],
  ].map(([b, s]) => `<div class="stat"><b>${b}</b><span>${s}</span></div>`).join("");

  document.querySelector("#planTable tbody").innerHTML = d.selected.map((s) => `
    <tr>
      <td><span class="creator">${s.label}</span><div class="sub">${s.creator_id} · ${s.past_posts} past posts</div></td>
      <td>${s.category}<div class="sub">trend: ${s.trend_label}</div></td>
      <td>${num(s.median_views)}</td>
      <td>${s.posts}</td>
      <td>${inr(s.simulated_price_per_post)}</td>
      <td><strong>${inr(s.spend)}</strong></td>
      <td>${num(s.predicted_engagement)}<div class="sub">${num(s.engagement_low)}–${num(s.engagement_high)}</div></td>
      <td class="trust">${s.trust_score}/100</td>
      <td>${s.reason}<div class="sub">Risk: ${s.risk}</div>
          <button class="chip" onclick="excludeCreator('${s.creator_id}')">Remove &amp; re-plan</button></td>
    </tr>`).join("");
  $("priceNote").textContent = d.price_note;
  $("dataNote").textContent = d.data_note;
  $("followNote").textContent = d.follow_up_note || "";
  $("tradeoffs").innerHTML = d.tradeoffs.map((x) => `<li>${x}</li>`).join("");
  $("disagreements").innerHTML = d.disagreements.map((x) =>
    `<div class="disagree"><strong>Agents disagreed on ${x.creator}.</strong> ${x.note}</div>`).join("");
  $("notSelected").innerHTML = d.not_selected.map((n) => `
    <div class="notsel">
      <strong>${n.label}</strong> · ${n.category} · typical ${num(n.median_views)} views ·
      ${inr(n.simulated_price_per_post)}/post* · trust ${n.trust_score}/100
      <div id="why-${n.creator_id}" class="sub" style="display:none;margin-top:8px">${n.why_not}</div>
      <br><button class="chip" onclick="document.getElementById('why-${n.creator_id}').style.display='block'">
      Why not this creator?</button>
    </div>`).join("");
  $("result").scrollIntoView({ behavior: "smooth" });
}

function excludeCreator(id) {
  excluded.push(id);
  makePlan();
}

$("planBtn").addEventListener("click", () => { excluded = []; makePlan(); });
$("cutBudget").addEventListener("click", () => makePlan("Cut the budget to ₹6,00,000"));
$("raiseBudget").addEventListener("click", () => makePlan("Raise the budget to ₹15,00,000"));
$("followBtn").addEventListener("click", () => makePlan($("followUp").value));
document.querySelectorAll(".examples .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("goal").value = chip.dataset.goal;
    $("budget").value = chip.dataset.budget;
    excluded = [];
    makePlan();
  });
});
makePlan();
