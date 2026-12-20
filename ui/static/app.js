"use strict";
const $ = (id) => document.getElementById(id);
const element = (tag, text = "", className = "") => {
  const node = document.createElement(tag);
  if (text !== "") node.textContent = text;
  if (className) node.className = className;
  return node;
};
const icon = (name) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(node.namespaceURI, "use");
  use.setAttribute("href", "#i-" + name);
  node.append(use);
  node.setAttribute("aria-hidden", "true");
  return node;
};
const label = (value) => String(value).replaceAll("_", " ").replace(/^./, c => c.toUpperCase());
const pct = (value) => (Number(value) * 100).toFixed(2) + "%";
const num = (value) => Number(value).toLocaleString("en-US");
const fixed = (value, digits = 2) => Number(value).toFixed(digits);
const archName = {cnn:"1D CNN", bilstm:"BiLSTM"};
const taskName = {intent:"BANKING77", emotion:"Emotion"};
let experiment = null, selectedTask = "intent", selectedArchitecture = "cnn";
const examples = [
  ["Declined payment","My card was declined at the supermarket."],
  ["Pending transfer","I am furious that my bank transfer is still pending."],
  ["Stolen card","I am scared that someone has stolen my card."],
  ["Refund received","I am so happy that my refund finally arrived."],
  ["Forgotten PIN","I forgot my card PIN. How can I reset it?"],
  ["Outside banking","What is the weather like tomorrow?"]
];

function panel(title, subtitle) {
  const node = element("section","","panel");
  const heading = element("div","","panel-heading");
  const content = element("div");
  content.append(element("h2",title));
  if (subtitle) content.append(element("p",subtitle,"muted small"));
  heading.append(content); node.append(heading);
  return node;
}
function table(headers, rows) {
  const wrap = element("div","","table-wrap"), t = element("table");
  const head = element("thead"), tr = element("tr");
  for (const h of headers) {const cell=element("th",h);cell.setAttribute("scope","col");tr.append(cell);}
  head.append(tr); t.append(head);
  const body = element("tbody");
  for (const row of rows) {
    const r = element("tr");
    row.forEach((value, i) => {
      const cell = element(i === 0 ? "th" : "td");
      if (value instanceof Node) cell.append(value); else cell.textContent = String(value);
      if (i === 0) cell.setAttribute("scope","row");
      r.append(cell);
    });
    body.append(r);
  }
  t.append(body); wrap.append(t); return wrap;
}
function bar(value, architecture = "cnn") {
  const track = element("div","","track"), fill = element("div","","bar " + architecture);
  fill.style.width = Math.min(100, Math.max(0, Number(value) * 100)) + "%";
  track.append(fill); return track;
}
function setView() {
  const requested = location.hash.slice(1);
  const view = ["analyzer","comparison","training","datasets","architecture"].includes(requested) ? requested : "analyzer";
  for (const section of document.querySelectorAll(".view")) section.hidden = section.id !== view;
  for (const link of document.querySelectorAll(".nav-link")) {
    const active = link.dataset.view === view;
    link.classList.toggle("active",active);
    if (active) { link.setAttribute("aria-current","page"); $("breadcrumb").textContent = link.textContent.trim(); }
    else link.removeAttribute("aria-current");
  }
  if (window.scrollY > 0) window.scrollTo({top:0,behavior:"auto"});
}
window.addEventListener("hashchange",setView);
document.querySelector(".skip").addEventListener("click",event=>{
  event.preventDefault();
  $("main").focus();
});
setView();
function updateThemeControl() {
  const dark = document.documentElement.dataset.theme === "dark";
  $("theme").replaceChildren(icon(dark ? "sun" : "moon"), element("span",dark ? "Light mode" : "Dark mode"));
  $("theme").setAttribute("aria-label",dark ? "Switch to light mode" : "Switch to dark mode");
}
updateThemeControl();
$("theme").addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  updateThemeControl();
  try { localStorage.setItem("contextiq-theme",theme); } catch {}
});


function updateCount() {
  const words = $("message").value.trim().split(/\s+/).filter(Boolean).length;
  $("word-count").textContent = words + " / 48 words";
  $("word-count").classList.toggle("error",words > 48);
  return words;
}
function resetResult() {
  $("empty-result").hidden = false;
  $("decision-results").hidden = true;
  $("raw-panel").hidden = true;
  $("form-error").hidden = true;
}
$("message").addEventListener("input", () => { updateCount(); resetResult(); });
$("clear-message").addEventListener("click", () => { $("message").value = "";updateCount();resetResult();$("message").focus(); });
for (const [title,message] of examples) {
  const button = element("button",title,"example");
  button.type = "button";button.append(icon("arrow"));
  button.addEventListener("click",() => { $("message").value = message;updateCount();resetResult();$("message").focus(); });
  $("examples").append(button);
}
function renderResults(data) {
  const decisions = $("decision-results"), raw = $("raw-results");
  decisions.replaceChildren();raw.replaceChildren();
  for (const task of ["intent","emotion"]) {
    const result = data[task], title = task === "intent" ? "Banking intent" : "Emotion in text";
    const card = element("div","","decision");
    const top = element("div","","decision-title");top.append(element("span",title));
    const review = result.status === "review";
    const state = element("span","","state"+(review?" review":""));
    state.append(icon(review?"alert":"check"),document.createTextNode(review?"Needs review":"Model agreement"));
    top.append(state);card.append(top);
    card.append(element("h3",review?"No suggested class":label(result.label)));
    card.append(element("p",review?result.reason:"Both models agree and pass the review checks. The class is not a verified fact."));
    const scores = element("div","","decision-scores");
    for (const arch of ["cnn","bilstm"]) {
      const best = result.models[arch][0], cell = element("div","","score-cell");
      const title = element("span","","model-label");
      title.append(element("span","","dot "+arch),document.createTextNode(archName[arch]));
      cell.append(title,element("strong",pct(best.score)),element("span",label(best.label)),bar(best.score,arch));
      scores.append(cell);
    }
    card.append(scores);
    const coverage = element("div","","coverage");
    coverage.title = "Share of non-padding tokens present in the fitted training vocabulary; not an accuracy score.";
    coverage.append(element("span","Known vocabulary"),element("strong",pct(result.vocabulary_coverage)));
    card.append(coverage);decisions.append(card);
    const group = element("div","","raw-task");group.append(element("h3",title));
    for (const arch of ["cnn","bilstm"]) {
      const list = element("div","","raw-list");list.append(element("h3",archName[arch]));
      for (const prediction of result.models[arch]) {
        const row = element("div"), heading = element("div","","rank-label");
        heading.append(element("span",label(prediction.label)),element("strong",pct(prediction.score)));
        row.append(heading,bar(prediction.score,arch));list.append(row);
      }
      group.append(list);
    }
    raw.append(group);
  }
  $("empty-result").hidden = true;decisions.hidden = false;$("raw-panel").hidden = false;
}
async function api(path, options) {
  const response = await fetch(path,options);
  if (!response.ok) {
    let detail = "Request failed. Check the terminal and try again.";
    try { const body=await response.json(); if (typeof body.detail==="string") detail=body.detail; } catch {}
    throw new Error(detail);
  }
  return response.json();
}
$("message-form").addEventListener("submit",async event => {
  event.preventDefault();
  const message = $("message").value.trim(), error = $("form-error"), button = $("analyze-button");
  resetResult();
  if (updateCount()>48 || !/[A-Za-z]/.test(message)) {
    error.textContent = "Enter an English message with 1–48 words.";error.hidden=false;return;
  }
  button.disabled = true; $("message").disabled = true; $("clear-message").disabled = true;
  for (const example of $("examples").children) example.disabled = true;
  button.textContent = "Analyzing…";$("review-panel").setAttribute("aria-busy","true");
  try {
    const result = await api("/api/analyze",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message})});
    $("model-error").hidden=true;renderResults(result);
  } catch (err) {error.textContent = err.message;error.hidden=false;}
  finally {
    button.disabled=false;$("message").disabled=false;$("clear-message").disabled=false;
    for(const example of $("examples").children) example.disabled=false;
    button.replaceChildren(document.createTextNode("Analyze message"),icon("arrow"));
    $("review-panel").removeAttribute("aria-busy");
  }
});

function taskControls() {
  for (const control of document.querySelectorAll("[data-task-control]")) {
    if (!control.children.length) {
      for(const task of ["intent","emotion"]) {
        const button=element("button",taskName[task]);button.dataset.task=task;
        button.addEventListener("click",()=>{selectedTask=task;renderExperiment();});
        control.append(button);
      }
    }
    for(const button of control.children) {
      const active=button.dataset.task===selectedTask;
      button.classList.toggle("active",active);button.setAttribute("aria-pressed",String(active));
    }
  }
  const control=$("dataset-model");
  if (!control.children.length) {
    for(const arch of ["cnn","bilstm"]) {
      const button=element("button",archName[arch]);button.dataset.architecture=arch;
      button.addEventListener("click",()=>{selectedArchitecture=arch;if(experiment)renderDataset();taskControls();});
      control.append(button);
    }
  }
  for(const button of control.children) {
    const active=button.dataset.architecture===selectedArchitecture;
    button.classList.toggle("active",active);button.setAttribute("aria-pressed",String(active));
  }
}
function metricsFor(task) {
  return ["cnn","bilstm"].map(arch=>experiment.metrics.find(row=>row.task===task&&row.architecture===arch));
}
function summary(items) {
  const strip=element("div","","metric-summary");
  for(const [name,value,note] of items) {
    const item=element("div");item.append(element("span",name),element("strong",value),element("small",note));strip.append(item);
  }
  return strip;
}
function renderComparison() {
  const [cnn,bilstm]=metricsFor(selectedTask);
  const f1winner=cnn.macro_f1===bilstm.macro_f1?"Tie":cnn.macro_f1>bilstm.macro_f1?"1D CNN":"BiLSTM";
  const node=$("comparison-content");
  node.replaceChildren(summary([
    ["Best macro F1",pct(Math.max(cnn.macro_f1,bilstm.macro_f1)),f1winner],
    ["Accuracy difference",fixed(Math.abs(cnn.accuracy-bilstm.accuracy)*100)+" pp",cnn.accuracy===bilstm.accuracy?"Tie":cnn.accuracy>bilstm.accuracy?"CNN leads":"BiLSTM leads"],
    ["Test samples",num(experiment.tasks[selectedTask].audit.test.kept),"Held-out examples"]
  ]));
  const panels=element("div","","split-panels");
  const scores=panel("Classification scores","Higher is better · same test split");
  for (const [key,name] of [["accuracy","Accuracy"],["macro_precision","Macro precision"],["macro_recall","Macro recall"],["macro_f1","Macro F1"]]) {
    const group=element("div","","metric-group");group.append(element("h3",name));
    for(const [arch,row] of [["cnn",cnn],["bilstm",bilstm]]) {
      const item=element("div","","metric-row");item.append(element("span",arch==="cnn"?"CNN":"BiLSTM"),bar(Number(row[key]),arch),element("strong",pct(row[key])));group.append(item);
    }
    scores.append(group);
  }
  const cost=panel("Efficiency","Measured on the saved experiment");
  const rows=[["Test loss","test_loss",v=>fixed(v,4)],["Parameters","parameters",num],["Training time","training_seconds",v=>fixed(v)+" s"],["Epochs run","epochs",num],["CPU inference","cpu_inference_ms",v=>fixed(v)+" ms"],["Model size","model_mb",v=>fixed(v)+" MB"]];
  cost.append(table(["Metric","CNN","BiLSTM"],rows.map(([name,key,format])=>[name,...[cnn,bilstm].map((r,i)=>element("span",format(r[key]),key!=="epochs"&&Number(r[key])<Number([bilstm,cnn][i][key])?"winner":""))])));
  cost.append(element("p","Training and latency are hardware-dependent. Both results use the same seed; this is not multi-seed validation.","footnote"));
  panels.append(scores,cost);node.append(panels);
}
function chart(histories,key) {
  const ns="http://www.w3.org/2000/svg", svg=document.createElementNS(ns,"svg");
  svg.setAttribute("viewBox","0 0 530 270");svg.setAttribute("class","chart");svg.setAttribute("role","img");svg.setAttribute("aria-label",key+" across training epochs");
  const make=(type,attrs,text)=>{const n=document.createElementNS(ns,type);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;svg.append(n);return n;};
  const maxEpoch=Math.max(...Object.values(histories).map(x=>x.length)), values=Object.values(histories).flatMap(rows=>rows.flatMap(row=>[Number(row[key]),Number(row["val_"+key])]));
  const maxY=key==="accuracy"?1:Math.max(.1,...values)*1.04;
  const x=i=>48+(i/Math.max(1,maxEpoch-1))*458,y=v=>224-v/maxY*193;
  for(let i=0;i<=4;i++){let v=maxY*i/4;make("line",{x1:48,x2:506,y1:y(v),y2:y(v),class:"gridline"});make("text",{x:42,y:y(v)+4,"text-anchor":"end"},key==="accuracy"?Math.round(v*100)+"%":fixed(v,2));}
  for(let i=0;i<maxEpoch;i++){if(i===0||i===maxEpoch-1||i%Math.max(1,Math.ceil(maxEpoch/5))===0)make("text",{x:x(i),y:243,"text-anchor":"middle"},i+1);}
  make("text",{x:277,y:260,"text-anchor":"middle"},"Epoch");
  for(const [arch,history] of Object.entries(histories)){
    const restored=bestEpoch(history);
    for(const field of [key,"val_"+key]){
      const points=history.map((row,i)=>[x(i),y(Number(row[field]))].join(",")).join(" ");
      make("polyline",{points,class:"line "+arch+"-line "+(field===key?"training-line":"")});
      history.forEach((row,i)=>{
        const circle=make("circle",{cx:x(i),cy:y(Number(row[field])),r:2.8,fill:"var(--"+(arch==="cnn"?"accent":"bilstm")+")",stroke:"none"});
        const title=document.createElementNS(ns,"title");title.textContent=archName[arch]+" · epoch "+(i+1)+" · "+field+": "+fixed(row[field],4);circle.append(title);
        if(field==="val_"+key && i===restored){
          const marker=make("circle",{cx:x(i),cy:y(Number(row[field])),r:5.6,fill:"none",stroke:"var(--"+(arch==="cnn"?"accent":"bilstm")+")", "stroke-width":2});
          const tip=document.createElementNS(ns,"title");tip.textContent=archName[arch]+" · restored epoch "+(i+1);marker.append(tip);
        }
      });
    }
  }
  return svg;
}
function bestEpoch(history) {return history.reduce((best,row,i)=>Number(row.val_loss)<Number(history[best].val_loss)?i:best,0);}
function renderTraining() {
  const models=experiment.tasks[selectedTask].models, histories=Object.fromEntries(Object.entries(models).map(([a,m])=>[a,m.history]));
  const node=$("training-content"), checkpoints=element("section","","panel");
  const heading=element("div","","panel-heading");heading.append(element("h2","Early stopping"));checkpoints.append(heading);
  const list=element("div","","checkpoint-list");
  for(const [arch,history] of Object.entries(histories)) {
    const best=bestEpoch(history), item=element("div");
    item.append(element("span",archName[arch]),element("strong","Epoch "+(best+1)),element("span","Validation loss "+fixed(history[best].val_loss,4)+" · "+history.length+" epochs run","muted small"));
    list.append(item);
  }
  checkpoints.append(list,element("p","The lowest validation-loss weights are restored. Training beyond that point can increase overfitting.","footnote"));
  const charts=element("div","","split-panels");
  for(const key of ["accuracy","loss"]){
    const p=panel(key==="accuracy"?"Accuracy by epoch":"Loss by epoch","Solid: validation · dashed: training · ring: restored checkpoint");
    p.append(chart(histories,key));charts.append(p);
  }
  node.replaceChildren(checkpoints,charts);node.classList.add("stack");
}
function renderDataset() {
  const data=experiment.tasks[selectedTask], node=$("dataset-content");
  const totals=["train","validation","test"].map(name=>data.counts.reduce((total,row)=>total+Number(row[name]),0));
  const splitSummary=summary([["Training",num(totals[0]),"Vocabulary fitted here"],["Validation",num(totals[1]),"Checkpoint selection"],["Test",num(totals[2]),"Held out"]]);
  splitSummary.classList.add("no-margin");node.replaceChildren(splitSummary);
  const layout=element("div","","split-panels"), dist=panel("Training class distribution",data.counts.length+" classes · after duplicate cleaning");
  const list=element("div","","counts"), sorted=[...data.counts].sort((a,b)=>Number(b.train)-Number(a.train)), max=Number(sorted[0].train);
  for(const row of sorted){const r=element("div","","count");r.append(element("span",label(row[""])),bar(Number(row.train)/max),element("strong",num(row.train)));list.append(r);}
  dist.append(list,element("p",selectedTask==="emotion"?"The smaller emotion classes help explain the gap between accuracy and macro F1.":"The original test split contains 40 examples per intent.","footnote"));
  const classes=panel("Per-class errors",archName[selectedArchitecture]+" · top eight confusions"), model=data.models[selectedArchitecture];
  if(model.confusions.length) {const errors=table(["Actual","Predicted","Count"],model.confusions.map(r=>[label(r.actual),label(r.predicted),r.count]));errors.classList.add("confusions-table");classes.append(errors);}
  else classes.append(element("p","No misclassifications in the saved test results.","muted"));
  const splitAudit=panel("Split checks","Actual records after normalized duplicate removal");
  splitAudit.append(table(["Split","Source rows","Removed","Final rows"],["train","validation","test"].map(name=>{
    const row=data.audit[name];return [label(name),row.original===undefined?"From train":num(row.original),row.removed===undefined?"—":num(row.removed),num(row.kept)];
  })));
  if(selectedTask==="intent") splitAudit.append(element("p","Validation was drawn from the cleaned training pool; its rows are not removed duplicates.","footnote"));
  layout.append(dist,classes);node.append(layout);
  const bottom=element("div","","split-panels");
  const matrix=panel("Confusion matrix",archName[selectedArchitecture]+" · "+taskName[selectedTask]);
  const img=element("img","","matrix");img.src="/api/confusion/"+selectedTask+"/"+selectedArchitecture;img.alt="Actual versus predicted class confusion matrix";img.loading="lazy";img.addEventListener("error",()=>{img.replaceWith(element("p","Confusion image unavailable.","error"));});const link=element("a","","matrix-link");link.href=img.src;link.target="_blank";link.rel="noopener";link.append(img);
  matrix.append(link,element("p","Select the image to open the full-resolution matrix.","footnote"));
  const report=panel("Class-level metrics","All classes · lowest F1 first");
  const rows=Object.entries(model.report).sort((a,b)=>a[1]["f1-score"]-b[1]["f1-score"]);
  const reportTable=table(["Class","Precision","Recall","F1","Support"],rows.map(([name,r])=>[label(name),pct(r.precision),pct(r.recall),pct(r["f1-score"]),num(r.support)]));
  reportTable.classList.add("scroll-table");reportTable.tabIndex=0;reportTable.setAttribute("role","region");reportTable.setAttribute("aria-label","Class-level metrics");report.append(reportTable);
  bottom.append(matrix,report);node.append(bottom,splitAudit);node.classList.add("stack");
}
function renderArchitecture(){
  const node=$("architecture-content");node.replaceChildren();
  const shared=panel("Shared preprocessing","Fitted on training data only; exported within each saved model.");
  const flow=element("div","","flow-diagram");
  for(const [i,[title,desc]] of [["Raw text","English message"],["Vectorization","Lowercase · token IDs"],["Padding","48 positions"],["Embedding","48 × 64"],["Model branch","CNN or BiLSTM"],["Output","77 or 6 labels"]].entries()){
    if(i)flow.append(icon("arrow"));const step=element("div","","flow-step");step.append(element("strong",title),element("small",desc));flow.append(step);
  }
  shared.append(flow);
  const split=element("div","","split-panels");
  for(const [arch,description,layers,formula,detail] of [
    ["cnn","Learns local word patterns with sliding filters. Global max pooling selects the strongest activation for each filter.",[["Conv1D · ReLU","128 filters · kernel 3"],["Global max pooling","128 features"],["Dense · ReLU","64 units"],["Dropout","0.3"],["Softmax","77 / 6 classes"]],"Conv1D: (3 × 64 + 1) × 128 = 24,704","Convolution uses shared weights across the sequence; padded positions are masked before pooling."],
    ["bilstm","Reads the sequence in both directions and combines the final forward and backward hidden states.",[["Forward + backward LSTM","32 units per direction"],["Concatenate","64 features"],["Dense · ReLU","64 units"],["Dropout","0.3"],["Softmax","77 / 6 classes"]],"BiLSTM: 2 × 4 × 32 × (64 + 32 + 1) = 24,832","Each direction has input, forget and output gates plus a cell-state candidate. Padding is masked."]
  ]){
    const p=panel(archName[arch]);p.classList.add("arch-model",arch);p.append(element("p",description));const l=element("div","","layers");
    for(const [a,b] of layers){const row=element("div","","layer");row.append(element("strong",a),element("span",b));l.append(row);}
    p.append(l,element("div",formula,"formula"),element("p",detail));split.append(p);
  }
  const formulas=panel("Loss and parameter counts");
  formulas.append(element("div","Softmax: pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)","formula"),element("div","Cross-entropy: L = −log(pᵧ)  ·  Adam learning rate = 0.001","formula"),element("div","Dense: (input features + 1) × output units  ·  Embedding: V × 64","formula"));
  if(experiment){
    formulas.append(table(["Dataset","CNN parameters","BiLSTM parameters"],["intent","emotion"].map(task=>[taskName[task],...metricsFor(task).map(r=>num(r.parameters))])));
  }
  node.append(shared,split,formulas);node.classList.add("stack");
}
function renderExperiment(){taskControls();if(experiment){renderComparison();renderTraining();renderDataset();}renderArchitecture();}
renderExperiment();
api("/api/status").then(status=>{
  if(!status.models_present){
    $("model-error").textContent="Saved models are missing. Restore runs/seed42 before analyzing a message.";
    $("model-error").hidden=false;
  }
}).catch(()=>{});
api("/api/experiment").then(data=>{experiment=data;$("run-seed").textContent="Seed "+data.settings.seed+" · saved experiment";$("run-seed").hidden=false;renderExperiment();}).catch(err=>{for(const e of document.querySelectorAll("[data-experiment-error]")){e.textContent=err.message;e.hidden=false;}});
