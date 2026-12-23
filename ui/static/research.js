import {$, el, icon, pct, num, label, names, panel, table, metric, row, note} from "./components.js";
const architectures = ["mlp", "cnn"];
const legend = items => el("div", "legend", items.map(([cls, name]) => el("span", "", el("i", "dot " + cls), name)));
const modelLegend = () => legend(architectures.map(a => [a, names[a]]));

function comparison(data) {
  const {models} = data;
  const winner = architectures.reduce((a,b) => models[a].macro_f1 >= models[b].macro_f1 ? a : b);
  return [
    el("div", "metric-grid",
      metric("MLP accuracy", pct(models.mlp.accuracy), "Official test rows", "layers"),
      metric("CNN accuracy", pct(models.cnn.accuracy), "Official test rows", "branch"),
      metric("Higher macro F1", names[winner], pct(models[winner].macro_f1), "check"),
      metric("Held-out samples", num(data.splits.test), "77 equally supported classes", "data")),
    el("div", "two-grid", ...[["Accuracy","accuracy"],["Macro F1","macro_f1"]].map(([title,key]) => panel(title,"compare", modelLegend(),
      architectures.map(a => row(names[a],models[a][key],a)),
      el("p","muted small","Scale: 0–100%")))),
    panel("Neural-head comparison", "clipboard", table(["Model","Accuracy","Macro F1","Parameters","Training time","Epochs"],
      architectures.map(a => [names[a],pct(models[a].accuracy),pct(models[a].macro_f1),num(models[a].parameters),models[a].seconds.toFixed(2)+" s",models[a].history.loss.length])),
      note("Both heads use the same frozen MiniLM token features. Training time measures the head, not encoder precomputation. These are raw classification metrics, separate from the review policy.")),
    panel("Confusion matrix", "grid", matrixExplorer(data)),
  ];
}

function matrixExplorer(data) {
  const select = el("select", "");
  select.setAttribute("aria-label","Confusion matrix model");
  for(const a of architectures) { const opt=el("option","",names[a]); opt.value=a; select.append(opt); }
  select.value="cnn";
  const canvas = el("canvas","");
  canvas.width=canvas.height=data.labels.length;
  canvas.setAttribute("role","img");
  canvas.setAttribute("aria-label","Actual rows, predicted columns. Detailed errors are listed alongside.");
  const caption = el("p","matrix-caption","Hover over a cell to inspect actual and predicted labels.");
  const mistakes = el("div","");
  function draw() {
    const matrix=data.models[select.value].confusion_matrix, ctx=canvas.getContext("2d");
    const computed=getComputedStyle(document.documentElement);
    ctx.fillStyle=computed.getPropertyValue("--raised").trim(); ctx.fillRect(0,0,canvas.width,canvas.height);
    const color=computed.getPropertyValue("--accent").trim();
    const errors=[];
    matrix.forEach((r,i)=>r.forEach((count,j)=>{
      if(count){ctx.globalAlpha=.12+.88*count/40;ctx.fillStyle=color;ctx.fillRect(j,i,1,1);}
      if(i!==j && count) errors.push([label(data.labels[i]),label(data.labels[j]),count]);
    }));
    ctx.globalAlpha=1;
    mistakes.replaceChildren(el("h3","","Most frequent errors"),table(["Actual","Predicted","Count"],errors.sort((a,b)=>b[2]-a[2]).slice(0,10)));
  }
  canvas.addEventListener("pointermove", event=>{
    const rect=canvas.getBoundingClientRect(), n=data.labels.length;
    const i=Math.min(n-1,Math.max(0,Math.floor((event.clientY-rect.top)*n/rect.height)));
    const j=Math.min(n-1,Math.max(0,Math.floor((event.clientX-rect.left)*n/rect.width)));
    caption.textContent=label(data.labels[i])+" → "+label(data.labels[j])+": "+data.models[select.value].confusion_matrix[i][j]+" of 40";
  });
  select.addEventListener("change", () => { caption.textContent = "Hover over a cell to inspect actual and predicted labels."; draw(); });
  document.addEventListener("themechange",draw);
  draw();
  return el("div","",el("div","controls",select,el("span","muted small","77 × 77 · Stronger color indicates more examples")),el("div","matrix-wrap",el("div","",canvas,caption),mistakes));
}

function stacked(result) {
  const parts=[["good",result.correct],["bad",result.wrong_accepted],["review",result.reviewed]];
  const stack=el("div","stackbar",parts.map(([cls,count])=>{const node=el("span",cls);node.style.width=(100*count/result.known_total)+"%";node.title=num(count);return node;}));
  return el("div","",stack,legend([["good",num(result.correct)+" correct"],["bad",num(result.wrong_accepted)+" wrong"],["review",num(result.reviewed)+" reviewed"]]));
}
function reliability(data) {
  const system=data.system;
  const corpora={go:"GoEmotions",dair:"Emotion",daily:"DailyDialog"};
  return [
    el("div","metric-grid",
      metric("Balanced exact precision",pct(data.exact.balanced.accepted_accuracy),"Among accepted labels","target"),
      metric("Balanced exact coverage",pct(data.exact.balanced.coverage),"Of known test messages","compare"),
      metric("Strict exact precision",pct(data.exact.strict.accepted_accuracy),"Among accepted labels","lock"),
      metric("Unknown rejection",pct(data.exact.balanced.unknown_rejection),num(data.exact.balanced.unknown_total)+" outside messages","globe")),
    panel("Exact-intent decision policy","target",...["balanced","strict"].map(m=>el("div","",el("h3","",label(m)),stacked(data.exact[m]))),
      table(["Mode","Accepted precision","Coverage","Unknown rejected"],["balanced","strict"].map(m=>[label(m),pct(data.exact[m].accepted_accuracy),pct(data.exact[m].coverage),num(data.exact[m].unknown_total-data.exact[m].unknown_wrong_accepted)+" / "+num(data.exact[m].unknown_total)])),
      note("Archived policy-stage results, before live spelling and multi-request guards. Rejected or reviewed inputs are not counted as correct exact intents.")),
    panel("Broader topic evidence","layers",table(["Mode","Correct","Wrong","Reviewed","Accepted precision"],["balanced","strict"].map(m=>[label(m),num(data.topics[m].correct),num(data.topics[m].wrong_accepted),num(data.topics[m].reviewed),pct(data.topics[m].accepted_accuracy)])),note("Topic evaluation includes exact intents mapped to their topics. These are not additional exact classifications.")),
    panel("End-to-end challenge suite","clipboard",table(["Check","Total","Correct / rejected","Wrong","Review"],[
      ["Known exact intent",system.intent_known,system.intent_correct,system.intent_wrong,system.intent_review],
      ["Known banking topic",system.intent_known,system.topic_correct,system.topic_wrong,system.topic_review],
      ["Other inputs (including invalid)",system.unknown_total,system.unknown_rejected,system.unknown_total-system.unknown_rejected,"—"],
      ["Emotion",system.emotion_known,system.emotion_correct,system.emotion_wrong,system.emotion_review],
      ["Invalid input",system.invalid_total,system.invalid_rejected,system.invalid_total-system.invalid_rejected,"—"]
    ]),note("Small, deliberately difficult challenge suite. Review is a valid safe outcome, but does not demonstrate correct classification.")),
    panel("Stress tests","alert",table(["Scenario","Messages","Correct exact / rejection","Wrong accepted","Reviewed"],Object.entries(data.stress).map(([key,r])=>[label(key),r.total,r.correct,r.wrong_accepted,r.reviewed])),note("For multi-request and outside messages, correct means withholding an exact intent; those rejections are also counted as reviews.")),
    panel("Emotion evaluation","heart",table(["Dataset","Mode","Messages","Label precision","Message coverage","Micro F1"],Object.entries(data.emotion).flatMap(([k,modes])=>Object.entries(modes).map(([m,r])=>[corpora[k]||k,label(m),num(r.total),pct(r.precision),pct(r.coverage),pct(r.micro_f1)]))),note("General emotion-stage benchmarks, not a claim about mental states or the final system on arbitrary messages. Labels are multi-label families; precision and coverage have different denominators.")),
    el("div","two-grid",
      panel("Spelling recovery","message",metric("Correct typo cases",data.spelling.typo.correct+" / "+data.spelling.typo.total,data.spelling.typo.baseline_correct+" before recovery","check")),
      panel("Neutral safeguards","neutral",metric("Emotional messages mislabeled neutral",num(data.neutral.guarded.wrong_neutral),num(data.neutral.baseline.wrong_neutral)+" before guard · "+num(data.neutral.guarded.emotional)+" emotional examples","heart")))
  ];
}

function lineChart(data, metricKey) {
  const ns="http://www.w3.org/2000/svg", svg=document.createElementNS(ns,"svg");
  svg.setAttribute("viewBox","0 0 560 250");svg.setAttribute("class","chart");svg.setAttribute("role","img");svg.setAttribute("aria-label",metricKey+" by epoch, solid training and dashed validation");
  const maxEpoch=Math.max(...architectures.map(a=>data.models[a].history[metricKey].length));
  const max=metricKey==="accuracy"?1:Math.ceil(Math.max(...architectures.flatMap(a=>[...data.models[a].history[metricKey],...data.models[a].history["val_"+metricKey]])));
  const node=(tag,attrs,text)=>{const n=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);if(text!==undefined)n.textContent=text;svg.append(n);return n;};
  const x=i=>48+i*488/Math.max(1,maxEpoch-1),y=v=>212-v*189/max;
  for(let i=0;i<=4;i++){const v=max*i/4;node("line",{x1:48,x2:536,y1:y(v),y2:y(v)});node("text",{x:40,y:y(v)+4,"text-anchor":"end"},metricKey==="accuracy"?Math.round(v*100)+"%":v.toFixed(1));}
  for(let i=0;i<maxEpoch;i++){if(i===0||i===maxEpoch-1||i%2===1)node("text",{x:x(i),y:231,"text-anchor":"middle"},i+1);}
  for(const a of architectures)for(const [key,cls] of [[metricKey,""],["val_"+metricKey,"validation"]]){
    const series=data.models[a].history[key];node("path",{d:series.map((v,i)=>(i?"L":"M")+x(i)+" "+y(v)).join(" "),class:a+" "+cls});
    series.forEach((v,i)=>{const c=node("circle",{cx:x(i),cy:y(v),r:2.5,fill:"var(--"+a+")",stroke:"none"});const title=document.createElementNS(ns,"title");title.textContent=names[a]+" "+(cls?"validation":"training")+", epoch "+(i+1)+": "+(metricKey==="accuracy"?pct(v):v.toFixed(4));c.append(title);});
  }
  return svg;
}
function training(data) {
  return [
    el("div","two-grid",panel("Accuracy by epoch","line",modelLegend(),el("p","muted small","Solid = training · dashed = validation"),lineChart(data,"accuracy")),
      panel("Loss by epoch","line",modelLegend(),el("p","muted small","Solid = training · dashed = validation"),lineChart(data,"loss"))),
    panel("Training summary","clipboard",table(["Model","Epochs","Best validation loss epoch","Validation loss","Validation accuracy"],architectures.map(a=>{
      const h=data.models[a].history, best=h.val_loss.indexOf(Math.min(...h.val_loss));return [names[a],h.loss.length,best+1,h.val_loss[best].toFixed(4),pct(h.val_accuracy[best])];
    })),note("Both heads were trained independently on identical frozen MiniLM features with Adam and sparse categorical cross-entropy. The curves show the saved reference run."))
  ];
}
function datasets(data) {
  const total=Object.values(data.splits).reduce((a,b)=>a+b,0);
  const search=el("input","");search.type="search";search.placeholder="Search intent classes";search.setAttribute("aria-label","Search intent classes");
  const select=el("select","");select.setAttribute("aria-label","Per-class model");for(const a of architectures){const option=el("option","",names[a]);option.value=a;select.append(option);}select.value="cnn";
  const listing=el("div","class-results"), count=el("span","muted small");
  function filter(){const q=search.value.toLowerCase().trim();const rows=Object.entries(data.groups).flatMap(([group,classes])=>classes.map(key=>[key,group])).filter(([key,group])=>(label(key)+" "+group).toLowerCase().includes(q)).map(([key,group])=>{const r=data.models[select.value].per_class[key];return [label(key),group,pct(r.precision),pct(r.recall),pct(r["f1-score"]),num(r.support)];});count.textContent=rows.length+(rows.length===1?" class":" classes");const grid=rows.length?table(["Intent","Topic","Precision","Recall","F1","Support"],rows):el("p","muted","No matching classes.");if(rows.length){grid.tabIndex=0;grid.setAttribute("role","region");grid.setAttribute("aria-label","Per-class test results");}listing.replaceChildren(grid);}
  search.addEventListener("input",filter);select.addEventListener("change",filter);filter();
  return [
    panel("Banking77","data",el("div","metric-grid",metric("Training",num(data.splits.train),"Includes training-only augmentation","data"),metric("Validation",num(data.splits.val),"Disjoint cleaned split","clipboard"),metric("Test",num(data.splits.test),"Official held-out split","target"),metric("Intent classes",num(data.labels.length),Object.keys(data.groups).length+" broader topics","layers")),
      ...Object.entries(data.splits).map(([key,n])=>row(key==="val"?"Validation":label(key),n/total,"mlp",num(n))),
      note("The original training source is Banking77; augmentation adds spelling variants and emotion suffixes only to training data.")),
    panel("Intent classes and test results","grid",el("div","controls",search,select,count),listing),
    panel("Emotion training sources","heart",table(["Corpus","Training rows"],Object.entries(data.emotion_training).map(([k,n])=>[{go:"GoEmotions",dair:"Emotion",daily:"DailyDialog"}[k]||label(k),num(n)])),note("The emotion pipeline is separate from the MLP/CNN banking-intent comparison. It combines pretrained emotion evidence with fitted family and neutral safeguards."))
  ];
}
function flowNode(title,glyph,description){return el("div","flow-node",el("h3","",icon(glyph),title),el("p","",description));}
const arrow=()=>el("div","flow-arrow",icon("arrow"));
function architecture() {
  return [
    panel("Banking intent pipeline","network",el("div","flow",
      flowNode("English customer message","message","Input validation and conservative spelling recovery when needed."),arrow(),
      flowNode("Frozen MiniLM encoder","layers","64 × 384 contextual token features, shared by both neural heads."),arrow(),
      el("div","flow-branches",flowNode("MLP","layers","Masked mean and max pooling → Dense 128 → Dense 64 → 77-way softmax."),flowNode("1D CNN","branch","64-channel projection → width-3 and width-5 convolutions → global max and mean pooling → Dense 128 → 77-way softmax.")),arrow(),
      flowNode("Evidence and scope checks","target","Combine neural scores, retrieval, banking-domain evidence and a pretrained entailment verifier."),arrow(),
      el("div","flow-branches",flowNode("Exact intent / topic","check","Suggest the narrowest supported classification."),flowNode("Needs review","alert","Withhold insufficient, conflicting or unsupported classifications.")))),
    panel("Independent emotion pipeline","heart",el("div","flow",
      flowNode("Original message","message","The emotion model receives the original text, not a guessed intent."),arrow(),
      flowNode("Pretrained emotion features","layers","Fine-label and family evidence from pretrained classifiers, combined with fitted task-aware and neutral safeguards."),arrow(),
      el("div","flow-branches",flowNode("Supported emotion families","joy","Anger, disgust, fear, joy, sadness, surprise, neutral."),flowNode("Needs review","alert","No emotion suggestion when evidence is insufficient.")))),
    note("ContextIQ is a classifier, not a generative chatbot. It does not execute banking actions, verify events or infer clinical emotional states.")
  ];
}
const renderers={comparison,reliability,training,datasets,architecture};
export function renderResearch(key,data){$("#"+key+"-content").replaceChildren(...renderers[key](data));}
