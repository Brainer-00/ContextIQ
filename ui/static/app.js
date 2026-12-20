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
function iconTitle(tag,title,symbol) {
  const heading=element(tag,"","icon-title");
  if(symbol) heading.append(icon(symbol));
  heading.append(document.createTextNode(title));
  return heading;
}

function panel(title, subtitle, symbol) {
  const node = element("section","","panel");
  const heading = element("div","","panel-heading");
  const content = element("div");
  content.append(symbol?iconTitle("h2",title,symbol):element("h2",title));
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
  const view = ["analyzer","comparison","reliability","training","datasets","architecture"].includes(requested) ? requested : "analyzer";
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



const pct = value => value == null ? "—" : (value * 100).toFixed(2) + "%";
const scorePct = value => value < 1 && value >= .99995 ? ">99.99%" : pct(value);
const num = value => Number(value).toLocaleString("en-US");
const fixed = (value, digits=2) => Number(value).toFixed(digits);
const names = {mlp:"MLP", cnn:"1D CNN", consensus:"Consensus"};
const archName = names;
const models = ["mlp","cnn"];
const categories = ["Company","Educational Institution","Artist","Athlete","Office Holder","Means of Transportation","Building","Natural Place","Village","Animal","Plant","Album","Film","Written Work"];
const symbols = ["company","school","artist","athlete","office","transport","building","nature","village","animal","plant","album","film","book"];
const examples = [
 ["Plant","A flowering shrub grows in mountain forests and produces white blossoms.","plant"],
 ["Animal","This nocturnal mammal hunts insects and shelters in tree hollows during the day.","animal"],
 ["Film","The feature film was directed by an independent filmmaker and released in cinemas.","film"],
 ["Company","The business manufactures batteries and sells its products to industrial customers.","company"],
 ["Transportation","A diesel-powered passenger ferry carries travellers between coastal ports.","transport"],
 ["Unsupported question","Can you recommend a film for tonight?","alert"]
];
function classLabel(text, tag="span") {
  const node=element(tag,"","icon-title"), index=categories.indexOf(text);
  node.append(icon(index<0?"alert":symbols[index]),document.createTextNode(text??"Needs review"));
  return node;
}
function resetResult() {
  $("empty-result").hidden=false;$("decision-results").hidden=true;
  $("raw-panel").hidden=true;$("form-error").hidden=true;
}
function updateCount() {
  const n=$("message").value.trim().split(/\s+/).filter(Boolean).length;
  $("word-count").textContent=n+" / 96 words";$("word-count").classList.toggle("error",n>96);
  return n;
}
$("message").addEventListener("input",()=>{updateCount();resetResult();});
$("clear-message").addEventListener("click",()=>{$("message").value="";updateCount();resetResult();$("message").focus();});
for(const [title,message,symbol] of examples){
  const btn=element("button","","example");btn.type="button";
  btn.append(iconTitle("span",title,symbol),icon("arrow"));
  btn.addEventListener("click",()=>{$("message").value=message;updateCount();resetResult();$("message").focus();});
  $("examples").append(btn);
}
function renderResults(data) {
  const result=data.consensus, review=result.status==="review";
  const card=element("div","","decision"), top=element("div","","decision-title");
  const state=iconTitle("span",review?"Needs review":"Model agreement",review?"alert":"check");
  state.classList.add("state");if(review)state.classList.add("review");
  top.append(element("span","Consensus"),state);
  card.append(top,classLabel(result.suggestion,"h3"),element("p",result.reason));
  const scores=element("div","","decision-scores"), raw=element("div","","split-panels");
  for(const arch of models){
    const output=data[arch], best=output.raw_top3[0], cell=element("div","","score-cell");
    cell.append(iconTitle("span",names[arch],arch==="cnn"?"layers":"network"),
      element("strong",scorePct(best.score)),classLabel(best.label),bar(best.score,arch),
      element("small",output.status==="review"?"Raw score · threshold not met":"Raw score · threshold passed","muted"));
    scores.append(cell);
    const list=element("div","","raw-list");list.append(iconTitle("h3",names[arch],arch==="cnn"?"layers":"network"));
    for(const row of output.raw_top3){
      const line=element("div","","rank-label");line.append(classLabel(row.label),element("strong",scorePct(row.score)));
      const item=element("div");item.append(line,bar(row.score,arch));list.append(item);
    }
    const remaining=Math.max(0,1-output.raw_top3.reduce((sum,row)=>sum+row.score,0));
    const line=element("div","","rank-label");line.append(element("span","Other 11 classes"),element("strong",pct(remaining)));
    const item=element("div");item.append(line,bar(remaining,"other"));list.append(item);raw.append(list);
  }
  card.append(scores);$("decision-results").replaceChildren(card);$("raw-results").replaceChildren(raw);
  $("empty-result").hidden=true;$("decision-results").hidden=false;$("raw-panel").hidden=false;
}
async function api(path, options){
  const response=await fetch(path,options);
  if(!response.ok){
    const body=await response.json().catch(()=>({}));
    throw new Error(typeof body.detail==="string"?body.detail:"Request failed. Check the terminal.");
  }
  return response.json();
}
$("message-form").addEventListener("submit",async event=>{
  event.preventDefault();resetResult();
  const text=$("message").value.trim(), error=$("form-error"), button=$("analyze-button");
  if(updateCount()>96||! /\p{L}/u.test(text)){error.textContent="Enter a description of one entity (1–96 words).";error.hidden=false;return;}
  const controls=[button,$("message"),$("clear-message"),...$("examples").children];
  controls.forEach(c=>c.disabled=true);button.textContent="Classifying…";$("review-panel").setAttribute("aria-busy","true");
  try{renderResults(await api("/api/analyze",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message:text})}));}
  catch(err){error.textContent=err.message;error.hidden=false;}
  finally{controls.forEach(c=>c.disabled=false);button.replaceChildren(document.createTextNode("Classify description"),icon("arrow"));$("review-panel").removeAttribute("aria-busy");}
});
function summary(items){
  const strip=element("div","","metric-summary");
  for(const [name,value,note] of items){
    const item=element("div");item.append(element("span",name),element("strong",value),element("small",note));strip.append(item);
  }
  return strip;
}
function metricRows(title, values){
  const group=element("div","","metric-group");group.append(element("h3",title));
  for(const [arch,value] of values){
    const row=element("div","","metric-row");row.append(element("span",names[arch]),bar(value,arch==="consensus"?"other":arch),element("strong",pct(value)));group.append(row);
  }
  return group;
}
function renderComparison(run,b){
  const node=$("comparison-content"), winner=models.reduce((a,c)=>b.models[a].test.accuracy>b.models[c].test.accuracy?a:c);
  node.replaceChildren(summary([["Best test accuracy",pct(b.models[winner].test.accuracy),names[winner]],["Official test set",num(run.audit.test.count),"Held-out descriptions"],["Accuracy difference",fixed(Math.abs(b.models.cnn.test.accuracy-b.models.mlp.test.accuracy)*100)+" pp","Raw top-1 accuracy"]]));
  const split=element("div","","split-panels"), quality=panel("Classification performance","Raw top-1, all test descriptions","target");
  for(const [key,title] of [["accuracy","Accuracy"],["macro_f1","Macro F1"],["precision","Macro precision"],["recall","Macro recall"]]){
    quality.append(metricRows(title,models.map(a=>[a,key==="precision"||key==="recall"?b.models[a].report["macro avg"][key]:b.models[a].test[key]])));
  }
  const cost=panel("Computational cost","Measured on this run","clock");
  cost.append(table(["Metric",...models.map(a=>names[a])],[["Parameters",...models.map(a=>num(run.models[a].parameters))],["Training time",...models.map(a=>fixed(run.models[a].seconds)+" s")],["Epochs",...models.map(a=>run.models[a].history.loss.length)]]));
  split.append(quality,cost);node.append(split);
}
function renderReliability(b){
  const node=$("reliability-content"), entries=[...models.map(a=>[a,b.models[a]]),["consensus",b.consensus]];
  const m=b.consensus.test, quality=panel("Selective prediction","Withheld labels are not counted as correct predictions.","target");
  node.replaceChildren(summary([["Accepted known accuracy",pct(m.accepted_accuracy_known),"Not overall accuracy"],["Known coverage",pct(m.coverage),"Fraction receiving suggestions"],["Unrelated requests rejected",pct(m.unknown_rejection),"500 external test requests"]]));
  for(const [key,title] of [["accepted_accuracy_known","Accepted known accuracy"],["coverage","Known coverage"],["correct_rate","Correct suggestions / all known"],["unknown_rejection","External request rejection"]])quality.append(metricRows(title,entries.map(([a,r])=>[a,r.test[key]])));
  const outcomes=panel("False suggestions","Counts on the official and external test sets","alert");
  outcomes.append(table(["Policy","Wrong known","Wrong external"],entries.map(([a,r])=>[names[a],num(r.test.wrong_accepted_known),num(r.test.wrong_accepted_unknown)])));
  const split=element("div","","split-panels");split.append(quality,outcomes);node.append(split);
  for(const [suite,rowsKey,title] of [["challenge","rows","Original challenge"],["stress","stress_rows","Extended stress test"]]){
    const p=panel(title,"Authored examples, not a representative accuracy estimate","clipboard");
    p.append(table(["Policy","Known correct","Known wrong accepted","Unknown rejected"],entries.map(([a,r])=>[names[a],r[suite].known_correct+"/"+r[suite].known_total,r[suite].known_wrong_accepted,r[suite].unknown_rejected+"/"+r[suite].unknown_total])));
    const details=table(["Description","Expected","MLP","CNN","Consensus"],b.consensus[rowsKey].map((r,i)=>[r.text,r.expected,...models.map(a=>b.models[a][rowsKey][i].actual),r.actual]));
    details.classList.add("scroll-table");details.tabIndex=0;p.append(details);node.append(p);
  }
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
        const circle=make("circle",{cx:x(i),cy:y(Number(row[field])),r:2.8,fill:"var(--"+(arch==="cnn"?"accent":"mlp")+")",stroke:"none"});
        const title=document.createElementNS(ns,"title");title.textContent=archName[arch]+" · epoch "+(i+1)+" · "+field+": "+fixed(row[field],4);circle.append(title);
        if(field==="val_"+key && i===restored){
          const marker=make("circle",{cx:x(i),cy:y(Number(row[field])),r:5.6,fill:"none",stroke:"var(--"+(arch==="cnn"?"accent":"mlp")+")", "stroke-width":2});
          const tip=document.createElementNS(ns,"title");tip.textContent=archName[arch]+" · restored epoch "+(i+1);marker.append(tip);
        }
      });
    }
  }
  return svg;
}
function bestEpoch(history) {return history.reduce((best,row,i)=>Number(row.val_loss)<Number(history[best].val_loss)?i:best,0);}

function renderTraining(run){
  const histories=Object.fromEntries(models.map(a=>[a,run.models[a].history.loss.map((_,i)=>Object.fromEntries(Object.entries(run.models[a].history).map(([k,v])=>[k,v[i]])))]));
  const node=$("training-content");node.classList.add("stack");
  const checkpoint=panel("Restored checkpoints","Best validation loss","clock");
  checkpoint.append(table(["Model","Epoch","Validation loss","Validation accuracy"],models.map(a=>{const i=bestEpoch(histories[a]);return [names[a],i+1,fixed(histories[a][i].val_loss,4),pct(histories[a][i].val_accuracy)];})));
  const split=element("div","","split-panels");
  for(const key of ["accuracy","loss"]){const p=panel(key==="accuracy"?"Accuracy":"Cross-entropy loss","Solid: validation · dashed: training","line");p.append(chart(histories,key));split.append(p);}
  node.replaceChildren(checkpoint,split);
}
let activeModel="cnn";
function renderDataset(run,b){
  const node=$("dataset-content");node.classList.add("stack");
  node.replaceChildren(summary([["Training",num(run.audit.train.count),"Sampled official train"],["Validation",num(run.audit.validation.count),"Threshold selection"],["Test",num(run.audit.test.count),"Official held-out split"]]));
  const counts=panel("Class distribution","Actual split counts after overlap checks","data");
  const distribution=table(["Category","Train","Validation","Test"],run.labels.map((label,i)=>[classLabel(label),...["train","validation","test"].map(s=>num(run.audit[s].class_counts[i]))]));
  distribution.classList.add("numeric-table");counts.append(distribution);
  const matrix=panel(names[activeModel]+" confusion matrix","Rows: true class · columns: predicted class · raw predictions","grid"), values=b.models[activeModel].confusion_matrix;
  const grid=table(["True / predicted",...run.labels.map((_,i)=>String(i+1))],values.map((row,i)=>[String(i+1)+". "+run.labels[i],...row.map((count,j)=>{const cell=element("span",num(count));cell.title=run.labels[i]+" → "+run.labels[j]+": "+count;cell.style.display="block";cell.style.background="color-mix(in srgb, var(--accent) "+Math.min(70,count/Math.max(1,row.reduce((s,v)=>s+v,0))*70)+"%, transparent)";cell.style.borderRadius="3px";return cell;})]));
  grid.classList.add("matrix-table");matrix.append(grid);
  const perClass=panel(names[activeModel]+" per-class metrics","Precision, recall and F1 for each category","target");
  perClass.append(table(["Class","Precision","Recall","F1"],run.labels.map(l=>[classLabel(l),...["precision","recall","f1-score"].map(k=>pct(b.models[activeModel].report[l][k]))])));
  node.append(counts,matrix,perClass);
}
function renderArchitecture(){
  const node=$("architecture-content");node.classList.add("stack");
  const shared=panel("Shared input pipeline","Identical data and embeddings for both models","network");
  shared.append(table(["Stage","Configuration"],[["Text","English entity description"],["Tokenizer","Training vocabulary · up to 25,000 tokens"],["Sequence","96 tokens"],["Embedding","100-dimensional trainable GloVe"],["Output","14-way softmax"]]));
  const split=element("div","","split-panels");
  for(const [arch,layers] of [["mlp",["Masked mean and max pooling","Dense 128 · ReLU","Dropout 0.25","Dense 64 · ReLU","Dropout 0.25","Dense 14 · Softmax"]],["cnn",["Masked mean pooling","Conv1D 48 filters · width 3","Conv1D 48 filters · width 5","Global max pooling + concatenation","Dense 128 · ReLU","Dropout 0.25","Dense 14 · Softmax"]]]){
    const p=panel(names[arch],undefined,arch==="cnn"?"layers":"network");p.classList.add("arch-model",arch);
    const stack=element("div","","layers");layers.forEach((l,i)=>{const row=element("div","","layer");row.append(element("span",String(i+1)),element("strong",l));stack.append(row);});p.append(stack);split.append(p);
  }
  const math=panel("Equations and optimization","Shared objective","hash");
  for(const t of ["Softmax: pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)","Sparse cross-entropy: L = −log(pᵧ)","Adam · initial learning rate 0.001","Early stopping · restore best validation loss","Consensus · independently accepted equal labels; explicit questions withheld"])math.append(element("div",t,"formula"));
  node.replaceChildren(shared,split,math);
}
renderArchitecture();
api("/api/status").then(r=>{if(!r.models_present){$("model-error").textContent="Saved V4 models are missing. Train or restore runs/v4_seed42.";$("model-error").hidden=false;}}).catch(()=>{$("model-error").textContent="Could not reach the local server.";$("model-error").hidden=false;});
api("/api/experiment").then(({run,benchmark:b})=>{
  $("run-seed").textContent="Seed "+run.seed+" · Local run";$("run-seed").hidden=false;
  renderComparison(run,b);renderReliability(b);renderTraining(run);renderDataset(run,b);
  for(const a of models){const btn=element("button",names[a]);btn.type="button";btn.classList.toggle("active",a===activeModel);btn.setAttribute("aria-pressed",String(a===activeModel));
    btn.addEventListener("click",()=>{activeModel=a;for(const child of $("dataset-model").children){const active=child===btn;child.classList.toggle("active",active);child.setAttribute("aria-pressed",String(active));}renderDataset(run,b);});$("dataset-model").append(btn);}
}).catch(err=>{for(const e of document.querySelectorAll("[data-experiment-error]")){e.textContent=err.message;e.hidden=false;}});
