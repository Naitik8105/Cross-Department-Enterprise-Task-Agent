"use strict";
const $ = id => document.getElementById(id);
const el = (tag,text) => { const n=document.createElement(tag); if(text!==undefined)n.textContent=text; return n; };
const label = s => s.replaceAll("_"," ").replace(/^./,c=>c.toUpperCase());
async function get(path){const response=await fetch(path); const data=await response.json(); if(!response.ok)throw Error(data.error || response.statusText);return data;}
function options(id,values){for(const v of values){const o=el("option",label(v));o.value=v;$(id).append(o);}}
function table(parent,cols,rows){const wrap=el("div");wrap.className="scroller";const t=el("table"),head=el("tr");cols.forEach(c=>head.append(el("th",c)));t.append(head);for(const row of rows){const tr=el("tr");row.forEach(c=>tr.append(el("td",c)));t.append(tr);}wrap.append(t);parent.append(wrap);}
function detail(parent,title,value){const d=el("details");d.append(el("summary",title),el("pre",JSON.stringify(value,null,2)));parent.append(d);}
const pct=x=>(x*100).toFixed(1)+"%";
function tags(parent,values){const p=el("p");values.forEach(v=>{const t=el("span",v);t.className="tag";p.append(t);});parent.append(p);}
function drawCase(r){
 const out=$("out");out.replaceChildren(el("h2","Case report"));
 const status=el("span",label(r.status.toLowerCase()));status.className="status"+(r.status==="COMPLETED"?"":" warn");out.append(status,el("p",r.reason));
 const i=r.interpretation;out.append(el("h3","Request interpretation"),el("p",(i.workflow?label(i.workflow):"No workflow")+(i.subject?" · "+i.subject:"")+(r.role?" · requested as "+r.role:"")+" · "+i.interpreter));
 if(i.tasks.length)tags(out,i.tasks);
 if(r.evidence_stages){out.append(el("h3","Evidence decision"));table(out,["Source","Records used","Confidence","Decision"],r.evidence_stages.map(s=>[s.source,s.evidence.map(e=>e.document+" → "+e.value).join(", ")||(s.note||"none"),pct(s.belief.posterior_confidence),label(s.belief.decision.toLowerCase())]));
  if(r.evidence.conflicts.length)out.append(el("p","Conflicts: "+r.evidence.conflicts.join("; ")));}
 if(r.schedule){out.append(el("h3","Staff schedule"));const values=r.schedule.assignment;
 if(Object.keys(values).length)table(out,["Task","Staff","Start"],Object.entries(values).sort((a,b)=>a[1][1]-b[1][1]).map(([id,[actor,start]])=>[id,actor,start]));
 out.append(el("p",r.schedule.nodes+" assignments tried · "+r.schedule.backtracks+" backtracks"));}
 if(r.plan.length){out.append(el("h3","Action plan"),el("p",r.plan.join(" → ")));}
 for(const change of r.replans)out.append(el("h3","Replanning"),el("p",change.failure+" failed. Revised route: "+change.revised.join(" → ")));
 if(r.conditions&&r.conditions.length)out.append(el("h3","Conditions"),el("p",r.conditions.join("; ")));
 if(r.approval_event)out.append(el("p","Director decision on "+r.approval_event.key+": "+r.approval_event.decision+" ("+r.approval_event.source+")"));
 if(r.execution){out.append(el("h3","IT execution"));table(out,["Policy","Tool","Reward"],r.execution.trace.map(t=>[label(r.execution.policy),t.action,t.reward]));}
 out.append(el("h3","Department handoffs"));const notes=el("dl");for(const n of r.handoffs)notes.append(el("dt",n.agent),el("dd",n.text));out.append(notes);
 const counts={};for(const c of r.tool_calls)counts[c.agent]=(counts[c.agent]||0)+1;
 out.append(el("h3","Agent activity"));table(out,["Agent","Reader role","Tools","Calls this case"],r.agents.map(a=>[a.department,a.reader_role,a.tools.join(", "),String(counts[a.department]||0)]));
 detail(out,"Final report",r.report);detail(out,"Tool calls",r.tool_calls);detail(out,"Messages between agents",r.messages);detail(out,"Task progress",r.progress);
 if(r.search)detail(out,"Retrieved records and directory path",r.search);if(r.evidence)detail(out,"Bayesian likelihoods and posterior",r.evidence);detail(out,"Execution ledger",r.events);
 if(r.execution)detail(out,"MDP state transitions",r.execution.trace);
 if(r.approval_event)detail(out,"External approval decision",r.approval_event);
 if(r.previous_schedule)detail(out,"Schedule before the change",r.previous_schedule);
}
let defaults={};
$("workflows").onchange=()=>{$("request").value=defaults[$("workflows").value]||"";};
$("scenarios").onchange=()=>{const pending=$("scenarios").value==="approval_pending";$("approval").hidden=!pending;
 const decision=$("approval").querySelector("select");decision.disabled=!pending;decision.value="";};
function form(id,target,path,draw){$(id).onsubmit=async e=>{e.preventDefault();const b=$(id).querySelector("button");b.disabled=true;$(target).replaceChildren(el("p","Working…"));try{draw(await get(path+"?"+new URLSearchParams(new FormData($(id)))));}catch(err){$(target).replaceChildren(el("p",err.message));}finally{b.disabled=false;}};}
form("run","out","/api/run",drawCase);
form("lookup","matches","/api/search",r=>{const out=$("matches");out.replaceChildren(el("h2","Directory path"),el("p",r.directory.path.join(" → ")+" · "+r.directory.visited+" visited"),el("h2","Matching records"));
 if(!r.matches.length)out.append(el("p","No matching records available to this role."));
 for(const m of r.matches){const n=el("div");n.className="entry";n.append(el("strong",m.title),el("p",m.snippet),el("small",m.id+" · rank "+m.rank+" · score "+m.score.toFixed(3)));out.append(n);}});
async function evaluation(){const out=$("metrics");try{const r=await get("/api/results");out.replaceChildren(el("h2","Integrated scenarios"));
 table(out,["Workflow","Scenario","Outcome"],r.integrated.runs.filter(x=>x.policy==="q_learning").map(x=>[label(x.case),label(x.scenario),label(x.status.toLowerCase())]));
 out.append(el("h3","Policy comparison"));table(out,["Policy","Completion","Mean return","Shifted env. return"],Object.entries(r.rl.aggregate).map(([k,v])=>[label(k),v.completion_percentage.mean.toFixed(1)+"%",v.cumulative_reward.mean.toFixed(2),r.rl.shifted_environment?r.rl.shifted_environment.aggregate[k].cumulative_reward.mean.toFixed(2):"–"]));
 const img=el("img");img.src="/curve.png";img.alt="Q-learning training return across five seeds";out.append(img);
 for(const [k,v] of Object.entries(r))detail(out,label(k)+" experiment",v);
 }catch(err){out.textContent=err.message;}}
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{document.querySelectorAll("main section").forEach(s=>s.hidden=s.id!==b.dataset.tab);document.querySelectorAll("nav button").forEach(n=>n.removeAttribute("aria-current"));b.setAttribute("aria-current","page");if(b.dataset.tab==="evaluation")evaluation();});
get("/api/options").then(r=>{defaults=r.requests;options("workflows",r.cases);options("scenarios",r.scenarios);options("roles",r.roles);options("requesters",r.roles);$("roles").value="IT_ADMIN";$("request").value=defaults[$("workflows").value];}).catch(e=>$("out").textContent=e.message);

