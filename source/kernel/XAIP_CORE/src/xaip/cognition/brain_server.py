"""A bounded, authenticated loopback Command Deck using only the standard library.

The workspace owner exclusively owns the brain directory and its private key.
Every API request revalidates its HMAC checkpoint, signed dossier and workspace
bindings. Browser clients obtain an ephemeral capability from the HTML meta tag
``xaip-capability`` and send it as ``X-XAIP-Token``; this is never the brain key.
The server is deliberately serial, so one transaction owns disk and memory.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import secrets
import socket
import tempfile
import threading
import time
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from xaip.instructions import capture_agent, restore_agent
from xaip.kernel.kernel import CheckpointError, Kernel
from xaip.python_tools import atomic_bytes
from xaip.cognition.brain_workspace import _dossier, _key, _resume, _root, _zone, run_brain_cycle
from xaip.cognition.brain_workspace import bind_projectx, open_projectx_brain, persist_projectx, projectx_brain_id

MAX_JSON_BYTES = 1_000_000
_CLOSE_DRAIN_BYTES = MAX_JSON_BYTES
_CLOSE_DRAIN_SECONDS = 0.1
_COUNTS = {'concepts':('semantic','CONCEPT|'),'schemas':('semantic','SCHEMA|'),
           'tools':('procedural','TOOL|'),'phrases':('semantic','PHRASE|'),
           'facts':('semantic','FACT|'),'relations':('semantic','RELATION|')}

_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="xaip-capability" content="__CAPABILITY__"><title>XAIP · Command Deck</title>
<style>
:root{color-scheme:dark;--bg:#0a0e17;--panel:#131b29;--line:#29364b;--muted:#9baac1;--text:#e8eef9;--accent:#76e6ce}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 15% 0,#162b3a,transparent 55%),var(--bg);font:15px/1.6 system-ui,sans-serif;color:var(--text)}
main{max-width:1320px;margin:auto;padding:34px 28px}header{display:flex;justify-content:space-between;align-items:center;gap:24px;margin-bottom:26px}
.eyebrow{color:var(--accent);font:600 12px/1.5 ui-monospace,monospace;letter-spacing:.17em}h1{font-size:34px;line-height:1.15;margin:8px 0}h2{font-size:18px;margin:0 0 12px}p{margin:8px 0;color:var(--muted)}
.badge{border:1px solid var(--line);border-radius:30px;padding:8px 14px;font-size:13px;white-space:nowrap}.good{color:var(--accent)}.bad{color:#ff969a}
.counts{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:24px}.count{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}.count strong{display:block;font-size:28px;font-weight:600}.count span{color:var(--muted);text-transform:capitalize;font-size:13px}
.layout{display:grid;grid-template-columns:1.2fr 1fr;gap:20px}.panel{background:#111a28d9;border:1px solid var(--line);border-radius:14px;padding:22px;margin-bottom:20px}
label{display:block;color:var(--muted);font-size:13px;margin:12px 0 6px}input,textarea,select{width:100%;background:#0b121e;border:1px solid #34435d;border-radius:8px;padding:12px;color:var(--text);font:inherit}textarea{resize:vertical;min-height:140px;font:13px/1.55 ui-monospace,monospace}
button{cursor:pointer;background:var(--accent);color:#09231e;border:0;border-radius:8px;padding:11px 16px;font-weight:650;font-size:14px}button.secondary{background:#23324a;color:var(--text)}button:disabled{opacity:.5;cursor:wait}button:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.row{display:flex;gap:10px;align-items:center;margin-top:14px}.row select{width:auto}.note{font-size:12px}.output{overflow:auto;max-height:290px;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.65 ui-monospace,monospace;color:#c9d7ec;background:#0b121e;border-radius:8px;padding:14px;min-height:72px}
details summary{cursor:pointer;color:var(--accent);font-size:14px}#dossier{max-height:520px}.console{min-height:170px;max-height:420px}.clock{font-size:12px;color:var(--muted)}
@media(max-width:850px){.counts{grid-template-columns:repeat(3,1fr)}.layout{grid-template-columns:1fr}header{align-items:flex-start;flex-direction:column}main{padding:22px 16px}.panel{padding:18px}}@media(max-width:420px){.counts{grid-template-columns:repeat(2,1fr)}.row{flex-wrap:wrap}h1{font-size:28px}}
</style></head><body><main>
<header><div><div class="eyebrow">XAIP / LOCAL COGNITION</div><h1>Command Deck</h1><p>Grounded memory, checked proposals, and persistent learning.</p></div><div><div id="health" class="badge" role="status">Checking brain authentication…</div><div id="clock" class="clock"></div></div></header>
<div id="counts" class="counts"></div><div class="panel"><div id="native-accelerator" class="badge" role="status">Native Rust Accelerator · checking</div><h2 style="margin-top:14px">System Health</h2><p id="system-health" role="status">Checking RAM, disk and local accelerator speedup…</p></div><div class="layout"><section>
<div class="panel"><h2>Ask the brain</h2><p>Answers carry the evidence stored in this brain. Unseen claims remain unknown.</p><form id="ask-form"><label for="ask-mode">Command</label><select id="ask-mode"><option value="say">Say / taught phrase</option><option value="query_knowledge">Query knowledge</option><option value="teach_phrase">Teach a phrase</option></select><label for="question">Question or example phrase</label><input id="question" required maxlength="4096" placeholder="What do you know about retries?" autocomplete="off"><div id="teaching" hidden><label for="canonical">Canonical XAIP command</label><input id="canonical" maxlength="4096" placeholder="ask retries"></div><div class="row"><button type="submit">Send command</button></div></form><pre id="answer" class="output" aria-live="polite">Ask a question to see its grounded answer and evidence.</pre></div>
<div class="panel"><h2>System-2 proposal airlock</h2><p>Paste a JSON candidate or batch. Finite checks decide what can enter memory.</p><form id="proposal-form"><label for="proposal">Candidate JSON</label><textarea id="proposal" required spellcheck="false">{"kind":"code","tool_name":"triple","source":"def triple(x):\n    return x * 3\n","param_names":["x"],"examples":[{"args":[2],"expected":6},{"args":[4],"expected":12}]}</textarea><div class="row"><button type="submit">Verify &amp; persist</button></div></form></div>
<div class="panel"><h2>Brain cycle</h2><p>Process the inbox, verify local candidates, and refresh the signed status.</p><div class="row"><label for="exercises">Exercises</label><select id="exercises"><option>0</option><option>1</option><option selected>2</option><option>3</option><option>4</option></select><button id="cycle">Run cycle</button><button id="refresh" class="secondary">Refresh</button></div></div>
</section><aside><div class="panel"><h2>Evidence &amp; boundaries</h2><label>Contested claims</label><pre id="contested" class="output">Waiting for authenticated evidence…</pre><label>Preconditions</label><pre id="preconditions" class="output">Waiting for authenticated evidence…</pre><details><summary>Authenticated BRAIN_STATUS.md</summary><pre id="dossier" class="output"></pre></details></div>
<div class="panel"><h2>Command console</h2><p class="note">Receipts from this session. The private authentication key is never displayed.</p><pre id="console" class="output console" aria-live="polite">Ready.</pre></div></aside></div></main>
<script>
const token=document.querySelector('meta[name="xaip-capability"]').content;
const byId=id=>document.getElementById(id);const format=value=>JSON.stringify(value,null,2);let busy=false;
function renderSystemHealth(status){const a=status.accelerator||{};const h=status.system_health||{};const gib=n=>typeof n==='number'?(n/1073741824).toFixed(2)+' GiB':'unavailable';const badge=byId('native-accelerator');badge.textContent='Native Rust Accelerator · '+(a.library_loaded?'rust_cdylib active':'python_fallback');badge.className='badge '+(a.library_loaded?'good':'');const ratio=typeof a.prepared_run_speedup_ratio==='number'?a.prepared_run_speedup_ratio:a.speedup_ratio;byId('system-health').textContent='RAM '+gib(h.ram?.available_bytes)+' available / '+gib(h.ram?.total_bytes)+' · Disk '+gib(h.disk?.free_bytes)+' free · '+(h.cpu?.logical_count||'?')+' logical CPUs · Prepared batch speedup '+(typeof ratio==='number'?ratio.toFixed(2)+'×':'unmeasured')+(typeof a.end_to_end_speedup_ratio==='number'?' · Including preparation '+a.end_to_end_speedup_ratio.toFixed(2)+'×':'')}
function log(label,value){const out=byId('console');out.textContent=(label+'\n'+format(value)+'\n\n'+out.textContent).slice(0,24000)}
async function api(path,body){const response=await fetch(path,{method:body===undefined?'GET':'POST',credentials:'omit',cache:'no-store',headers:{'X-XAIP-Token':token,'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)});const result=await response.json();if(!response.ok)throw new Error(result.message||result.status);return result}
async function refresh(){try{const status=await api('/api/status');renderSystemHealth(status);byId('health').textContent='● HMAC verified · cycle '+status.cycle;byId('health').className='badge good';byId('clock').textContent='Live · '+new Date().toLocaleTimeString();byId('counts').replaceChildren(...Object.entries(status.memory_counts).map(([key,n])=>{const item=document.createElement('div');item.className='count';const value=document.createElement('strong');value.textContent=n;const label=document.createElement('span');label.textContent=key;item.append(value,label);return item}));byId('contested').textContent=format(status.contested);byId('preconditions').textContent=format(status.preconditions);byId('dossier').textContent=status.dossier}catch(error){byId('health').textContent='● Authentication unavailable';byId('health').className='badge bad';for(const id of ['contested','preconditions','dossier'])byId(id).textContent='Unavailable: '+error.message}}
async function command(label,path,body){if(busy)return;busy=true;document.querySelectorAll('button').forEach(b=>b.disabled=true);try{const result=await api(path,body);log(label,result);if(path==='/api/ask'){byId('answer').textContent=format(result);streamReply('Chat',result)}await refresh()}catch(error){log(label,{error:error.message})}finally{busy=false;document.querySelectorAll('button').forEach(b=>b.disabled=false)}}
byId('ask-mode').addEventListener('change',()=>byId('teaching').hidden=byId('ask-mode').value!=='teach_phrase');
byId('ask-form').addEventListener('submit',event=>{event.preventDefault();const body={mode:byId('ask-mode').value,text:byId('question').value};if(body.mode==='teach_phrase')body.canonical_command=byId('canonical').value;command('ASK','/api/ask',body)});
byId('proposal-form').addEventListener('submit',event=>{event.preventDefault();try{const parsed=JSON.parse(byId('proposal').value);command('PROPOSE','/api/propose',{candidates:Array.isArray(parsed)?parsed:[parsed]})}catch(error){log('Invalid candidate JSON',{error:error.message})}});
byId('cycle').addEventListener('click',()=>command('CYCLE','/api/cycle',{max_exercises:Number(byId('exercises').value)}));byId('refresh').addEventListener('click',refresh);refresh();setInterval(()=>{if(!busy)refresh()},5000);
</script></body></html>'''

# Extend the original deck without changing its existing command controls.
_HTML=_HTML.replace('<h1>Command Deck</h1>','<h1>Interactive Mind</h1><p>Command Deck · Mission Console</p>').replace('<section>','''<section>
<div class="panel"><h2>Mission &amp; Chat Console</h2><p>Describe a local outcome or provide a typed mission. Preview the stages, contracts and risks, then execute and verify.</p>
<form id="mission-form"><label for="mission-text">Mission outcome</label><textarea id="mission-text" required placeholder="Move selected notes into Notes then compose dossier"></textarea>
<label for="mission-root">Existing workspace root</label><input id="mission-root" placeholder="Leave empty for this brain's inbox and reports"><label for="mission-conversation">Conversation</label><input id="mission-conversation" maxlength="128" value="everyday">
<div class="row"><button type="submit">Execute mission</button><button type="button" class="secondary" id="mission-derive">Derive stages</button><button type="button" class="secondary" id="mission-preview">Plan preview</button><button type="button" class="secondary" id="mission-simulate">Simulate risks</button></div></form>
<div id="mission-plan" class="output" aria-live="polite">No mission started.</div>
<label for="mission-id">Stored mission identifier</label><input id="mission-id" maxlength="128" placeholder="Exact mission identifier from the receipt"><label for="mission-resume-answer">Checkpoint answer (optional JSON or text)</label><input id="mission-resume-answer" maxlength="4096" placeholder='{"output":"ALTERNATE.md"} or skip blocked stage'><div class="row"><button type="button" class="secondary" id="mission-resume">Resume checkpoint</button><button type="button" class="secondary" id="mission-undo">Undo mission</button></div>
<label for="mission-correction">Correction for this mission</label><input id="mission-correction" maxlength="4096" placeholder="Exclude notes.txt"><button type="button" class="secondary" id="mission-correct">Apply mission correction</button><label>Checkpoint and verification</label><pre id="mission-checkpoint" class="output" aria-live="polite">No checkpoint yet.</pre>
<div id="inquiry-card" hidden><h3>Answer Pending Inquiry</h3><p id="inquiry-question"></p><pre id="inquiry-predictions" class="output"></pre>
<form id="inquiry-form"><label for="inquiry-answer">Expected output (JSON)</label><input id="inquiry-answer" required placeholder="30"><button>Answer &amp; resume</button></form></div>
<div id="dialogue" class="output console" aria-live="polite"></div></div>
<div class="panel" id="file-drop"><h2>Inbox File Adder</h2><p>Drop or select .md, .txt, .csv, .json or .py files. Each upload is limited to 256 KB.</p>
<label for="upload-path">Inbox folder</label><input id="upload-path" value="docs" placeholder="docs or tables or projects/app">
<label for="upload-file">Choose files</label><input id="upload-file" type="file" multiple accept=".md,.txt,.csv,.json,.py"><button id="upload-button">Add to inbox</button></div>
''',1).replace('<aside>','''<aside><div class="panel"><h2>Live Memory &amp; Schema Explorer</h2>
<label for="memory-tab">Memory type</label><select id="memory-tab"><option>SCHEMA|</option><option>TOOL|</option><option>CONCEPT|</option><option>PHRASE|</option><option>FACT|</option><option>RELATION|</option></select>
<pre id="memory-records" class="output"></pre></div>''',1)
_HTML=_HTML.replace('</body>',r'''<script>
let memoryInventory={};let lastTerminalReply='';let missionPreview=false;
function showMemory(){document.getElementById('memory-records').textContent=JSON.stringify(memoryInventory[document.getElementById('memory-tab').value]||[],null,2)}
function streamReply(label,result){const item=document.createElement('div');const badge=document.createElement('small');const failed=result.success===false||['failed','invalid_request','authentication_failed','rejected'].includes(result.status);const grounded=Boolean(result.authentication||(result.evidence&&result.evidence.length)||result.citations);badge.className=failed?'badge bad':grounded?'badge good':'badge';badge.textContent=failed?'Request failed':result.authentication||(grounded?'Stored evidence':'Local status');const reply=document.createElement('pre');reply.textContent=label+'\n'+JSON.stringify(result,null,2);item.append(badge,reply);document.getElementById('dialogue').prepend(item)}
async function refreshMind(){try{memoryInventory=await api('/api/memory');showMemory();const job=memoryInventory.mission_job||{};if(job.status==='running')lastTerminalReply='';else if(job.status){const key=JSON.stringify(job);if(key!==lastTerminalReply){streamReply('Mission result',job);lastTerminalReply=key}}const pending=memoryInventory.pending_mission||{};if(!missionPreview)document.getElementById('mission-plan').textContent=JSON.stringify(pending,null,2);const stored=job.mission_id||pending.mission_id;if(stored&&!missionPreview)document.getElementById('mission-id').value=stored;document.getElementById('mission-checkpoint').textContent=JSON.stringify({checkpoint:memoryInventory.mission_checkpoint||{},status:pending.status||job.status,verification:job},null,2);const inquiry=memoryInventory.pending_inquiry||{};document.getElementById('inquiry-card').hidden=inquiry.status!=='pending';if(inquiry.status==='pending'){document.getElementById('inquiry-question').textContent='Distinguishing input x*: '+JSON.stringify(inquiry.inquiry.args);document.getElementById('inquiry-predictions').textContent=JSON.stringify(inquiry.inquiry,null,2)}}catch(error){document.getElementById('memory-records').textContent=error.message}}
async function mindCommand(path,body,label){if(busy)return;busy=true;try{streamReply(label,await api(path,body));await refresh();await refreshMind()}catch(error){streamReply(label,{status:'invalid_request',message:error.message})}finally{busy=false}}
async function missionCommand(mode,action='execute'){if(busy)return;busy=true;try{const body={action};if(action==='execute'){const text=document.getElementById('mission-text').value;body.mission=text.trim().startsWith('{')?JSON.parse(text):text;body.mode=mode;body.background=mode==='execute';const root=document.getElementById('mission-root').value.trim();if(root)body.root_dir=root;const conversation=document.getElementById('mission-conversation').value.trim();if(conversation)body.conversation_id=conversation}else{body.mission_id=document.getElementById('mission-id').value.trim();if(!body.mission_id)throw new Error('Enter the exact stored mission identifier');if(action==='correct')body.correction_text=document.getElementById('mission-correction').value;if(action==='resume'){const answer=document.getElementById('mission-resume-answer').value.trim();if(answer)body.answer=/^[{["\d-]/.test(answer)||['true','false','null'].includes(answer)?JSON.parse(answer):answer}}const result=await api('/api/mission',body);missionPreview=action==='execute'&&mode!=='execute';document.getElementById('mission-plan').textContent=JSON.stringify(result,null,2);if(result.mission_id)document.getElementById('mission-id').value=result.mission_id;streamReply('Mission '+(action==='execute'?mode:action),result);await refresh();await refreshMind()}catch(error){streamReply('Mission',{status:'invalid_request',success:false,message:error.message})}finally{busy=false}}
document.getElementById('mission-form').onsubmit=event=>{event.preventDefault();missionCommand('execute')};
document.getElementById('mission-derive').onclick=()=>missionCommand('derive');document.getElementById('mission-preview').onclick=()=>missionCommand('plan');document.getElementById('mission-simulate').onclick=()=>missionCommand('simulate');
document.getElementById('mission-resume').onclick=()=>missionCommand('execute','resume');document.getElementById('mission-correct').onclick=()=>missionCommand('execute','correct');document.getElementById('mission-undo').onclick=()=>missionCommand('execute','undo');
document.getElementById('inquiry-form').onsubmit=event=>{event.preventDefault();try{mindCommand('/api/answer',{answer:JSON.parse(document.getElementById('inquiry-answer').value)},'Inquiry answer')}catch(error){streamReply('Answer',{message:'Enter a valid JSON value'})}};
async function uploadFiles(files){for(const file of files){if(file.size>256000){streamReply('Inbox',{message:'File exceeds 256 KB'});continue}await mindCommand('/api/inbox',{path:document.getElementById('upload-path').value.replace(/\/$/,'')+'/'+file.name,content:await file.text()},'Inbox '+file.name)}}
document.getElementById('upload-button').onclick=()=>uploadFiles(document.getElementById('upload-file').files);
const drop=document.getElementById('file-drop');drop.ondragover=event=>event.preventDefault();drop.ondrop=event=>{event.preventDefault();uploadFiles(event.dataTransfer.files)};
document.getElementById('memory-tab').onchange=showMemory;
refreshMind();setInterval(()=>{if(!busy)refreshMind()},2500);
</script></body>''')

_HTML = _HTML.replace('<title>XAIP · Command Deck</title>', '<title>ProjectX — Sovereign Workspace Intelligence &amp; Native Learning</title>')
_HTML = _HTML.replace('<h1>Interactive Mind</h1>', '<h1>ProjectX</h1><p>Sovereign Workspace Intelligence &amp; Native Learning</p>')
_HTML = _HTML.replace('XAIP / LOCAL COGNITION', 'PROJECTX / NATIVE LOCAL INTELLIGENCE')
_HTML = _HTML.replace('<section>', '''<section><div class="panel"><h2>ProjectX task bar</h2><p>Because X means Anything and Everything.</p>
<form id="projectx-form"><label for="projectx-text">Task</label><input id="projectx-text" required maxlength="4096" placeholder="Move selected notes into Notes; keep backups">
<label for="projectx-conversation">Conversation</label><input id="projectx-conversation" value="everyday" maxlength="128"><label for="projectx-root">Existing workspace root</label><input id="projectx-root" placeholder="Choose the exact local directory">
<div class="row"><button type="submit">Execute task</button><button type="button" class="secondary" id="projectx-plan">Dry-run preview</button><button type="button" class="secondary" id="projectx-undo" hidden>Undo last change</button></div></form>
<label for="projectx-correction">Correction for this task</label><input id="projectx-correction" maxlength="4096" placeholder="Exclude notes.txt, or undo that task"><label><input type="checkbox" id="projectx-remember">Remember this supported preference for the workspace</label><button type="button" class="secondary" id="projectx-correct" hidden>Apply correction</button><h3>Counterfactual Dry-Run Previews</h3><p>Preview predicted file changes and safety checks before executing your task.</p>
<pre id="projectx-result" class="output" aria-live="polite">Choose a task to observe, plan, execute and verify.</pre></div>''', 1)
_HTML = _HTML.replace('</body>', '''<script>
let projectxTransaction=null,projectxLastTask=null;
async function projectxTask(mode){if(busy)return;busy=true;const out=document.getElementById('projectx-result');out.textContent='Submitting selected workspace task…';try{const body={text:document.getElementById('projectx-text').value,mode,background:mode==='execute'};const conversation=document.getElementById('projectx-conversation').value.trim();if(conversation)body.conversation_id=conversation;const root=document.getElementById('projectx-root').value.trim();if(root)body.root_dir=root;let result=await api('/api/projectx',body);while(result.status==='running'){const observed=await api('/api/memory');result=observed.mission_job;out.textContent=JSON.stringify(result.status==='running'?observed.pending_mission:result,null,2);if(result.status==='running')await new Promise(resolve=>setTimeout(resolve,750))}out.textContent=JSON.stringify(result,null,2);projectxTransaction=result.tx_id;projectxLastTask=result.task_id;document.getElementById('projectx-correct').hidden=!projectxLastTask;document.getElementById('projectx-undo').hidden=!projectxTransaction;streamReply('ProjectX',result);await refresh()}catch(error){out.textContent=error.message}finally{busy=false}}
document.getElementById('projectx-form').onsubmit=event=>{event.preventDefault();projectxTask('execute')};
document.getElementById('projectx-plan').onclick=()=>projectxTask('plan');
document.getElementById('projectx-correct').onclick=async()=>{if(busy||!projectxLastTask)return;busy=true;try{const body={task_id:projectxLastTask,correction_text:document.getElementById('projectx-correction').value};if(document.getElementById('projectx-remember').checked)body.scope='workspace';const result=await api('/api/correct',body);document.getElementById('projectx-result').textContent=JSON.stringify(result,null,2);if(result.task_result){projectxLastTask=result.task_result.task_id;projectxTransaction=result.task_result.tx_id}streamReply('Correction',result);await refresh()}catch(error){document.getElementById('projectx-result').textContent=error.message}finally{busy=false}};
document.getElementById('projectx-undo').onclick=async()=>{if(busy||!projectxTransaction)return;busy=true;try{const result=await api('/api/undo',{tx_id:projectxTransaction});document.getElementById('projectx-result').textContent=JSON.stringify(result,null,2);await refresh()}finally{busy=false}};
</script></body>''')

_HTML = _HTML.replace('<aside>', '''<aside><div class="panel"><h2>Standing Goals</h2>
<p>Check selected inbox folders once for new or changed files. Each goal runs only after a safe dry-run preview.</p>
<form id="goal-form"><label for="goal-name">Goal name</label><input id="goal-name" required maxlength="64">
<label for="goal-instruction">Instruction</label><input id="goal-instruction" required maxlength="4096" placeholder="Move note.txt into Notes.">
<label for="goal-target">Selected inbox folder</label><input id="goal-target" required value="inbox/projects/watch_drop">
<div class="row"><button type="submit">Save goal</button><button type="button" class="secondary" id="watch-once">Check once</button></div></form>
<pre id="standing-goals" class="output" aria-live="polite">Loading goal status…</pre></div>''', 1)
_HTML = _HTML.replace('</body>', '''<script>
async function refreshGoals(){try{const result=await api('/api/rule',{action:'list'});document.getElementById('standing-goals').textContent=JSON.stringify(result,null,2)}catch(error){document.getElementById('standing-goals').textContent=error.message}}
document.getElementById('goal-form').onsubmit=async event=>{event.preventDefault();await mindCommand('/api/rule',{action:'add',name:document.getElementById('goal-name').value,instruction:document.getElementById('goal-instruction').value,target_subdir:document.getElementById('goal-target').value,enabled:true},'Standing goal');await refreshGoals()};
document.getElementById('watch-once').onclick=async()=>{await mindCommand('/api/watch',{},'Standing goals check');await refreshGoals()};
refreshGoals();setInterval(()=>{if(!busy)refreshGoals()},5000);
</script></body>''')


_HTML = _HTML.replace('<section>', '''<section><div class="panel" id="companion-panel"><h2>Your project companion</h2>
<p>Because X means Anything and Everything. Teach a meaning, discuss your project, or choose a task.</p>
<form id="companion-form"><label for="companion-text">Conversation</label><input id="companion-text" maxlength="4096" required placeholder="Remember that my project is called Atlas">
<label for="companion-conversation">Conversation name</label><input id="companion-conversation" value="everyday" maxlength="128">
<label for="companion-root">Selected local project</label><input id="companion-root" placeholder="Exact existing project folder">
<label for="companion-mode">Task mode</label><select id="companion-mode"><option value="execute">Execute authorized task</option><option value="plan">Preview</option></select>
<div class="row"><button id="companion-send" type="submit">Send</button><button id="companion-undo" class="secondary" type="button" disabled>Undo last task</button></div></form>
<label for="companion-correction">Correction</label><input id="companion-correction" maxlength="4096" placeholder="Keep the originals"><button id="companion-correct" type="button" class="secondary">Apply correction</button>
<h3>Standing companion</h3><div class="row"><button id="companion-start" type="button">Start</button><button id="companion-status" type="button" class="secondary">Status</button><button id="companion-pause" type="button" class="secondary">Pause</button><button id="companion-resume" type="button" class="secondary">Resume</button><button id="companion-stop" type="button" class="secondary">Stop</button><button id="companion-sleep" type="button" class="secondary">Consolidate lessons</button></div>
<p id="companion-goal">Current goal: none selected</p><p id="companion-question" aria-live="polite"></p>
<h3>Offline voice</h3><div class="row"><button id="companion-voice-status" type="button" class="secondary">Check voice readiness</button><button id="companion-ptt" type="button">Push to talk · 5 seconds</button></div>
<label for="companion-wav-input">Recognize a local WAV</label><input id="companion-wav-input" type="file" accept="audio/wav,.wav"><audio id="companion-reply-audio" controls></audio>
<pre id="companion-result" class="output" aria-live="polite">Ready for your project.</pre><details><summary>Verified results and supporting records</summary><pre id="companion-evidence" class="output"></pre></details></div>''', 1)
_HTML = _HTML.replace('</body>', r'''<script>
let companionLastTask=null,companionLastUndo=null,companionAudioURL=null;
function companionSelection(){const b={conversation_id:byId('companion-conversation').value.trim()||'everyday'};const root=byId('companion-root').value.trim();if(root)b.root_dir=root;return b}
function showCompanion(r){byId('companion-result').textContent=r.response||JSON.stringify(r,null,2);byId('companion-evidence').textContent=JSON.stringify(r,null,2);const d=r.dialogue||r.personal||{};byId('companion-goal').textContent='Current goal: '+(d.current_goal||'none selected');byId('companion-question').textContent=d.pending_question||r.clarification||'';const task=r.task_result||r;if(task.task_id)companionLastTask=task.task_id;if(task.tx_id||task.mission_id)companionLastUndo=task.mission_id||task.tx_id;byId('companion-undo').disabled=!companionLastUndo;if(r.reply_wav_base64){if(companionAudioURL)URL.revokeObjectURL(companionAudioURL);const bytes=Uint8Array.from(atob(r.reply_wav_base64),c=>c.charCodeAt(0));companionAudioURL=URL.createObjectURL(new Blob([bytes],{type:'audio/wav'}));byId('companion-reply-audio').src=companionAudioURL;byId('companion-reply-audio').play().catch(()=>{})}streamReply('ProjectX companion',r)}
async function companionCommand(path,b){if(busy)return;busy=true;byId('companion-result').textContent='Thinking about your project…';try{const r=await api(path,b);showCompanion(r);await refresh();return r}catch(e){showCompanion({status:'invalid_request',success:false,response:e.message})}finally{busy=false}}
byId('companion-form').onsubmit=e=>{e.preventDefault();companionCommand('/api/projectx',{...companionSelection(),text:byId('companion-text').value,mode:byId('companion-mode').value,companion:true})};
for(const action of ['start','status','pause','resume','stop','sleep'])byId('companion-'+action).onclick=()=>companionCommand('/api/companion',{action});
byId('companion-voice-status').onclick=()=>companionCommand('/api/companion',{action:'voice-status'});
byId('companion-ptt').onclick=()=>{if(byId('companion-mode').value==='plan'){showCompanion({response:'Select execute mode for a spoken request.'});return}companionCommand('/api/companion',{...companionSelection(),action:'voice',push_to_talk:true,timeout_seconds:5})};
byId('companion-wav-input').onchange=async()=>{const f=byId('companion-wav-input').files[0];if(!f)return;if(f.size>700000){showCompanion({response:'Choose a WAV smaller than 700 KB.'});return}if(byId('companion-mode').value==='plan'){showCompanion({response:'Select execute mode for a spoken request.'});return}const bytes=new Uint8Array(await f.arrayBuffer());let s='';for(let i=0;i<bytes.length;i+=8192)s+=String.fromCharCode(...bytes.subarray(i,i+8192));await companionCommand('/api/companion',{...companionSelection(),action:'voice',wav_base64:btoa(s)})};
byId('companion-correct').onclick=()=>{if(!companionLastTask){showCompanion({response:'Choose the verified task to correct first.'});return}companionCommand('/api/correct',{task_id:companionLastTask,correction_text:byId('companion-correction').value})};
byId('companion-undo').onclick=()=>companionCommand('/api/undo',{tx_id:companionLastUndo});
</script></body>''')


class _RequestError(ValueError):
    def __init__(self, message, code=400):
        super().__init__(message)
        self.code=code


def _fields(body, allowed):
    if set(body)-set(allowed): raise _RequestError('Unsupported request field')


def _integer(value, minimum, maximum, name):
    if type(value) is not int or not minimum<=value<=maximum:
        raise _RequestError(name+' must be an integer from '+str(minimum)+' to '+str(maximum))
    return value


def _text(value):
    if not isinstance(value,str) or not value.strip() or len(value)>4096:
        raise _RequestError('Text must contain between 1 and 4096 characters')
    return value


def _read_only(agent,text):
    """Resolve taught commands before dispatch; no filesystem instruction route."""
    from xaip.instructions import compile_clause, split_clauses
    from xaip.language.phrases import match
    from xaip.language.interface import parse
    if len(split_clauses(text))!=1: raise _RequestError('Ask accepts a single command')
    learned=match(agent,text)
    if learned and learned.get('status')=='ambiguous_phrase': return learned
    canonical=learned['canonical'] if learned else text
    prepared=compile_clause(canonical,None,False)
    if prepared is not None:
        if prepared[0]!='query_knowledge': raise _RequestError('Use proposal or cycle controls for learning commands')
        result=agent.query_knowledge(*prepared[1])
        return dict(result,phrase_id=learned['id'],canonical=canonical) if learned else result
    intent=parse(canonical)[0]
    if intent in ('goto','assert'): raise _RequestError('Ask only accepts grounded query commands')
    return agent.say(text)


def _prepared_candidates(root,candidates):
    from xaip.cli import _checked_path
    if not isinstance(candidates,list) or not 1<=len(candidates)<=24:
        raise _RequestError('Candidates must be a list of 1 to 24 proposals')
    prepared=copy.deepcopy(candidates)
    for candidate in prepared:
        if not isinstance(candidate,dict): continue  # The airlock records this rejection.
        if candidate.get('kind')=='multifile_patch':
            relative=candidate.get('root_dir')
            if not isinstance(relative,str): raise _RequestError('Patch root must be an inbox project path')
            target=_root(root/relative)
            if not target.is_relative_to(root/'inbox/projects'): raise _RequestError('Patch root escapes inbox projects')
            candidate['root_dir']=str(target)
        if candidate.get('kind')=='relational_sql':
            sources=candidate.get('sources')
            if not isinstance(sources,dict): raise _RequestError('SQL sources must name inbox table paths')
            routed={}
            for name,value in sources.items():
                if not isinstance(value,str): raise _RequestError('Table source must be a path')
                target=_checked_path(root/value,must_exist=True)
                if not target.is_relative_to(root/'inbox/tables'): raise _RequestError('Table source escapes inbox tables')
                routed[name]=str(target)
            candidate['sources']=routed
    return prepared


class BrainHTTPServer(HTTPServer):
    """Serial HTTP owner. ``server_close`` releases the sole listening socket."""
    allow_reuse_address=False

    def __init__(self,root,agent,key,port,uses_local_key):
        self.root,self.agent,self._auth_key=root,agent,key
        self._uses_local_key=uses_local_key
        self.capability=secrets.token_hex(32)
        self.job=None;self.live_plan={};self.job_result={};self.cached_status={};self.cached_memory={}
        super().__init__(('127.0.0.1',port),_Handler)

    def get_request(self):
        connection,address=super().get_request()
        connection.settimeout(3)
        return connection,address

    def server_close(self):
        try:
            if self.job is not None and self.job.is_alive():
                self.job.join(30)
                if self.job.is_alive(): raise RuntimeError('mission worker is still running')
        finally: super().server_close()

    def authenticate(self):
        snapshot=None
        try:
            _root(self.root)
            if self._uses_local_key and not hmac.compare_digest(_key(self.root),self._auth_key):
                raise ValueError('brain key changed')
            context = getattr(self.agent, '_projectx_context', None) or {}
            known = context.get('_checkpoint_metadata')
            # Reuse only bytes previously authenticated or published by this
            # writer. Hash all three files; same-size/mtime tampering still
            # forces full authentication, including dossier/root binding.
            if (context.get('brain_root') == str(self.root) and isinstance(known, dict)
                    and context.get('_checkpoint_hash') == hashlib.sha256((self.root/'brain.json').read_bytes()).hexdigest()
                    and known.get('status_sha256') == hashlib.sha256((self.root/'BRAIN_STATUS.md').read_bytes()).hexdigest()
                    and known.get('inbox_sha256') == hashlib.sha256((self.root/'inbox_state.json').read_bytes()).hexdigest()):
                self.agent.k.store.verify_integrity()
                bind_projectx(self.agent, self.root, self._auth_key,
                              read_only=(self.root.parent / 'recovery' / projectx_brain_id(self.agent, self._auth_key)).exists())
                return copy.deepcopy(known)
            snapshot=capture_agent(self.agent)
            metadata=_resume(self.agent,self.root,self._auth_key)
            bind_projectx(self.agent, self.root, self._auth_key, read_only=(self.root.parent / 'recovery' / projectx_brain_id(self.agent, self._auth_key)).exists())
            state=json.loads((self.root/'inbox_state.json').read_text(encoding='utf-8'))
            if (set(state)!={'cycle','processed'} or type(state['cycle']) is not int or state['cycle']<0
                    or not isinstance(state['processed'],dict) or metadata.get('cycle')!=state['cycle']):
                raise ValueError('brain cycle metadata mismatch')
            return metadata
        except BaseException:
            if snapshot is not None: restore_agent(self.agent,snapshot)
            raise

    def status(self,metadata):
        evidence=self.agent.workflow_evidence()
        from xaip import __version__
        health = self.agent.perceive_system_health(self.root / 'inbox')
        return {'schema':'xaip-brain-status-v1','success':True,'status':'ok','cycle':metadata['cycle'],
            'version': __version__, 'accelerator': health['accelerator'], 'system_health': health,
            'authentication':{'checkpoint':True,'dossier':True,'workspace_binding':True,'algorithm':'HMAC-SHA256'},
            'checkpoint':{'sha256':Kernel.read_checkpoint(self.root/'brain.json',auth_key=self._auth_key)['sha256'],
                          'state_hash':self.agent.k.state_hash()},
            'memory_counts':{name:len(self.agent.k.store.keys(namespace,prefix)) for name,(namespace,prefix) in _COUNTS.items()},
            'contested':evidence['contested'],'preconditions':evidence['preconditions'],
            'postconditions':evidence.get('postconditions',[]),
            'system1':self.agent.k.store.get('working','SYSTEM1|statistics') or {},
            'pending_inquiry':self.agent.k.store.get('working','PENDING_INQUIRY') or {},
            'pending_mission':self.agent.k.store.get('working','PENDING_MISSION') or {},
            'mission_checkpoint':self.agent.k.store.get('working','PENDING_MISSION_CHECKPOINT') or {},
            'standing_goals': self.goal_status(),
            'dossier':(self.root/'BRAIN_STATUS.md').read_text(encoding='utf-8'),'runtime_dependencies':[]}

    def persist(self,cycle):
        if getattr(self.agent, '_projectx_context', None):
            persist_projectx(self.agent)
            return
        atomic_bytes(self.root/'BRAIN_STATUS.md',_dossier(self.agent,self.root,cycle,self._auth_key))
        self.agent.checkpoint(self.root/'brain.json',auth_key=self._auth_key,extra={
            'brain_root':str(self.root),'cycle':cycle,
            'status_sha256':hashlib.sha256((self.root/'BRAIN_STATUS.md').read_bytes()).hexdigest(),
            'inbox_sha256':hashlib.sha256((self.root/'inbox_state.json').read_bytes()).hexdigest()})
        _zone(self.root)

    def memory(self):
        evidence=self.agent.workflow_evidence()
        result={prefix:[dict(record=self.agent.k.store.get(ns,key),sha256=hashlib.sha256(
            json.dumps(self.agent.k.store.get(ns,key),sort_keys=True,separators=(',',':')).encode()).hexdigest())
            for key in self.agent.k.store.keys(ns,prefix)] for ns,prefix in _COUNTS.values()}
        result.update(status='ok',contested=evidence['contested'],preconditions=evidence['preconditions'],
            standing_goals=self.goal_status(),
            output_contracts=evidence.get('postconditions',[]),pending_mission=self.agent.k.store.get('working','PENDING_MISSION') or {},
            pending_inquiry=self.agent.k.store.get('working','PENDING_INQUIRY') or {})
        return result

    def preferences(self, body=None):
        """Authenticated owner preference CRUD for the local Command Deck."""
        body = body or {}
        _fields(body, ('action', 'scope', 'rule_text', 'preference_id', 'active'))
        action = body.get('action', 'list')
        if action == 'list':
            return {'status': 'ok', 'success': True,
                    'preferences': self.agent.list_preferences(body.get('scope'), auth_key=self._auth_key)}
        if action == 'set':
            if not isinstance(body.get('scope'), str) or not isinstance(body.get('rule_text'), str):
                raise _RequestError('scope and rule_text are required')
            active = body.get('active', True)
            if type(active) is not bool: raise _RequestError('active must be Boolean')
            return {'status': 'saved', 'success': True,
                    'preference': self.agent.set_preference(body['scope'], body['rule_text'],
                                                            auth_key=self._auth_key, active=active)}
        if action == 'remove':
            if not isinstance(body.get('preference_id'), str): raise _RequestError('preference_id is required')
            return dict(self.agent.remove_preference(body['preference_id'], auth_key=self._auth_key),
                        status='removed', success=True)
        raise _RequestError('action must be list, set or remove')

    def goal_status(self):
        goals = self.agent.list_standing_goals()
        return {'goals': goals, 'cards': [card for goal in goals
                if (card := self.agent.k.store.get('working', 'WATCH_CARD|' + goal['name']))],
                'last_receipts': [receipt for goal in goals
                if (cursor := self.agent.k.store.get('working', 'WATCH_CURSOR|' + goal['name']))
                and (receipt := self.agent.k.store.get('working', cursor.get('receipt_key', '')))]}

    def standing_goals(self, body, route):
        if route == '/api/watch':
            _fields(body, ())
            return self.agent.run_watch_cycle(self.root)
        action = body.get('action', 'list')
        if action == 'list':
            _fields(body, ('action',))
            return dict(self.goal_status(), status='ok', success=True)
        if action != 'add': raise _RequestError('action must be add or list')
        _fields(body, ('action', 'name', 'instruction', 'target_subdir', 'enabled'))
        for field in ('name', 'instruction', 'target_subdir'):
            if not isinstance(body.get(field), str): raise _RequestError(field + ' must be text')
        enabled = body.get('enabled', True)
        if type(enabled) is not bool: raise _RequestError('enabled must be Boolean')
        goal = self.agent.add_standing_goal(body['name'], body['instruction'],
            target_subdir=body['target_subdir'], enabled=enabled)
        return {'status': 'saved', 'success': True, 'goal': goal}

    def mutate(self,operation,cycle):
        zone=_zone(self.root);saved=zone.snapshot_zone();snapshot=capture_agent(self.agent)
        try:
            result=operation();self.persist(cycle);return result
        except BaseException:
            try: zone.restore_zone(saved)
            finally: restore_agent(self.agent,snapshot)
            raise

    def start_job(self,operation,cycle):
        self.cached_status=self.status({'cycle':cycle});self.cached_memory=self.memory();self.job_result={};self.live_plan={}
        def work():
            try: self.job_result=self.mutate(operation,cycle)
            except Exception as error: self.job_result={'status':'failed','message':str(error),'rolled_back':True}
        self.job=threading.Thread(target=work,name='xaip-mission-worker')
        self.job.start()
        return {'status':'running','success':True,'message':'Mission started; poll memory for stage progress'}

    def progress(self,pending):
        self.live_plan=copy.deepcopy(pending)

    def live_read(self,route):
        # Validate durable disk without restoring over a running transaction.
        from xaip.cognition.brain_workspace import verify_dossier
        metadata=Kernel.read_checkpoint(self.root/'brain.json',auth_key=self._auth_key)['extra']
        if self._uses_local_key and not hmac.compare_digest(_key(self.root),self._auth_key): raise ValueError('brain key changed')
        if metadata.get('brain_root')!=str(self.root) or not verify_dossier(self.root/'BRAIN_STATUS.md',self._auth_key): raise ValueError('invalid durable brain')
        for field,name in [('status_sha256','BRAIN_STATUS.md'),('inbox_sha256','inbox_state.json')]:
            if metadata.get(field)!=hashlib.sha256((self.root/name).read_bytes()).hexdigest(): raise ValueError('invalid durable brain binding')
        result=copy.deepcopy(self.cached_status if route=='/api/status' else self.cached_memory)
        if route == '/api/status':
            health = self.agent.perceive_system_health(self.root / 'inbox')
            result.update(system_health=health, accelerator=health['accelerator'])
        result['pending_mission']=copy.deepcopy(self.live_plan);result['mission_job']=dict(self.job_result or {'status':'running'})
        return result

    def inbox(self,body,cycle):
        from xaip.planning.mission_planner import relative_path
        _fields(body,('path','content'))
        content=body.get('content')
        if not isinstance(content,str): raise _RequestError('Inbox content must be UTF-8 text')
        data=content.encode('utf-8')
        if len(data)>256000: raise _RequestError('Inbox file exceeds 256000 bytes',413)
        target=relative_path(self.root/'inbox',body.get('path'))
        if target.suffix.lower() not in {'.md','.txt','.csv','.json','.py'} or any(p.startswith('.') for p in target.relative_to(self.root/'inbox').parts):
            raise _RequestError('Unsupported inbox filename or extension')
        if target.exists(): raise _RequestError('Inbox file already exists',409)
        def upload():
            target.parent.mkdir(parents=True,exist_ok=True);atomic_bytes(target,data)
            receipt={'status':'uploaded','path':target.relative_to(self.root).as_posix(),'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
            self.agent.k.store.write('WORKSPACE','working','INBOX|latest',receipt,'browser_inbox_uploaded',['file:'+receipt['path']+'#sha256:'+receipt['sha256']])
            return receipt
        return self.mutate(upload,cycle)

    def mission(self,body,cycle):
        from xaip.planning.mission_planner import relative_path
        from xaip.cli import _checked_path
        action = body.get('action', 'execute')
        allowed = {'execute': ('action', 'mission', 'mode', 'root_dir', 'conversation_id', 'background', 'adaptive'),
                   'resume': ('action', 'mission_id', 'answer', 'root_dir', 'background'),
                   'correct': ('action', 'mission_id', 'correction_text', 'scope'),
                   'undo': ('action', 'mission_id')}
        if action not in allowed: raise _RequestError('action must be execute, resume, correct or undo')
        _fields(body, allowed[action])
        mode = body.get('mode', 'execute')
        if mode not in ('execute', 'derive', 'plan', 'simulate'):
            raise _RequestError('mode must be execute, derive, plan or simulate')
        background = body.get('background', False)
        if type(background) is not bool: raise _RequestError('background must be Boolean')
        if background and mode != 'execute': raise _RequestError('read-only previews cannot run in the background')
        adaptive = body.get('adaptive', True)
        if type(adaptive) is not bool: raise _RequestError('adaptive must be Boolean')
        for field in ('root_dir', 'conversation_id', 'mission_id', 'scope'):
            if field in body and not isinstance(body[field], str) and not (field in ('conversation_id', 'scope') and body[field] is None):
                raise _RequestError(field + ' must be text')
        root = self.root if 'root_dir' not in body else _checked_path(body['root_dir'],
            writing=mode == 'execute', directory=True, must_exist=True)
        if action != 'execute':
            pending = self.agent.k.store.get('working', 'PENDING_MISSION') or {}
            mission_id = body.get('mission_id')
            if mission_id is not None:
                _text(mission_id)
                if not self.agent.k.store.get('working', 'MISSION|' + mission_id) and pending.get('mission_id') != mission_id:
                    raise _RequestError('No stored mission matches mission_id')
            elif action == 'resume' and not pending:
                raise _RequestError('No mission is pending')
        if action == 'execute':
            if 'mission' not in body: raise _RequestError('mission is required')
            # Derivation binds all clauses before any mutation; a refused request
            # must never enter the transaction/persistence wrappers.
            derived = self.agent.derive_mission(body['mission'], root_dir=root,
                                               conversation_id=body.get('conversation_id'))
            if not derived.get('success'): return derived
            for stage in derived['spec']['stages']:
                sources = stage.get('sources', [])
                for path in sources.values() if isinstance(sources, dict) else sources:
                    target = relative_path(root, path, exists=True)
                    if root == self.root and not target.is_relative_to(self.root / 'inbox'):
                        raise _RequestError('Mission inputs must be in inbox')
                if stage['type'] == 'repair_code':
                    target = relative_path(root, stage['directory'], exists=True, directory=True)
                    if root == self.root and not target.is_relative_to(self.root / 'inbox'):
                        raise _RequestError('Mission repairs must be in inbox')
                if root == self.root and stage['type'] == 'compose_dossier' and stage['output'] != 'MISSION_REPORT.md' and not stage['output'].startswith('reports/'):
                    raise _RequestError('Mission reports must use MISSION_REPORT.md or reports/')
            if mode != 'execute':
                snapshot = capture_agent(self.agent)
                try:
                    open_projectx_brain(self.root, read_only=True, auth_key=self._auth_key, agent=self.agent)
                    return self.agent.pursue_mission(body['mission'], root_dir=root, mode=mode,
                        conversation_id=body.get('conversation_id'), auth_key=self._auth_key)
                finally: restore_agent(self.agent, snapshot)
            operation = lambda: self.agent.pursue_mission(body['mission'], root_dir=root,
                conversation_id=body.get('conversation_id'), adaptive=adaptive,
                auth_key=self._auth_key, progress_callback=self.progress if background else None)
        elif action == 'resume':
            if 'mission_id' in body: _text(body['mission_id'])
            operation = lambda: self.agent.resume_mission(body.get('answer'), mission_id=body.get('mission_id'),
                root_dir=root if 'root_dir' in body else None, auth_key=self._auth_key,
                progress_callback=self.progress if background else None)
        else:
            mission_id = _text(body.get('mission_id'))
            if action == 'correct':
                correction = _text(body.get('correction_text'))
                operation = lambda: self.agent.correct_mission(mission_id, correction, scope=body.get('scope'))
            else: operation = lambda: self.agent.undo_mission(mission_id)
        return self.start_job(operation, cycle) if background else self.mutate(operation, cycle)

    def answer(self,body,cycle):
        _fields(body,('answer','mission_id'))
        if 'answer' not in body: raise _RequestError('Answer is required')
        if 'mission_id' in body: _text(body['mission_id'])
        def resolve():
            pending=self.agent.k.store.get('working','PENDING_MISSION') or {}
            if pending.get('status')=='pending_inquiry':
                return self.agent.resume_mission(body['answer'],mission_id=body.get('mission_id'),auth_key=self._auth_key)
            if 'mission_id' in body: raise _RequestError('No mission inquiry is pending')
            return self.agent.resolve_inquiry(body['answer'])
        return self.mutate(resolve,cycle)

    def propose(self,body,cycle):
        _fields(body,('candidates','max_candidates','max_steps'))
        candidates=_prepared_candidates(self.root,body.get('candidates'))
        limit=_integer(body.get('max_candidates',24),1,24,'max_candidates')
        steps=_integer(body.get('max_steps',100000),1,100000,'max_steps')
        zone=_zone(self.root);saved=zone.snapshot_zone();snapshot=capture_agent(self.agent)
        try:
            result=self.agent.propose_batch(candidates,max_candidates=limit,max_steps=steps)
            self.persist(cycle)
            return result
        except BaseException:
            try: zone.restore_zone(saved)
            finally: restore_agent(self.agent,snapshot)
            raise

    def ask(self,body,cycle):
        _fields(body,('text','mode','canonical_command','limit'))
        text=_text(body.get('text'));mode=body.get('mode','say')
        if mode=='teach_phrase':
            if 'limit' in body: raise _RequestError('Phrase teaching does not take a query limit')
            canonical=_text(body.get('canonical_command'))
            return self.propose({'candidates':[{'kind':'phrase','utterance':text,'canonical_command':canonical}]},cycle)
        if 'canonical_command' in body: raise _RequestError('Canonical command requires phrase teaching mode')
        snapshot=capture_agent(self.agent)
        try:
            if mode=='query_knowledge':
                return self.agent.query_knowledge(text,limit=_integer(body.get('limit',5),1,50,'limit'))
            if mode=='say':
                if 'limit' in body: raise _RequestError('Query limit requires query_knowledge mode')
                return _read_only(self.agent,text)
            raise _RequestError('Mode must be say, query_knowledge, or teach_phrase')
        finally: restore_agent(self.agent,snapshot)

    def projectx(self, body, route):
        allowed = {'/api/projectx': ('text', 'root_dir', 'mode', 'conversation_id', 'limits', 'constraints', 'max_memory_bytes', 'background', 'companion', 'request_id', 'lesson', 'source', 'statement', 'style', 'goal_id'),
                   '/api/restructure': ('root_dir', 'mode', 'repair_python', 'remove_junk', 'deduplicate', 'limits', 'constraints', 'max_memory_bytes', 'background'),
                   '/api/undo': ('tx_id', 'correction', 'reason'), '/api/correct': ('task_id', 'correction_text', 'scope', 'mode'),
                   '/api/resolve': ('subject', 'winning_value', 'authority', 'reason')}
        _fields(body, allowed[route])
        for field in ('root_dir', 'reason', 'authority', 'conversation_id', 'scope'):
            if field in body and not isinstance(body[field], str) and not (field in ('conversation_id', 'scope') and body[field] is None):
                raise _RequestError(field + ' must be text')
        for field in ('limits', 'constraints'):
            if field in body and not isinstance(body[field], dict): raise _RequestError(field + ' must be an object')
        if 'limits' in body:
            _fields(body['limits'], ('max_bytes', 'max_files', 'max_recovery_bytes'))
            for field, value in body['limits'].items():
                if type(value) is not int or value < 1: raise _RequestError(field + ' must be a positive integer')
        if 'max_memory_bytes' in body:
            _integer(body['max_memory_bytes'], 1, 256 * 1024 * 1024, 'max_memory_bytes')
        for field in ('repair_python', 'remove_junk', 'deduplicate', 'correction', 'companion'):
            if field in body and type(body[field]) is not bool: raise _RequestError(field + ' must be Boolean')
        if route == '/api/projectx': _text(body.get('text'))
        if route == '/api/correct':
            _text(body.get('task_id')); _text(body.get('correction_text'))
        if route == '/api/restructure' and not isinstance(body.get('root_dir'), str): raise _RequestError('root_dir is required')
        if route == '/api/undo': _text(body.get('tx_id'))
        if route == '/api/resolve':
            _text(body.get('subject'))
            if 'winning_value' not in body: raise _RequestError('winning_value is required')
        mode = body.get('mode', 'execute')
        if mode not in ('execute', 'plan'): raise _RequestError('mode must be execute or plan')
        background = body.get('background', False)
        if type(background) is not bool: raise _RequestError('background must be Boolean')
        open_projectx_brain(self.root, read_only=mode == 'plan', auth_key=self._auth_key, agent=self.agent)
        if background:
            self.cached_status = self.status({'cycle': json.loads((self.root / 'inbox_state.json').read_text())['cycle']})
            self.cached_memory = self.memory(); self.live_plan = {}; self.job_result = {}
            prepared = dict(body, background=False)
            def work():
                try: self.job_result = self.projectx(prepared, route)
                except Exception as error: self.job_result = {'status': 'failed', 'success': False, 'message': str(error), 'recovery_required': True}
            self.job = threading.Thread(target=work, name='projectx-task-worker'); self.job.start()
            return {'status': 'running', 'success': True, 'message': 'Task started; memory exposes observed progress and its final receipt'}
        if route == '/api/projectx':
            if 'root_dir' in body and not isinstance(body['root_dir'], str): raise _RequestError('root_dir must be text')
            result = self.agent.projectx(_text(body.get('text')), root_dir=body.get('root_dir'), mode=mode,
                                      conversation_id=body.get('conversation_id'),
                                      companion=body.get('companion', False),
                                      progress_callback=self.progress,
                                      **{key: body[key] for key in ('limits', 'constraints', 'max_memory_bytes', 'request_id', 'lesson', 'source', 'statement', 'style', 'goal_id') if key in body})
            return dict(result, standing_goals=self.goal_status())
        if route == '/api/restructure':
            if not isinstance(body.get('root_dir'), str): raise _RequestError('root_dir is required')
            for key in ('repair_python', 'remove_junk', 'deduplicate'):
                if key in body and type(body[key]) is not bool: raise _RequestError(key + ' must be Boolean')
            return self.agent.restructure_directory(body['root_dir'], mode=mode,
                progress_callback=self.progress,
                **{key: body[key] for key in ('repair_python', 'remove_junk', 'deduplicate', 'limits', 'constraints', 'max_memory_bytes') if key in body})
        if route == '/api/undo': return self.agent.undo(_text(body.get('tx_id')), correction=body.get('correction', False), reason=body.get('reason', ''))
        if route == '/api/correct':
            return (self.agent.projectx('correct task: ' + body['task_id'] + ' => ' + body['correction_text'], mode='plan')
                    if mode == 'plan' else self.agent.correct_task(body['task_id'], body['correction_text'], scope=body.get('scope')))
        if 'winning_value' not in body: raise _RequestError('winning_value is required')
        return self.agent.resolve_contradiction(_text(body.get('subject')), body['winning_value'], body.get('authority'), body.get('reason', ''))

    def companion(self, body):
        from xaip import computer_tools
        action = body.get('action', 'status')
        if action == 'migrate-recovery':
            _fields(body, ('action',))
            from xaip.cognition.brain_workspace import migrate_projectx_recovery
            return migrate_projectx_recovery(self.root, auth_key=self._auth_key)
        if action in ('start', 'status', 'pause', 'resume', 'stop', 'step'):
            _fields(body, ('action', 'event_id'))
            open_projectx_brain(self.root, read_only=action == 'status', auth_key=self._auth_key, agent=self.agent)
            result = self.agent.companion(action, **({'event_id': body['event_id']} if 'event_id' in body else {}))
            from xaip.cognition.companion import companion_state
            return dict(result, personal=companion_state(self.agent))
        if action == 'sleep':
            _fields(body, ('action',))
            open_projectx_brain(self.root, auth_key=self._auth_key, agent=self.agent)
            return self.agent.companion_consolidate()
        if action == 'voice-status':
            _fields(body, ('action',)); return computer_tools.speech_status()
        if action != 'voice': raise _RequestError('unknown companion action')
        _fields(body, ('action', 'wav_base64', 'push_to_talk', 'timeout_seconds', 'root_dir', 'conversation_id'))
        import base64
        if type(body.get('push_to_talk', False)) is not bool: raise _RequestError('push_to_talk must be Boolean')
        if body.get('wav_base64') and body.get('push_to_talk'): raise _RequestError('select one audio input')
        for name in ('root_dir', 'conversation_id'):
            if name in body and not isinstance(body[name], str): raise _RequestError(name + ' must be text')
        duration = body.get('timeout_seconds', 5)
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0 < duration <= 30:
            raise _RequestError('timeout_seconds must be finite within 0..30')
        incoming = self.root / '.companion-voice-input.wav' if 'wav_base64' in body else None
        output = self.root / '.companion-voice-reply.wav'
        if output.exists(): raise _RequestError('pending spoken output requires owner review')
        if incoming is not None and incoming.exists(): raise _RequestError('pending audio input requires owner review')
        raw = None
        if incoming is not None:
            if not isinstance(body['wav_base64'], str): raise _RequestError('wav_base64 must be text')
            raw = base64.b64decode(body['wav_base64'], validate=True)
            if len(raw) > 700000: raise _RequestError('WAV exceeds 700KB')
        if incoming is None and not body.get('push_to_talk'): raise _RequestError('select WAV input or explicit push-to-talk')
        from xaip.cognition.brain_workspace import check_brain_capacity
        reserve = {output.name: 960044}
        if incoming is not None: reserve[incoming.name] = raw
        check_brain_capacity(self.root, reserve, temporary_files=1)
        created_input = False; spoken = None
        with computer_tools.brain_writer_lock(self.root):
            if output.exists() or incoming is not None and incoming.exists(): raise _RequestError('audio input/output changed before recognition')
            try:
                if incoming is not None:
                    atomic_bytes(incoming, raw); created_input = True
                from xaip.cognition.companion import active_speech_phrases
                recognition = computer_tools.speech_recognize(incoming, timeout_seconds=duration,
                    push_to_talk=body.get('push_to_talk', False), root_dir=body.get('root_dir'),
                    active_phrases=active_speech_phrases(self.agent))
                confidence = recognition.get('confidence')
                if recognition.get('status') != 'recognized' or type(confidence) not in (int, float) or not math.isfinite(confidence) or confidence < 0.8:
                    return {'status': 'clarification_required', 'success': False, 'verified_success': False,
                            'response': 'Please repeat or type the request so I can check its meaning.', 'recognition': recognition}
                open_projectx_brain(self.root, auth_key=self._auth_key, agent=self.agent)
                result = self.agent.projectx(recognition['text'], companion=True, root_dir=body.get('root_dir'),
                                            conversation_id=body.get('conversation_id'))
                try:
                    spoken = computer_tools.speech_synthesize(result['response'], output)
                    return dict(result, recognition=recognition, speech=spoken,
                                voice_success=spoken.get('status') == 'synthesized',
                                reply_wav_base64=base64.b64encode(output.read_bytes()).decode('ascii') if spoken.get('status') == 'synthesized' else None)
                except Exception as error:
                    return dict(result, recognition=recognition, voice_success=False,
                                speech={'status': 'failed', 'message': str(error)},
                                voice_message='The verified task receipt is retained; spoken output failed.')
            finally:
                if output.exists() and spoken and spoken.get('sha256') == hashlib.sha256(output.read_bytes()).hexdigest(): output.unlink()
                if created_input and incoming is not None and incoming.exists() and hashlib.sha256(incoming.read_bytes()).hexdigest() == hashlib.sha256(raw).hexdigest(): incoming.unlink()



def _pairs(pairs):
    result={}
    for key,value in pairs:
        if key in result: raise _RequestError('Duplicate JSON field')
        result[key]=value
    return result


def _json_bound(value):
    pending=[(value,0)];count=0
    while pending:
        item,depth=pending.pop();count+=1
        if count>8192 or depth>24: raise _RequestError('JSON structure exceeds bounds')
        if isinstance(item,dict): pending.extend((v,depth+1) for v in item.values())
        elif isinstance(item,list): pending.extend((v,depth+1) for v in item)
        elif isinstance(item,float) and not math.isfinite(item): raise _RequestError('Nonfinite JSON numbers are unsupported')


class _Handler(BaseHTTPRequestHandler):
    server_version='XAIPCommandDeck'
    sys_version=''

    def log_message(self,*args):
        pass  # Commands, request headers and private values never enter logs.

    def _send(self,code,value,html=False):
        data=value.encode('utf-8') if html else json.dumps(value,sort_keys=True,ensure_ascii=True,allow_nan=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type','text/html; charset=utf-8' if html else 'application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; media-src blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.send_header('Connection','close')
        self.end_headers();self.wfile.write(data);self.wfile.flush();self.close_connection=True
        self._discard_before_close()

    def _discard_before_close(self):
        """Deliver rejection before bounded raw discard, without parsing a body.

        Closing with an unread POST racing the response can abort loopback TCP on
        Windows. A half-close preserves response ordering; the byte cap and one
        total deadline keep a rejected or trickling peer from owning the server.
        """
        if getattr(self, '_request_body_consumed', False): return
        lengths = self.headers.get_all('Content-Length', [])
        transfer = self.headers.get_all('Transfer-Encoding', [])
        if self.command in ('GET', 'HEAD') and not lengths and not transfer: return
        remaining = _CLOSE_DRAIN_BYTES
        if (not transfer and len(lengths) == 1 and lengths[0].isascii()
                and lengths[0].isdigit() and len(lengths[0]) <= len(str(_CLOSE_DRAIN_BYTES))):
            remaining = min(remaining, int(lengths[0]))
        if not remaining: return
        timeout = self.connection.gettimeout()
        try:
            self.connection.shutdown(socket.SHUT_WR)
            deadline = time.perf_counter() + _CLOSE_DRAIN_SECONDS
            while remaining:
                left = deadline - time.perf_counter()
                if left <= 0: break
                self.connection.settimeout(left)
                data = self.rfile.read1(min(65536, remaining))
                if not data: break
                remaining -= len(data)
        except OSError:
            pass  # Rejection is already written; a peer may stop or close early.
        finally:
            self.connection.settimeout(timeout)

    def _authority(self,api):
        port=self.server.server_address[1]
        hosts=self.headers.get_all('Host',[])
        origins=self.headers.get_all('Origin',[])
        valid={'127.0.0.1:'+str(port),'localhost:'+str(port)}
        if port==80: valid.update(('127.0.0.1','localhost'))
        if len(hosts)!=1 or hosts[0] not in valid: raise _RequestError('Local Host is required',403)
        if origins and (len(origins)!=1 or origins[0]!='http://'+hosts[0]):
            raise _RequestError('Local same-origin requests are required',403)
        if self.headers.get('Sec-Fetch-Site') in ('cross-site','same-site'):
            raise _RequestError('Cross-site requests are refused',403)
        tokens=self.headers.get_all('X-XAIP-Token',[])
        if api and (len(tokens)!=1 or not tokens[0].isascii() or not hmac.compare_digest(tokens[0],self.server.capability)):
            raise _RequestError('Session capability is required',403)

    def _body(self):
        if self.headers.get_all('Transfer-Encoding'): raise _RequestError('Transfer encoding is unsupported')
        types=self.headers.get_all('Content-Type',[])
        if len(types)!=1 or types[0].split(';',1)[0].strip().lower()!='application/json':
            raise _RequestError('Content-Type must be application/json',415)
        lengths=self.headers.get_all('Content-Length',[])
        if len(lengths)!=1 or not lengths[0].isascii() or not lengths[0].isdigit():
            raise _RequestError('A single Content-Length is required')
        length=int(lengths[0])
        if length>MAX_JSON_BYTES: raise _RequestError('JSON body exceeds byte bound',413)
        data=self.rfile.read(length)
        self._request_body_consumed=True
        if len(data)!=length: raise _RequestError('Incomplete JSON body')
        def nonfinite(value): raise _RequestError('Nonfinite JSON numbers are unsupported')
        try: body=json.loads(data.decode('utf-8'),object_pairs_hook=_pairs,parse_constant=nonfinite)
        except (ValueError,UnicodeError,RecursionError) as exc: raise _RequestError('Malformed JSON object') from exc
        if not isinstance(body,dict): raise _RequestError('Request body must be a JSON object')
        _json_bound(body)
        return body

    def _dispatch(self,method):
        try:
            self._authority(self.path!='/')
            if method=='GET' and self.path=='/':
                self._send(200,_HTML.replace('__CAPABILITY__',self.server.capability),html=True);return
            if self.path not in ('/api/status','/api/ask','/api/propose','/api/cycle','/api/memory','/api/preferences','/api/inbox','/api/mission','/api/answer','/api/projectx','/api/restructure','/api/undo','/api/resolve','/api/correct','/api/watch','/api/rule','/api/companion'):
                self._send(404,{'status':'not_found','message':'Unknown Command Deck route'});return
            if self.path != '/api/preferences' and (method == 'GET') != (self.path in ('/api/status','/api/memory')):
                self._send(405,{'status':'method_not_allowed','message':'Unsupported method for this route'});return
            if self.server.job is not None and self.server.job.is_alive():
                if method=='GET':
                    try: self._send(200,self.server.live_read(self.path))
                    except (ValueError,OSError,CheckpointError): self._send(409,{'status':'authentication_failed','message':'Durable brain authentication failed'})
                else: self._send(409,{'status':'mission_busy','message':'A mission owns the disk and memory transaction'})
                return
            try: metadata=self.server.authenticate()
            except (ValueError,OSError,RuntimeError,TypeError,KeyError,CheckpointError) as exc:
                self._send(409,{'status':'authentication_failed','message':'Brain checkpoint or signed dossier failed validation'});return
            body={} if method=='GET' else self._body()
            if self.path=='/api/status': result=self.server.status(metadata)
            elif self.path=='/api/companion': result=self.server.companion(body)
            elif self.path=='/api/preferences': result=self.server.preferences(body)
            elif self.path in ('/api/watch', '/api/rule'): result=self.server.standing_goals(body,self.path)
            elif self.path in ('/api/projectx','/api/restructure','/api/undo','/api/resolve','/api/correct'): result=self.server.projectx(body,self.path)
            elif self.path=='/api/memory': result=dict(self.server.memory(),mission_job=self.server.job_result)
            elif self.path=='/api/inbox': result=self.server.inbox(body,metadata['cycle'])
            elif self.path=='/api/mission': result=self.server.mission(body,metadata['cycle'])
            elif self.path=='/api/answer': result=self.server.answer(body,metadata['cycle'])
            elif self.path=='/api/ask': result=self.server.ask(body,metadata['cycle'])
            elif self.path=='/api/propose': result=self.server.propose(body,metadata['cycle'])
            else:
                _fields(body,('max_exercises','max_candidates'))
                result=run_brain_cycle(self.server.agent,self.server.root,auth_key=self.server._auth_key,
                    max_exercises=_integer(body.get('max_exercises',2),0,4,'max_exercises'),
                    max_candidates=_integer(body.get('max_candidates',128),1,256,'max_candidates'),use_local_proposer=True)
            self._send(200,result)
        except _RequestError as exc: self._send(exc.code,{'status':'invalid_request','message':str(exc)})
        except (ValueError,TypeError,PermissionError,FileNotFoundError):
            self._send(400,{'status':'invalid_request','message':'Request did not satisfy the bounded brain contract'})
        except (BrokenPipeError,ConnectionResetError,socket.timeout):
            self.close_connection=True
        except Exception:
            self._send(500,{'status':'operation_failed','message':'Operation failed; review the retained task and recovery evidence before retrying'})

    def do_GET(self): self._dispatch('GET')
    def do_POST(self): self._dispatch('POST')


def create_brain_server(path,port=8765, *, auth_key=None,host='127.0.0.1',agent=None):
    """Validate the workspace, then bind canonical IPv4 loopback only.

    ``port=0`` selects an ephemeral port. The caller owns serving and closure.
    The ephemeral browser capability is available as ``server.capability``.
    """
    from xaip import XAIP
    if host!='127.0.0.1': raise ValueError('brain server only binds 127.0.0.1')
    _integer(port,0,65535,'port')
    root=_root(path);key=_key(root,auth_key)
    owned_agent=XAIP(32) if agent is None else agent
    if owned_agent._ep is not None or owned_agent._state in ('stepped','acted'):
        raise RuntimeError('brain server cannot take over an episode')
    snapshot=capture_agent(owned_agent)
    try:
        _resume(owned_agent,root,key)
        server=BrainHTTPServer(root,owned_agent,key,port,auth_key is None)
        try: server.authenticate()
        except BaseException:
            server.server_close();raise
        return server
    except BaseException:
        restore_agent(owned_agent,snapshot);raise


def serve_brain(path,port=8765, *, auth_key=None,host='127.0.0.1',agent=None):
    """Serve until interrupted, closing the socket even when serving fails."""
    server=create_brain_server(path,port,auth_key=auth_key,host=host,agent=agent)
    try:
        server.serve_forever(poll_interval=0.1)
    finally: server.server_close()


def _disk_bytes(root):
    _zone(root)
    return {p.relative_to(root).as_posix():p.read_bytes() for p in root.rglob('*') if p.is_file()}


def self_test(path=None, *, auth_key=None):
    """Exercise actual HTTP in an authenticated temporary brain and close it.

    A supplied live brain is authenticated and fully restored for validation.
    Synthetic HTTP checks use a fresh temporary brain, so the owner's phrase
    capacity, learned templates and learning settings do not affect fixtures.
    Its inbox and history stay unchanged. The receipt contains no secrets.
    """
    from xaip import XAIP
    agent=XAIP(32);source=None;before=None
    if path is not None:
        source=_root(path);key=_key(source,auth_key);before=_disk_bytes(source)
        _resume(agent,source,key)
    routes={};projectx_routes={};hmac_rejected=False;socket_closed=False;worker_stopped=False
    with tempfile.TemporaryDirectory(prefix='xaip-brain-deck-') as directory:
        root=Path(directory)/'brain'
        agent=XAIP(32)
        agent.init_brain_workspace(root)
        (root/'inbox/docs/deck-self-test.md').write_text('Deck_self_test_receipt: loopback HTTP verified\n',encoding='utf-8')
        server=create_brain_server(root,port=0)
        worker=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':0.01},name='xaip-brain-self-test')
        port=server.server_address[1];worker.start()
        def request(method,route,body=None,capability=None):
            connection=HTTPConnection('127.0.0.1',port,timeout=20)
            try:
                headers={'Content-Type':'application/json'}
                if capability is not None: headers['X-XAIP-Token']=capability
                connection.request(method,route,None if body is None else json.dumps(body).encode('utf-8'),headers)
                response=connection.getresponse();data=response.read()
                return response.status,data.decode('utf-8') if route=='/' else json.loads(data)
            finally: connection.close()
        try:
            import re
            code,html=request('GET','/')
            found=re.search(r'name="xaip-capability" content="([a-f0-9]{64})"',html)
            if code!=200 or found is None: raise RuntimeError('Command Deck HTML capability failed')
            capability=found.group(1)
            code,status=request('GET','/api/status',capability=capability)
            routes['status']=code==200 and all(status['authentication'][k] for k in ('checkpoint','dossier','workspace_binding'))
            proposal={'kind':'code','tool_name':'deck_self_test_triple','source':'def deck_self_test_triple(x):\n    return x * 3\n',
                'param_names':['x'],'examples':[{'args':[2],'expected':6},{'args':[4],'expected':12}]}
            code,result=request('POST','/api/propose',{'candidates':[proposal]},capability)
            routes['propose']=code==200 and result.get('accepted')==1
            # This HTTP route probe needs one real local proposal, rather than
            # the interactive default's entire 128-candidate practice batch.
            code,result=request('POST','/api/cycle',{'max_exercises':0,'max_candidates':1},capability)
            routes['cycle']=code==200 and result.get('success') is True and result.get('local_proposer',{}).get('enabled') is True
            code,answer=request('POST','/api/ask',{'text':'Deck_self_test_receipt','mode':'query_knowledge'},capability)
            routes['ask']=code==200 and answer.get('status')=='ok' and bool(answer.get('evidence'))
            code,taught=request('POST','/api/ask',{'mode':'teach_phrase','text':'deck evidence Deck_self_test_receipt',
                'canonical_command':'ask Deck_self_test_receipt'},capability)
            code_phrase,phrase=request('POST','/api/ask',{'text':'deck evidence Deck_self_test_receipt'},capability)
            routes['ask']=routes['ask'] and code==200 and taught.get('accepted')==1 and code_phrase==200 and bool(phrase.get('phrase_id'))
            code,memory=request('GET','/api/memory',capability=capability)
            routes['memory']=code==200 and all(p in memory for _,p in _COUNTS.values())
            code,upload=request('POST','/api/inbox',{'path':'docs/mission-self-test.md','content':'Mission_self_test: verified\n'},capability)
            routes['inbox']=code==200 and upload.get('status')=='uploaded'
            examples=[{'args':[1],'expected':10},{'args':[2],'expected':20}]
            candidates=[{'kind':'code','tool_name':'deck_priority','param_names':['x'],'examples':examples,'source':s} for s in
                ['def deck_priority(x):\n    return x * 10\n','def deck_priority(x):\n    return x * 10 + (x-1)*(x-2)\n']]
            mission={'stages':[{'type':'ingest_docs','sources':['inbox/docs/mission-self-test.md']},
                {'type':'invent_tools','tool_name':'deck_priority','examples':examples,'candidates':candidates,'input_domain':[[3]]},
                {'type':'compose_dossier'}]}
            code,planned=request('POST','/api/mission',{'mission':mission},capability)
            routes['mission']=code==200 and planned.get('status')=='pending_inquiry'
            code,answered=request('POST','/api/answer',{'answer':30},capability)
            from xaip.planning.mission_planner import verify_mission_report
            routes['answer']=code==200 and answered.get('status')=='completed' and verify_mission_report(server.agent,root/'MISSION_REPORT.md',auth_key=server._auth_key)
            target = root / 'inbox/projects/task-self-test'; target.mkdir()
            (target / 'note.txt').write_text('ProjectX_self_test_cap: 3\n', encoding='utf-8')
            (target / 'prior.txt').write_text('ProjectX_self_test_cap: 7\n', encoding='utf-8')
            code, planned_task = request('POST', '/api/projectx', {'text': 'Move note.txt into Notes.', 'root_dir': str(target), 'mode': 'plan'}, capability)
            projectx_routes['projectx'] = code == 200 and planned_task.get('status') == 'planned' and (target / 'note.txt').exists()
            code, changed_task = request('POST', '/api/restructure', {'root_dir': str(target)}, capability)
            projectx_routes['restructure'] = code == 200 and changed_task.get('status') == 'completed' and bool(changed_task.get('tx_id'))
            code, undone_task = request('POST', '/api/undo', {'tx_id': changed_task.get('tx_id')}, capability)
            projectx_routes['undo'] = code == 200 and undone_task.get('status') == 'undone' and (target / 'note.txt').exists()
            code, ingested_task = request('POST', '/api/projectx', {'text': 'Ingest note.txt and prior.txt.', 'root_dir': str(target)}, capability)
            code, resolved_task = request('POST', '/api/resolve', {'subject': 'ProjectX_self_test_cap', 'winning_value': '3', 'authority': 'note.txt', 'reason': 'self-test owner selection'}, capability)
            projectx_routes['resolve'] = code == 200 and resolved_task.get('status') == 'resolved'
            tampered=[]
            for name in ('brain.json','BRAIN_STATUS.md'):
                target=root/name;original=target.read_bytes()
                try:
                    if name=='brain.json':
                        payload=json.loads(original);payload['seed']+=1
                        target.write_text(json.dumps(payload),encoding='utf-8')
                    else: target.write_bytes(original.replace(b'Persistent Brain Status',b'Untrusted Brain Status',1))
                    code,result=request('GET','/api/status',capability=capability)
                    tampered.append(code==409 and result.get('status')=='authentication_failed')
                finally: atomic_bytes(target,original)
            hmac_rejected=all(tampered)
            if not all(routes.values()) or not all(projectx_routes.values()) or not hmac_rejected:
                failed = [name for name, passed in dict(routes, **projectx_routes).items() if not passed]
                raise RuntimeError('Command Deck HTTP self-test failed: ' + ', '.join(failed) + '; resolve=' + str(resolved_task.get('status')))
        finally:
            server.shutdown();worker.join(5);server.server_close();worker_stopped=not worker.is_alive()
            with socket.socket() as probe:
                probe.bind(('127.0.0.1',port));socket_closed=True
    unchanged=source is None or _disk_bytes(source)==before
    if not unchanged or not worker_stopped: raise RuntimeError('Command Deck self-test cleanup failed')
    return {'schema':'xaip-brain-server-self-test-v1','success':True,'routes':routes,
            'projectx_routes':projectx_routes,
            'hmac_tamper_rejected':hmac_rejected,'socket_closed':socket_closed,'worker_stopped':worker_stopped,
            'source_unchanged':unchanged,'bind_host':'127.0.0.1','authentication':'HMAC-SHA256','runtime_dependencies':[]}
