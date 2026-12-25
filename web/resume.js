"use strict";
/* A phone may throw the page away while it is in the background, and load it afresh on return. The photos,
   the settings and the tickets of the last run therefore stay on the phone for an hour, so that the page can
   go on with it and fetch what the computer finished meanwhile (replies.py). */
const KEPT="sr-lab-run",KEPT_MS=60*60*1000;
const keep={on:touch&&remote&&"caches" in globalThis,note:null,files:null,step:"",old:{},job:"",queue:Promise.resolve()};
const keepFields=["strength","filmAmount","denoise","blur","motion","angle","first","firstStrength","format"];

function keepLater(work){
 // One after the other; when the phone has no room, nothing is kept.
 keep.queue=keep.queue.then(work).catch(()=>{keep.note=keep.files=null;return caches.delete(KEPT).catch(()=>{})});
}
function keepRun(kind,more){
 // A run starts: "photo", "list" or "video", whose file is on the computer already.
 if(!keep.on)return;
 if(kind==="photo"&&keep.note?.kind==="list")return; // one photo of an open list is tried: the list matters more
 if(kind==="photo"&&isDemo())return keepForget();
 const src=state.source,files=kind==="list"?batch.items.map(i=>i.file):kind==="photo"?[src.file,...(src.origin?[src.origin]:[])]:[];
 const same=keep.files&&files.length===keep.files.length&&files.every((f,i)=>f===keep.files[i]),marks=kind==="photo"&&areaActive()?area.mask.slice():null;
 keep.files=files;keep.note={kind,done:false,tickets:{},...more};
 if(kind!=="video")Object.assign(keep.note,{scale:state.scale,multi:state.multi,chosen:state.chosen,moving:state.moving,denoiseAuto:state.denoiseAuto,
  fields:Object.fromEntries(keepFields.map(k=>[k,$(k).value])),steps:src?.steps,crop:cropActive()?crop.box:null,area:marks&&{w:area.w,h:area.h}});
 keepLater(async()=>{
  if(!same)await caches.delete(KEPT);
  const box=await caches.open(KEPT);
  if(!same)for(const [n,f] of files.entries())await box.put("/run/"+n,new Response(f,{headers:{"Content-Type":f.type||"application/octet-stream","X-Name":encodeURIComponent(f.name),"X-Time":f.lastModified}}));
  if(marks)await box.put("/run/area",new Response(marks));
 });
 keepNote();
}
function keepNote(){
 if(!keep.note)return;
 const note={...keep.note,at:Date.now()};
 if(note.kind==="list")Object.assign(note,{batch:{id:batch.id,key:batch.key,folder:batch.folder},
  list:batch.items.map(i=>({n:keep.files.indexOf(i.file),id:i.id,error:i.error,saved:i.saved&&{...i.saved,blob:undefined}})).filter(i=>i.n>=0)});
 const text=JSON.stringify(note);
 keepLater(async()=>(await caches.open(KEPT)).put("/run/note",new Response(text)));
}
function keepJob(){
 // The computer still knows an interrupted run by its old id, which Stop and the percentage need.
 const id=keep.job||crypto.randomUUID();keep.job="";return id;
}
const keepStep=id=>{keep.step=id}; // the method or photo that the next request is for
function keepTicket(ticket){if(keep.note&&!keep.note.done&&keep.step){keep.note.tickets[keep.step]=ticket;keepNote()}}
function keepOld(){
 // The ticket this step had before the page was thrown away.
 const ticket=keep.old[keep.step];delete keep.old[keep.step];
 if(ticket)keepTicket(ticket);
 return ticket;
}
function keepDone(){keep.step="";keep.old={};if(keep.note){keep.note.done=true;keepNote()}}
function keepForget(){
 if(!keep.on)return;
 keep.note=keep.files=null;keepLater(()=>caches.delete(KEPT));
}

async function keepAside(){
 // Photos shared from another app come first. A video goes on beside them; a photo run would only be in the way.
 const note=keep.on&&await caches.match("/run/note",{cacheName:KEPT}).then(r=>r?.json());
 if(!note)return "";
 if(note.kind==="video"&&Date.now()-note.at<=KEPT_MS)return recallVideo(note);
 if(!note.done&&note.job){const body=new FormData();body.append("job",note.job);navigator.sendBeacon("/api/cancel",body)}
 keepForget();return "";
}
async function recall(){
 // Bring back what the last run left. Returns what to tell the user, if anything.
 if(!keep.on||!await caches.has(KEPT))return "";
 const box=await caches.open(KEPT),note=await box.match("/run/note").then(r=>r?.json()),files=[];
 if(!note||Date.now()-note.at>KEPT_MS){await caches.delete(KEPT);return ""}
 if(note.kind==="video")return recallVideo(note);
 keep.note=note;
 for(let n=0,r;r=await box.match("/run/"+n);n++)
  files.push(new File([await r.blob()],decodeURIComponent(r.headers.get("X-Name")),{type:r.headers.get("Content-Type"),lastModified:+r.headers.get("X-Time")}));
 state.multi=note.multi;setScale(note.scale);
 Object.assign(state,{chosen:note.chosen,moving:note.moving,denoiseAuto:note.denoiseAuto});
 for(const k of keepFields)$(k).value=note.fields[k];
 keep.files=files;keep.old=note.tickets;keep.job=note.job||"";
 if(note.kind==="list"){
  await addPhotos(note.list.map(i=>files[i.n]));
  batch.items.forEach((item,k)=>Object.assign(item,{id:note.list[k].id,saved:note.list[k].saved,error:note.list[k].error}));
  Object.assign(batch,note.batch,{seq:Math.max(...batch.items.map(i=>i.id))});
  showSaved(batch.items[0]);update();
  if(!note.done&&batch.items.some(i=>batchState(i,batchKey())==="wait"))runBatch();
  else{keep.old={};keep.job="";if(toPhone&&!android)fetchShare()}
  return "";
 }
 if(!await load(files[0],true,files[1]&&{origin:files[1],steps:note.steps}))return "";
 if(note.crop)Object.assign(crop,{on:true,box:note.crop});
 if(note.area){
  const {w,h}=note.area,mask=new Uint8Array(await (await box.match("/run/area")).arrayBuffer());
  Object.assign(area,{on:true,w,h,mask});$("areaCanvas").width=w;$("areaCanvas").height=h;areaChanged();
 }
 update();
 const there=async ticket=>(await fetch("/api/reply/"+ticket,{method:"HEAD"}).catch(()=>null))?.status,tickets=Object.values(note.tickets);
 if(!note.done||tickets.length&&(await Promise.all(tickets.map(there))).every(s=>s===200||s===202)){run(false);return ""}
 keep.old={};keep.job="";
 return "Trang vừa được tải lại. Ảnh và thiết lập đã mở lại; bấm chạy để có kết quả.";
}
