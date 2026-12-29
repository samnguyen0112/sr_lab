"use strict";
/* Photo list: run the current settings on every photo. The server saves each result to disk. */
const batch={items:[],seq:0,shown:null,running:false,id:"",key:"",root:"",folder:null,left:0,fetching:null};
const isPhoto=f=>/^image\//.test(f.type)||/\.(png|jpe?g|jfif|webp|bmp|hei[cf])$/i.test(f.name);
const sameFile=(a,b)=>a.name===b.name&&a.size===b.size&&a.lastModified===b.lastModified;
// A phone gets the results from the computer, which keeps them too: iPhone through the share
// sheet, Android as downloads, because its share sheet cannot save to the phone itself.
const android=/Android/.test(navigator.userAgent),toPhone=remote&&touch&&(android||canShare);
const SHARE_BYTES=200*1048576; // Safari holds all it shares in memory
// A saved result counts only while the settings that made it are still selected.
const batchKey=()=>JSON.stringify([Object.keys(methods).filter(m=>state.chosen.includes(m)),settings(),$("format").value]);
const batchState=(item,key)=>item.running?"run":item.saved?.key===key?"done":item.error?.key===key?"error":"wait";

function openFiles(list){
 const files=[...list];
 if(files.length===1&&(isVideo(files[0])||!batch.items.length))openFile(files[0]);
 else if(files.length)addPhotos(files);
}
async function addPhotos(files){
 if(busy())return;
 const photos=files.filter(isPhoto),skipped=files.length-photos.length;
 if(!photos.length){notify("Không thấy ảnh PNG, JPG, HEIC, WebP hoặc BMP trong các tệp vừa chọn. Video thì mở từng tệp một.");return}
 if(tab!=="photo")showTab("photo");
 if(!batch.root)fetch("/api/batch").then(r=>r.json()).then(r=>{batch.root=r.folder;update()}).catch(()=>{});
 if(keep.note?.kind==="photo")keepForget();
 let first;
 for(const file of photos){
  let item=batch.items.find(i=>sameFile(i.file,file));
  if(!item){item=batchRow({id:++batch.seq,file,saved:null,error:null,running:false});batch.items.push(item)}
  first??=item;
 }
 $("batchList").replaceChildren(...batch.items.map(i=>i.row));
 await viewPhoto(first);
 if(skipped&&$("notice").hidden)notify("Đã bỏ qua "+skipped+" tệp không phải ảnh.","warn");
}
function batchRow(item){
 const row=make("li"),open=make("button"),drop=make("button");
 open.className="photo";drop.className="drop";
 item.label=make("span");item.label.className="status";
 open.append(make("span",item.file.name),item.label);open.title=item.file.name;
 drop.innerHTML=icon("close");drop.title="Bỏ khỏi danh sách";drop.setAttribute("aria-label","Bỏ "+item.file.name+" khỏi danh sách");
 row.append(open,drop);
 open.onclick=()=>viewPhoto(item);
 drop.onclick=()=>{batch.items=batch.items.filter(i=>i!==item);row.remove();if(!batch.items.length){batchClear();return}if(batch.shown===item)batch.shown=null;update()};
 Object.assign(item,{row,open,drop});thumb(item);
 return item;
}
async function viewPhoto(item){
 // Finished photos can be looked at while the rest of the list is running.
 if(state.reading||state.analyzing||(state.job&&!batch.running))return;
 if(await load(item.file,true)){batch.shown=item;showSaved(item)}
 update();
}
function showSaved(item){
 const r=item.saved;
 if(batch.shown!==item||state.reading||r?.key!==batchKey())return;
 state.outputs.set(r.method,r);result(r.method);
}
function batchUpdate(){
 const n=batch.items.length;
 $("batch").hidden=!n;$("photoTab").classList.toggle("listing",!!n);
 if(!n){$("batchKeep").hidden=true;return} // on a phone it stands in for the run button
 const key=batchKey(),count={run:0,done:0,error:0,wait:0};
 for(const item of batch.items){
  const s=batchState(item,key);count[s]++;
  item.row.dataset.state=s;
  item.label.textContent=s==="run"?"Đang xử lý…":s==="wait"?"Chờ":s==="error"?item.error.text:(toPhone&&!item.saved.kept?"Đã xong":"Đã lưu")+(item.saved.before?" · "+item.saved.before+" rồi phóng":"")+(item.saved.detail?" · "+item.saved.detail:"")+(item.saved.faces===0?" · không thấy mặt phù hợp":item.saved.faces>0?" · "+item.saved.faces+" mặt":"")+(item.saved.level?" · khử nhiễu "+Math.round(100*item.saved.level)+"%":"")+(item.saved.shrunk?" · đã thu nhỏ về 16 MP":"");
  item.label.title=s==="error"?item.error.text:"";item.open.setAttribute("aria-label",item.file.name+", "+item.label.textContent);
  item.open.setAttribute("aria-current",String(batch.shown===item));
  item.drop.disabled=busy();
 }
 const open=count.wait+count.run,held=videoRunning();
 $("batchMeta").textContent=(count.done?count.done+"/"+n+" ảnh đã "+(toPhone?"xong":"lưu"):n+" ảnh")+(count.error?" · "+count.error+" ảnh lỗi":"")+(batch.running&&batch.left>=3?" · còn khoảng "+(batch.left>=60?Math.round(batch.left/60)+" phút":Math.round(batch.left)+" giây"):"");
 $("batchRun").textContent=batch.running?"Dừng":!open?"Xử lý lại "+n+" ảnh":open<n?"Xử lý nốt "+open+" ảnh":"Xử lý cả "+n+" ảnh";
 $("batchRun").disabled=!batch.running&&(busy()||held||state.multi);
 $("batchAdd").disabled=$("batchClose").disabled=busy();
 $("batchShow").hidden=!batch.folder||remote; // it opens on the computer
 const waiting=toPhone&&!batch.running?unsaved():[],group=android?waiting:waiting.length?nextShare():[],ready=android?group.length:group.filter(i=>i.saved.blob).length;
 $("batchKeep").hidden=!waiting.length;$("batchKeep").disabled=!!batch.fetching;
 $("batchKeep").textContent=batch.fetching?"Đang tải về "+ready+"/"+group.length:ready<group.length?"Tải về lại":"Lưu "+(group.length<waiting.length?group.length+"/":"")+waiting.length+" ảnh";
 // The second part, where the files are, is left out on a phone.
 const note=held?"Tab Video đang xử lý. Hãy đợi xong hoặc bấm Dừng ở tab đó.":state.multi?"Tắt So sánh nhiều cách để xử lý cả danh sách.":toPhone&&batch.folder&&(batch.running||count.done)?[(batch.running?"Giữ trang này mở tới khi xong.":batch.fetching?"Đang đưa ảnh từ máy tính về máy này. Giữ trang mở.":!waiting.length?"Đã đưa ảnh về máy này.":ready<group.length?"Chưa tải đủ ảnh từ máy tính.":android?"Bấm Lưu để tải ảnh vào mục Tải về.":"Bấm Lưu rồi chọn Lưu hình ảnh trong bảng hiện ra."+(group.length<waiting.length?" Ảnh nặng nên được chia thành nhiều lần.":"")),"Máy tính cũng giữ một bản trong "+batch.folder.path+"."]
  :batch.folder&&!toPhone?"Đã lưu vào "+batch.folder.path+(remote?" trên máy tính. Bấm tên ảnh để xem rồi tải về máy này.":""):["Mọi ảnh dùng chung Thiết lập đang chọn.","Kết quả tự lưu vào "+(batch.root||"thư mục SR Lab trong Tải xuống")+(remote?" trên máy tính":"")+", ảnh gốc giữ nguyên."+(toPhone?" Xong cả lượt thì bấm Lưu để đưa về máy này.":"")];
 const [short,far]=[note].flat(),rest=make("span",far?" "+far:"");rest.className="far";$("batchNote").replaceChildren(short,rest);
}
const unsaved=()=>{const key=batchKey();return batch.items.filter(i=>batchState(i,key)==="done"&&!i.saved.kept)};
function nextShare(){
 // The photos, in list order, that fit in one share.
 const group=[];let room=SHARE_BYTES;
 for(const item of unsaved()){room-=item.saved.size;if(group.length&&room<0)break;group.push(item)}
 return group;
}
function fetchShare(){
 // Sharing must follow a tap at once, so the photos are brought over beforehand.
 batch.fetching??=(async()=>{
  try{
   for(let item;item=nextShare().find(i=>!i.saved.blob);update()){
    const saved=item.saved,r=await fetch(saved.url);if(!r.ok)throw Error(r.status);
    saved.blob=await r.blob();
   }
  }catch{} // the button then offers to try again
 })().finally(()=>{batch.fetching=null;update()});
 update();
 return batch.fetching;
}
async function keepResults(){
 if(android){
  for(const [n,item] of unsaved().entries()){
   if(n)await new Promise(r=>setTimeout(r,700)); // Chrome drops downloads that start together
   const a=make("a");a.href=item.saved.url;a.download=item.saved.name;a.click();
   item.saved.kept=true;update();
  }
  keepNote();
  return;
 }
 const group=nextShare();
 if(group.some(i=>!i.saved.blob)){
  await fetchShare();
  const missing=nextShare().find(i=>!i.saved.blob);
  notify(missing?"Chưa tải được "+missing.saved.name+" từ máy tính. Kiểm tra kết nối rồi thử lại, hoặc bỏ ảnh này khỏi danh sách.":"");
  return;
 }
 try{
  await navigator.share({files:group.map(({saved:s})=>new File([s.blob],s.name,{type:s.blob.type}))});
  for(const {saved} of group){saved.kept=true;saved.blob=null}
  keepNote();
  notify();fetchShare();
 }catch(e){if(e.name!=="AbortError")notify("Không mở được bảng chia sẻ. Hãy thử lại, hoặc bấm tên từng ảnh rồi tải.")}
}
async function runBatch(){
 if(busy()||state.multi||videoRunning())return;
 notify();releaseResults();
 const key=batchKey(),method=state.chosen[0],format=$("format").value;
 let todo=batch.items.filter(i=>batchState(i,key)==="wait");
 if(!todo.length){todo=[...batch.items];batch.id=""}
 if(!batch.id||batch.key!==key)Object.assign(batch,{id:crypto.randomUUID(),key,folder:null});
 for(const item of todo)item.saved=item.error=null;
 const controller=new AbortController(),signal=controller.signal;controller.id=keepJob();keepRun("list",{job:controller.id});
 if(phone.matches)openPanel(views.photo,"");
 state.job=controller;batch.running=true;batch.left=0;$("progress").hidden=false;
 let since;light(true);
 try{
  for(const [n,item] of todo.entries()){
   item.running=true;keepStep(item.id);update();
   const box=$("batchList"),top=item.row.offsetTop; // from the top of the list
   if(phone.matches)item.row.scrollIntoView({block:"nearest",inline:"center",behavior:"smooth"});
   else if(top<box.scrollTop||top+item.row.offsetHeight>box.scrollTop+box.clientHeight)box.scrollTop=top-box.clientHeight/2;
   track("Ảnh "+(n+1)+"/"+todo.length+" · "+methods[method][0],false);
   try{
    if(item.file.size>=64*1024*1024)throw Error("Tệp quá lớn, tối đa 64 MiB");
    const res=await request(upscaling()?"upscale":"restore",{method,batch:batch.id,item:item.id,format},signal,item.file);
    const r=await res.json();signal.throwIfAborted();
    batch.folder={id:batch.id,path:r.folder};
    item.saved={key,method,name:r.name,url:"/api/batch/"+batch.id+"/"+encodeURIComponent(r.name),size:r.bytes,w:r.width,h:r.height,shrunk:r.shrunk,...applied(res,method)};
   }catch(e){
    // Stop, a lost server and a full disk end the run; anything else is about this photo.
    if(signal.aborted||e instanceof TypeError||e.status===507)throw e;
    item.error={key,text:e.message};
   }finally{item.running=false}
   // The first photo also prepares the model, so it is left out of the estimate.
   if(n)batch.left=(performance.now()-since)/n*(todo.length-n-1)/1000;else since=performance.now();
   await display(()=>showSaved(item));keepNote();
   if(toPhone&&!android&&item.saved)fetchShare();
  }
 }catch(e){if(signal.aborted)notify("Đã dừng. Các ảnh xong trước đó vẫn được lưu.","info");else notify(e instanceof TypeError?"Không kết nối được SR Lab. Kiểm tra cửa sổ SR Lab trên máy tính còn mở không.":e.message)}
 finally{keepDone();track();state.job=null;batch.running=false;$("progress").hidden=true;update();vUpdate();
  light(false);
  if(toPhone&&!android){await batch.fetching;await fetchShare()}
 }
}
$("batchRun").onclick=()=>batch.running?$("cancel").click():runBatch();
$("batchKeep").onclick=keepResults;
$("batchAdd").onclick=()=>$("file").click();
function batchClear(){Object.assign(batch,{items:[],shown:null,id:"",folder:null});$("batchList").replaceChildren();if(keep.note?.kind!=="video")keepForget();update()}
$("batchClose").onclick=batchClear;
$("batchShow").onclick=async()=>{
 const r=await fetch("/api/batch/"+batch.folder.id+"/show",{method:"POST"}).catch(()=>null);
 if(!r?.ok)notify("Không mở được thư mục "+batch.folder.path+". Có thể nó đã bị xóa hoặc đổi tên.");
};
$("format").onchange=parameterChange;
addEventListener("beforeunload",e=>{if(batch.running)e.preventDefault()});
