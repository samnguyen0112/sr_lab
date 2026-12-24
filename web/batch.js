"use strict";
/* Photo list: run the current settings on every photo. The server saves each result to disk. */
const batch={items:[],seq:0,shown:null,running:false,id:"",key:"",root:"",folder:null,left:0};
const isPhoto=f=>/^image\//.test(f.type)||/\.(png|jpe?g|jfif|webp|bmp|hei[cf])$/i.test(f.name);
const sameFile=(a,b)=>a.name===b.name&&a.size===b.size&&a.lastModified===b.lastModified;
// A saved result counts only while the settings that made it are still selected.
const batchKey=()=>JSON.stringify([state.chosen,settings(),$("format").value]);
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
 let first;
 for(const file of photos){
  let item=batch.items.find(i=>sameFile(i.file,file));
  if(!item){item=batchRow({id:++batch.seq,file,saved:null,error:null,running:false});batch.items.push(item)}
  first??=item;
 }
 $("batchList").replaceChildren(...batch.items.map(i=>i.row));
 await viewPhoto(first);
 if(skipped&&$("notice").hidden)notify("Đã bỏ qua "+skipped+" tệp không phải ảnh.");
}
function batchRow(item){
 const row=make("li"),open=make("button"),drop=make("button");
 open.className="photo";drop.className="drop";
 item.label=make("span");item.label.className="status";
 open.append(make("span",item.file.name),item.label);open.title=item.file.name;
 drop.innerHTML='<svg><use href="#close"/></svg>';drop.title="Bỏ khỏi danh sách";drop.setAttribute("aria-label","Bỏ "+item.file.name+" khỏi danh sách");
 row.append(open,drop);
 open.onclick=()=>viewPhoto(item);
 drop.onclick=()=>{batch.items=batch.items.filter(i=>i!==item);row.remove();if(batch.shown===item)batch.shown=null;update()};
 return Object.assign(item,{row,open,drop});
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
 if(!n)return;
 const key=batchKey(),count={run:0,done:0,error:0,wait:0};
 for(const item of batch.items){
  const s=batchState(item,key);count[s]++;
  item.row.dataset.state=s;
  item.label.textContent=s==="run"?"Đang xử lý…":s==="wait"?"Chờ":s==="error"?item.error.text:"Đã lưu"+(item.saved.before?" · "+item.saved.before+" rồi phóng":"")+(item.saved.detail?" · "+item.saved.detail:"")+(item.saved.level?" · khử nhiễu "+Math.round(100*item.saved.level)+"%":"")+(item.saved.shrunk?" · đã thu nhỏ về 16 MP":"");
  item.label.title=s==="error"?item.error.text:"";
  item.open.setAttribute("aria-current",String(batch.shown===item));
  item.drop.disabled=busy();
 }
 const open=count.wait+count.run,held=videoRunning();
 $("batchMeta").textContent=(count.done?count.done+"/"+n+" ảnh đã lưu":n+" ảnh")+(count.error?" · "+count.error+" ảnh lỗi":"")+(batch.running&&batch.left>=3?" · còn khoảng "+(batch.left>=60?Math.round(batch.left/60)+" phút":Math.round(batch.left)+" giây"):"");
 $("batchRun").textContent=batch.running?"Dừng":!open?"Xử lý lại "+n+" ảnh":open<n?"Xử lý nốt "+open+" ảnh":"Xử lý cả "+n+" ảnh";
 $("batchRun").disabled=!batch.running&&(busy()||held||state.multi);
 $("batchAdd").disabled=$("batchClose").disabled=$("format").disabled=busy();
 $("batchShow").hidden=!batch.folder;
 $("batchNote").textContent=held?"Tab Video đang xử lý. Hãy đợi xong hoặc bấm Dừng ở tab đó.":state.multi?"Chọn Đơn lẻ trong Thiết lập để xử lý cả danh sách.":batch.folder?"Đã lưu vào "+batch.folder.path:"Mọi ảnh dùng chung Thiết lập đang chọn. Kết quả tự lưu vào "+(batch.root||"thư mục SR Lab trong Tải xuống")+", ảnh gốc giữ nguyên.";
}
async function runBatch(){
 if(busy()||state.multi||videoRunning())return;
 notify();releaseResults();
 const key=batchKey(),method=state.chosen[0],format=$("format").value,k=state.scale;
 let todo=batch.items.filter(i=>batchState(i,key)==="wait");
 if(!todo.length){todo=[...batch.items];batch.id=""}
 if(!batch.id||batch.key!==key)Object.assign(batch,{id:crypto.randomUUID(),key,folder:null});
 for(const item of todo)item.saved=item.error=null;
 const controller=new AbortController(),signal=controller.signal;controller.id=crypto.randomUUID();
 state.job=controller;batch.running=true;batch.left=0;$("progress").hidden=false;
 let since;
 try{
  for(const [n,item] of todo.entries()){
   item.running=true;update();
   const box=$("batchList"),top=item.row.offsetTop-box.offsetTop;
   if(top<box.scrollTop||top+item.row.offsetHeight>box.scrollTop+box.clientHeight)box.scrollTop=top-box.clientHeight/2;
   track("Ảnh "+(n+1)+"/"+todo.length+" · "+methods[method][0],false);
   try{
    if(item.file.size>=64*1024*1024)throw Error("Tệp quá lớn, tối đa 64 MiB");
    const res=await request(k>1?"upscale":"restore",{method,batch:batch.id,item:item.id,format},signal,item.file);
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
   showSaved(item);
  }
 }catch(e){notify(signal.aborted?"Đã dừng. Các ảnh xong trước đó vẫn được lưu.":e instanceof TypeError?"Không kết nối được SR Lab. Kiểm tra cửa sổ chạy app.py.":e.message)}
 finally{track();state.job=null;batch.running=false;$("progress").hidden=true;update();vUpdate()}
}
$("batchRun").onclick=()=>batch.running?$("cancel").click():runBatch();
$("batchAdd").onclick=()=>$("file").click();
$("batchClose").onclick=()=>{Object.assign(batch,{items:[],shown:null,id:"",folder:null});$("batchList").replaceChildren();update()};
$("batchShow").onclick=async()=>{
 const r=await fetch("/api/batch/"+batch.folder.id+"/show",{method:"POST"}).catch(()=>null);
 if(!r?.ok)notify("Không mở được thư mục "+batch.folder.path+". Có thể nó đã bị xóa hoặc đổi tên.");
};
$("format").onchange=()=>{if(batch.shown)releaseResults();update()};
addEventListener("beforeunload",e=>{if(batch.running)e.preventDefault()});
