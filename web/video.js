"use strict";
// Video tab. Shares $, all, make, dims, bytes and pressed with the page script.
const vMethods={
 vsr_fusion:["AI ghép khung","Ít nhấp nháy nhất","Phóng từng khung bằng AI rồi ghép với các khung liền trước và sau, nên ít nhấp nháy nhất. Chi tiết do AI đoán, có thể sai."],
 vsr_frame:["AI từng khung","Mỗi khung một lần","Phóng riêng từng khung như ảnh tĩnh. Nét tương tự nhưng chi tiết dễ nhấp nháy hơn."],
 vsr_bicubic:["Bicubic","Không dùng AI","Phóng không dùng AI, rất nhanh. Không thêm chi tiết mới, dùng làm mốc so sánh."]
};
const vIcons={vsr_fusion:"frames",vsr_frame:"spark",vsr_bicubic:"steps"};
const vName=id=>id==="original"?"Video gốc":id==="deflicker"?"Khử nhấp nháy":vMethods[id][0];
const vNew=()=>({chosen:["vsr_fusion"],multi:false,scale:2});
const v={...vNew(),clip:null,sample:false,outputs:null,view:"source",active:null,zoom:0,frame:0,playing:false,
 sound:true,job:null,opening:false,playable:true,info:null,percent:null};
const vBack=$("vBack"),vFront=$("vFrontVideo");
const vBusy=()=>!!v.job||v.opening;
const videoRunning=()=>!!v.job;
const comma=(n,d=1)=>n.toLocaleString("vi-VN",{minimumFractionDigits:d,maximumFractionDigits:d});
const clock=s=>Math.floor(s/60)+":"+(s%60<10?"0":"")+comma(Math.floor(s%60*10+1e-6)/10);
const span=s=>s>=5400?"khoảng "+comma(s/3600)+" giờ":s>=90?"khoảng "+Math.round(s/60)+" phút":"khoảng "+Math.max(1,Math.round(s))+" giây";
const vStart=()=>+$("vStart").value,vLength=()=>+$("vLength").value;
const vSpan=()=>Math.min(vLength(),v.clip.duration-vStart()); // the last tenth may reach past the end
const usesAI=()=>v.scale>1&&v.chosen.some(id=>id!=="vsr_bicubic");
const steady=()=>v.scale===1||$("vLight").checked;
// The settings that make a difference: a result made with others is marked as such.
const vKey=()=>JSON.stringify([v.scale,v.scale===1?[]:Object.keys(vMethods).filter(m=>v.chosen.includes(m)),usesAI()&&$("vStrength").value,steady(),vStart(),vLength()]);
const vStale=()=>showing()&&v.outputs.key!==vKey();
const vNotify=(msg,kind)=>tell($("vNotice"),msg,kind);
$("vDismiss").onclick=()=>vNotify();

// --- Tabs ---------------------------------------------------------------
let tab="photo";
function showTab(name,sample=true){
 tab=name;const video=name==="video";
 $("photoTab").hidden=video;$("videoTab").hidden=!video;
 for(const [id,on] of [["tabPhoto",!video],["tabVideo",video]]){$(id).setAttribute("aria-selected",String(on));$(id).tabIndex=on?0:-1}
 $("open").hidden=video;$("vOpen").hidden=!video;
 history.replaceState(null,"",video?"#video":location.pathname);
 if(video){if(sample&&!v.clip&&!v.opening)openVideo();vUpdate();loadInfo()}else{vPause();update()}
}
$("tabPhoto").onclick=()=>showTab("photo");$("tabVideo").onclick=()=>showTab("video");
$("tabs").onkeydown=e=>{
 if(!["ArrowLeft","ArrowRight"].includes(e.key))return;
 showTab(tab==="photo"?"video":"photo");$(tab==="photo"?"tabPhoto":"tabVideo").focus();
};
$("help").onclick=()=>$(tab==="video"?"vGuide":"guide").showModal();
async function loadInfo(){
 v.info=await fetch("/api/video/info").then(r=>r.ok?r.json():null).catch(()=>null)||v.info;vUpdate();
}

// --- Viewer -------------------------------------------------------------
const showing=()=>v.view==="result"&&!!v.outputs;
const fps=()=>showing()?v.outputs.fps:v.clip.fps;
const frames=()=>showing()?v.outputs.frames:Math.max(1,Math.round(vSpan()*v.clip.fps));
const offset=()=>showing()?0:vStart();
const mediaTime=n=>offset()+(n+.5)/fps();   // middle of a frame, so rounding never shows its neighbour
const shown=()=>showing()?[vBack,vFront]:[vBack];
const vSplit=()=>placeSplit($("vScroll"),$("vBoard"),$("vSplitbox"),$("vSplit"));
$("vSplit").oninput=vSplit;
const vUnpeek=peekButton($("vStage"),$("vPeek"),()=>[$("vBefore").value,$("vAfter").value]);
$("vScroll").addEventListener("scroll",vSplit,{passive:true});
$("vLine").onpointerdown=e=>{if(e.button===0&&!(touch&&byTouch(e)))$("vLine").setPointerCapture(e.pointerId)};
$("vLine").onpointermove=e=>{
 if(!$("vLine").hasPointerCapture(e.pointerId))return;
 const box=$("vSplitbox").getBoundingClientRect();
 $("vSplit").value=Math.round(1000*(e.clientX-box.left)/Math.max(1,box.width));vSplit();
};
let vDrag;
$("vScroll").onpointerdown=e=>{
 const el=$("vScroll");
 if(byTouch(e)||e.button!==0||!el.classList.contains("pannable"))return;
 vDrag=[e.clientX+el.scrollLeft,e.clientY+el.scrollTop];el.setPointerCapture(e.pointerId);el.classList.add("panning");
};
$("vScroll").onpointermove=e=>{
 const el=$("vScroll");if(!vDrag||!el.hasPointerCapture(e.pointerId))return;
 el.scrollLeft=vDrag[0]-e.clientX;el.scrollTop=vDrag[1]-e.clientY;
};
$("vScroll").onlostpointercapture=()=>{vDrag=null;$("vScroll").classList.remove("panning")};
const vBoardSize=()=>showing()?[v.outputs.width,v.outputs.height]:[v.clip.width,v.clip.height];
function vFit(){
 if(!v.clip||!$("vScroll").clientWidth)return;
 const size=vBoardSize();sizeBoard($("vScroll"),$("vBoard"),...size,v.zoom||fitScale($("vScroll"),...size));vSplit();
}
new ResizeObserver(vFit).observe($("vStage"));
function vZoom(z,at){
 v.zoom=z;all("[data-vzoom]").forEach(b=>pressed(b,+b.dataset.vzoom===z));
 keepSpot($("vScroll"),$("vBoard"),vFit,at);vSplit();viewUpdate(views.video);
}
all("[data-vzoom]").forEach(b=>b.onclick=()=>vZoom(+b.dataset.vzoom));

// --- Playback: vBack leads, vFront follows ------------------------------
let still;
function seek(n){
 v.frame=Math.min(frames()-1,Math.max(0,Math.round(n)));vTime();
 if(!showing()&&!v.playable){
  clearTimeout(still);still=setTimeout(()=>{if(v.clip)vBack.poster="/api/video/clip/"+v.clip.id+"/frame?t="+mediaTime(v.frame).toFixed(3)},180);
  return Promise.resolve();
 }
 return Promise.all(shown().map(el=>new Promise(done=>{
  const at=Math.min(mediaTime(v.frame),Math.max(0,(el.duration||1e9)-.001));
  if(Math.abs(el.currentTime-at)<.0005&&!el.seeking&&el.readyState>=2)return done();
  el.addEventListener("seeked",done,{once:true});setTimeout(done,1500);el.currentTime=at;
 })));
}
function vTime(){
 const n=frames();
 $("vTimeline").max=n-1;$("vTimeline").value=v.frame;
 const text=clock(v.frame/fps())+" / "+clock(n/fps());
 $("vClock").textContent=text;$("vTimeline").setAttribute("aria-valuetext",text+", khung "+(v.frame+1));
}
let turn=0;
async function vPlay(){
 if(!v.clip||!v.playable&&!showing())return;
 const mine=++turn;v.playing=true;playIcon();
 await seek(v.frame>=frames()-1?0:v.frame);
 if(mine!==turn||!v.playing)return;
 const rate=+$("vSpeed").value;
 for(const el of shown())el.playbackRate=rate;
 vBack.muted=!v.sound;vFront.muted=true;
 try{await Promise.all(shown().map(el=>el.play()))}catch(e){if(mine===turn)vPause();return}
 const tick=()=>{
  if(mine!==turn||!v.playing)return;
  const at=vBack.currentTime-offset(),length=frames()/fps();
  if(vBack.ended||at>=length-.25/fps()){v.frame=0;for(const el of shown())el.pause();vPlay();return}
  if(showing()){
   // Same clock and frame rate, so only start-up lag needs correcting.
   const lag=vBack.currentTime-vFront.currentTime,frame=1/fps();
   if(Math.abs(lag)>4*frame)vFront.currentTime=vBack.currentTime;
   vFront.playbackRate=Math.abs(lag)>.15*frame?rate*(lag>0?1.08:.92):rate;
  }
  v.frame=Math.min(frames()-1,Math.max(0,Math.floor(at*fps())));vTime();requestAnimationFrame(tick);
 };
 requestAnimationFrame(tick);
}
function vPause(){
 if(!v.playing)return;
 turn++;v.playing=false;for(const el of [vBack,vFront])el.pause();playIcon();if(v.clip)seek(v.frame);
}
function playIcon(){$("vPlayIcon").setAttribute("href",v.playing?"#i-pause":"#i-play");$("vPlay").setAttribute("aria-label",v.playing?"Tạm dừng":"Phát");$("vPlay").title=v.playing?"Tạm dừng (phím cách)":"Phát (phím cách)"}
$("vPlay").onclick=()=>v.playing?vPause():vPlay();
$("vPrev").onclick=()=>{const n=v.frame-1;vPause();seek(n)};
$("vNext").onclick=()=>{const n=v.frame+1;vPause();seek(n)};
$("vTimeline").oninput=()=>{const n=+$("vTimeline").value;vPause();seek(n)};
$("vSpeed").onchange=()=>{const r=+$("vSpeed").value;for(const el of [vBack,vFront])el.playbackRate=r;if(v.playing){vPause();vPlay()}};
$("vMute").onclick=()=>{v.sound=!v.sound;vBack.muted=!v.sound;vUpdate()};
document.addEventListener("keydown",e=>{
 if(e.key!==" "||tab!=="video"||e.target.closest("button,input,select,a,summary,dialog")||document.querySelector("dialog[open]"))return;
 e.preventDefault();$("vPlay").click();
});
function source(el,url){
 if(el.dataset.url===url)return Promise.resolve(true);
 el.dataset.url=url;el.removeAttribute("poster");
 return new Promise(done=>{
  const end=ok=>{el.onloadeddata=el.onerror=null;done(ok)};
  el.onloadeddata=()=>end(true);el.onerror=()=>end(false);el.src=url;el.load();
 });
}
async function showSource(){
 vPause();v.view="source";vUnpeek();
 $("vFront").hidden=$("vSplitbox").hidden=$("vBadges").hidden=true;
 $("vIdle").hidden=false;$("vComparebar").hidden=true;$("vResults").hidden=!v.outputs; // the way back to it
 all("#vChips button").forEach(b=>pressed(b,false));
 vFit();
 // Windows browsers often cannot decode iPhone HEVC; the server sends stills instead.
 v.playable=await source(vBack,v.clip.url)&&vBack.videoWidth>0;
 if(!v.playable){vBack.dataset.url="";vBack.removeAttribute("src");vBack.load()}
 vHint();vUpdate();await seek(v.frame);
}
function vHint(){
 $("vHint").textContent=!v.playable?"Trình duyệt không phát được định dạng này nên chỉ hiện ảnh tĩnh. Video vẫn xử lý bình thường và kết quả là MP4 xem được.":
  v.sample==="light"?"Clip mẫu giả lập quay dưới đèn điện: sọc sáng tối chạy dọc hình và độ sáng nhảy nhẹ. Bấm chạy để thử khử nhấp nháy.":
  v.sample?"Clip mẫu tạo từ ảnh NASA, có thêm rung tay, hạt và vết nén. Bấm chạy để thử phóng.":
  "Khung xem chỉ phát đoạn sẽ xử lý. Kéo Bắt đầu và Độ dài để chọn đoạn khác.";
}
async function vPair(a,b){
 vPause();v.view="result";v.active=b==="original"?a:b;
 $("vBefore").value=a;$("vAfter").value=b;
 const name=vName,o=v.outputs;
 for(const [node,id,other,side] of [[$("vLeftBadge"),a,b,"Trái"],[$("vRightBadge"),b,a,"Phải"]]){
  node.dataset.kind=id==="original"?"before":other==="original"?"after":"method";
  node.replaceChildren(id==="original"?"Trước":other==="original"?"Sau":phone.matches?name(id):side,make("i"," · "+name(id)));
 }
 $("vFront").hidden=$("vSplitbox").hidden=$("vBadges").hidden=$("vComparebar").hidden=false;$("vResults").hidden=o.files.size<3;$("vIdle").hidden=true;vUnpeek();
 vFit();
 const file=o.files.get(v.active);
 $("vDownload").href=file.url;$("vDownload").download=v.clip.name.replace(/\.[^.]+$/,"")+"-"+v.active.replace("vsr_","")+"-"+o.scale+"x.mp4";
 $("vDownload").setAttribute("aria-label","Tải MP4 · "+name(v.active));
 $("vResultMeta").replaceChildren(make("b",name(v.active))," ",make("span",[dims(o.width,o.height)+" px",bytes(file.size)].map(together).join(" · ")));
 all("#vChips button").forEach(c=>pressed(c,c.dataset.result===v.active));
 vHint();vUpdate();
 await Promise.all([source(vFront,o.files.get(a).url),source(vBack,o.files.get(b).url)]);
 await seek(v.frame);
}
const otherSide=id=>id==="original"?[...v.outputs.files.keys()].find(k=>k!=="original"):"original";
$("vBefore").onchange=()=>{const a=$("vBefore").value,b=$("vAfter").value;vPair(a,a===b?otherSide(a):b)};
$("vAfter").onchange=()=>{const a=$("vBefore").value,b=$("vAfter").value;vPair(a===b?otherSide(b):a,b)};
$("vSwap").onclick=()=>vPair($("vAfter").value,$("vBefore").value);
function dropResults(){
 v.outputs=null;v.view="source";$("vResults").hidden=true;$("vChips").replaceChildren();
}

// --- Settings -----------------------------------------------------------
function estimate(){ // the same sum as estimate() in video_api.py
 const i=v.info;if(!i||!v.clip)return 0;
 const mp=v.clip.width*v.clip.height/1e6,out=mp*v.scale**2,ai=usesAI()&&+$("vStrength").value>0;
 const n=Math.max(1,Math.round(vSpan()*v.clip.fps)),same=v.scale===1;
 let each=i.frame+i.write*out*(same?1:v.chosen.length)+(steady()?i.light*mp:0);
 if(!same&&v.chosen.includes("vsr_fusion"))each+=i.fuse*out;
 if(!ai)return .5+n*each;
 return i.start+n*(each+i.net*mp+i.mix*out)*i.speed;
}
const vTooBig=()=>!!v.clip&&v.clip.width*v.clip.height*v.scale**2>(v.info?.max_output||8294400);
function vUpdate(){
 const c=v.clip,n=v.chosen.length,busy=vBusy(),same=v.scale===1;
 $("vDims").value=c?dims(c.width*v.scale,c.height*v.scale)+" px":"";
 all("[data-vscale]").forEach(b=>pressed(b,+b.dataset.vscale===v.scale));
 pressed($("vMulti"),v.multi);
 $("vMethods").classList.toggle("multi",v.multi);
 all("#vMethods .method").forEach(b=>pressed(b,v.chosen.includes(b.dataset.method)));
 $("vDescription").textContent=v.multi?"Chọn từ 2 cách. Hai cách AI dùng chung phần phóng, nên chạy cả hai chỉ lâu hơn một chút.":vMethods[v.chosen[0]][2];
 $("vMethodWrap").hidden=same;$("vStrengthWrap").hidden=!usesAI();$("vStrengthValue").value=$("vStrength").value+"%";
 all("#videoTab aside button:not(.head),#videoTab aside input,#vOpen,#vChoose,#vSample,#vSampleLight").forEach(el=>el.disabled=busy);
 if(same){$("vLight").checked=true;$("vLight").disabled=true}
 $("vLightNote").textContent=same?"Giữ nguyên kích thước, chỉ san đều độ sáng. Muốn phóng to thì chọn ×2 hoặc ×4.":"Bật khi độ sáng nhảy liên tục hoặc có sọc sáng tối chạy qua hình, như quay dưới đèn LED.";
 if(c){
  const s=vStart(),l=vLength(),end=Math.min(c.duration,s+l);
  $("vStartValue").value=clock(s);$("vLengthValue").value=l<60?comma(l)+" giây":clock(l);
  $("vWhole").textContent=c.duration<=vMost()?"Cả video":clock(vMost()).replace(/:.*/,"")+" phút đầu";
  $("vPart").textContent=Math.round((end-s)*c.fps)+" khung hình"+(v.info&&!vTooBig()?", chạy trên "+(same?"CPU":(v.info.gpu?"GPU ":"")+v.info.device)+".":".");
  $("vEstimate").textContent=v.info&&!vTooBig()?"Ước tính "+span(estimate())+"."+(estimate()>=300?" Giữ tab này mở; tab Ảnh phải đợi tới khi xong.":""):"";
 }
 const image=!!state.job,zero=usesAI()&&+$("vStrength").value===0;
 $("vAlert").hidden=!(vTooBig()||image||zero);$("vStaleNote").hidden=!vStale();
 $("vAlert").textContent=vTooBig()?(same?"Video quá lớn. Kết quả tối đa là 4K (3840 × 2160 px).":"Video quá lớn để phóng ×"+v.scale+". Kết quả tối đa là 4K, tức đầu vào tới "+(v.scale===2?"1920 × 1080":"960 × 540")+" px."):image?"Tab Ảnh đang xử lý. Hãy đợi xong rồi chạy video.":"Ở 0%, video được phóng mà không dùng AI.";
 const trying=phone.matches&&v.sample&&!v.multi,how=make("span",same||v.multi||trying?"":" bằng "+vMethods[v.chosen[0]][0]);how.className="far";
 $("vRunIcon").setAttribute("href","#i-"+(same?"sun":v.multi?"layers":vIcons[v.chosen[0]]||"frames"));
 $("vRunLabel").replaceChildren(trying?"Chạy thử clip mẫu":same?"Khử nhấp nháy":v.multi?"So sánh "+n+" cách":"Phóng ×"+v.scale,how);
 $("vRun").disabled=busy||!c||vTooBig()||image||!same&&v.multi&&n<2;
 $("vBench").disabled=busy||!c||image;
 $("vBenchInfo").textContent=same?"Lấy tối đa 48 khung"+(v.sample?" của bản mẫu sạch":" từ điểm bắt đầu")+", giả lập đèn nhấp nháy, khử rồi so với bản đầu. Nên chọn video có ánh sáng ổn định.":steady()?"Chỉ đo phần phóng. Muốn đo khử nhấp nháy, chọn Giữ 1×.":v.sample?"Làm xấu bản mẫu sạch, phóng lại rồi so với bản đó.":"Lấy tối đa 24 khung từ điểm bắt đầu, làm xấu, phóng lại rồi so với bản đầu. Nên chọn video nét.";
 for(const id of ["vPlay","vPrev","vNext","vTimeline","vSpeed","vMute"])$(id).disabled=!c||id==="vPlay"&&!v.playable&&!showing();
 $("vMute").hidden=!c?.audio;$("vMuteIcon").setAttribute("href",v.sound?"#i-sound":"#i-mute");
 $("vMute").setAttribute("aria-label",v.sound?"Tắt tiếng":"Bật tiếng");$("vMute").title=v.sound?"Tắt tiếng":"Bật tiếng";
 $("vSample").hidden=v.sample==="plain";$("vSampleLight").hidden=v.sample==="light";
 $("vTabNote").textContent=v.job?(v.percent==null?" · …":" · "+v.percent+"%"):"";
 viewUpdate(views.video);
}
for(const [id,[name,family,text]] of Object.entries(vMethods)){
 const b=make("button");b.className="method";b.dataset.method=id;b.title=text;
 b.innerHTML='<span class="mark">'+icon("ok")+'</span>'+icon(vIcons[id]);b.append(make("span",name),make("b",family));
 b.onclick=()=>{v.chosen=v.multi?(v.chosen.includes(id)?v.chosen.filter(m=>m!==id):[...v.chosen,id]):[id];vUpdate()};
 $("vMethods").append(b);
}
$("vMulti").onclick=()=>{v.multi=!v.multi;v.chosen=v.multi?Object.keys(vMethods):[v.chosen[0]||"vsr_fusion"];vUpdate()};
// At 1× the box is ticked and locked; leaving 1× brings back the user's own choice.
let lightChoice=false;
$("vLight").onchange=()=>{lightChoice=$("vLight").checked;vUpdate()};
all("[data-vscale]").forEach(b=>b.onclick=()=>{v.scale=+b.dataset.vscale;$("vLight").checked=lightChoice;vUpdate()});
$("vStrength").oninput=vUpdate;
const vMost=()=>v.info?.max_seconds||600;
const tenths=x=>Math.max(0,Math.floor(x*10+1e-6)/10);
// Both sliders move freely: the one being dragged shortens or shifts the other.
function part(e){
 const c=v.clip;if(!c)return;
 if(e?.target.id==="vStart"){if(vStart()+vLength()>c.duration)$("vLength").value=tenths(c.duration-vStart())}
 else if(vStart()+vLength()>c.duration)$("vStart").value=tenths(c.duration-vLength());
 v.frame=0;
 if(showing()||$("vFront").hidden===false)showSource();else{vPause();vUpdate();seek(0)}
}
$("vStart").oninput=$("vLength").oninput=part;
function seconds(text){
 // "1:30", "1:02:03", "90", "12,5 giây" or "2 phút"; NaN when it is none of these.
 const m=text.trim().replace(",",".").match(/^(?:(?:(\d+):)?(\d+):)?(\d+(?:\.\d+)?)\s*(?:s|giây|(phút|p))?$/i);
 return m?3600*(m[1]||0)+60*(m[2]||0)+m[3]*(m[4]?60:1):NaN;
}
for(const id of ["vStart","vLength"])$(id+"Value").onchange=e=>{
 const s=seconds(e.target.value);
 if(!v.clip||Number.isNaN(s))return vUpdate(); // puts the old value back
 $(id).value=s;part({target:$(id)}); // the slider keeps it within the clip
};
$("vWhole").onclick=()=>{$("vStart").value=0;$("vLength").value=$("vLength").max;part()};
function vDefaults(){
 Object.assign(v,vNew());$("vStrength").value=50;$("vLight").checked=lightChoice=false;
 if(v.clip){
  // Rounded up: the whole clip must not lose its last frames.
  const most=Math.min(vMost(),Math.max(.1,Math.ceil(v.clip.duration*10-1e-6)/10)),least=Math.min(1,most);
  Object.assign($("vLength"),{min:least,max:most,value:Math.min(5,most)});
  Object.assign($("vStart"),{max:tenths(v.clip.duration-least),value:0});
 }
}
$("vReset").onclick=()=>{vDefaults();vNotify();vZoom(0);part();vUpdate()};

// --- Opening ------------------------------------------------------------
async function answer(resp){
 const data=await resp.json().catch(()=>null);
 if(!resp.ok)throw Error(data?.error||(resp.status===413?"Video quá lớn (tối đa 512 MiB).":"Máy chủ báo lỗi "+resp.status+"."));
 return data;
}
const vError=e=>e instanceof TypeError?"Không kết nối được SR Lab. Kiểm tra cửa sổ SR Lab trên máy tính còn mở không.":e.message;
function vTake(clip,url,sample){
 dropResults();if(v.clip)URL.revokeObjectURL(v.clip.url);
 v.clip={...clip,url};v.sample=sample;v.frame=0;
 $("vFileName").textContent=clip.title;
 $("vFileMeta").textContent=[dims(clip.width,clip.height)+" px",comma(clip.fps,clip.fps%1?2:0)+" fps",clock(clip.duration),bytes(clip.size),clip.audio?"có tiếng":"không tiếng",clip.hdr&&"HDR "+clip.hdr+" → SDR"].filter(Boolean).map(together).join(" · ");
}
async function openVideo(file,light=false){
 if(vBusy())return;
 if(file&&tab!=="video")showTab("video",false);
 vNotify();vPause();v.opening=true;$("vProgress").hidden=false;$("vCancel").hidden=true;
 $("vProgressText").textContent=file?"Đang mở video…":"Đang tạo clip mẫu…";vBar(null);vUpdate();
 try{
  if(file&&file.size>512*1024*1024)throw Error("Video quá lớn (tối đa 512 MiB). Hãy cắt ngắn trước khi mở.");
  let clip;
  if(file){
   const body=new FormData();body.append("video",file);
   clip=await answer(await fetch("/api/video/open",{method:"POST",body}));
  }else{
   const body=new FormData();if(light)body.append("flicker","1");
   clip=await answer(await fetch("/api/video/sample",{method:"POST",body}));
  }
  const data=file||await fetch("/api/video/clip/"+clip.id+"/file").then(r=>r.blob());
  if(keep.note?.kind==="video")keepForget();
  vTake({...clip,name:file?file.name:light?"nasa-clip-nhap-nhay.mp4":"nasa-clip-mau.mp4",title:file?file.name:light?"NASA · Clip nhấp nháy":"NASA · Clip mẫu",size:data.size},URL.createObjectURL(data),file?"":light?"light":"plain");
  const mine={chosen:v.chosen,multi:v.multi,scale:light?1:v.scale},strength=$("vStrength").value,wanted=light||lightChoice;
  vDefaults();Object.assign(v,mine);$("vStrength").value=strength;$("vLight").checked=lightChoice=wanted;
  vZoom(0);await showSource();
 }catch(e){vNotify(vError(e))}
 finally{v.opening=false;$("vProgress").hidden=true;$("vCancel").hidden=false;vUpdate()}
}
$("vOpen").onclick=$("vChoose").onclick=()=>$("vFile").click();
$("vFile").onchange=e=>{if(e.target.files[0])openVideo(e.target.files[0]);e.target.value=""};
$("vSample").onclick=()=>openVideo();$("vSampleLight").onclick=()=>openVideo(null,true);

// --- Running ------------------------------------------------------------
function vBar(share){$("vMeter").hidden=share==null;$("vMeter").firstElementChild.style.width=100*(share||0)+"%"}
async function follow(id,label){
 let first=null,lost=0,part=0;
 for(;;){
  await new Promise(r=>setTimeout(r,400));
  let r,s;
  try{r=await reach("/api/video/job/"+id,{signal:AbortSignal.timeout?.(15000)});if(r.ok)s=await r.json();lost=0}
  catch(e){if(++lost>(remote?300:25))throw TypeError(e.message);if(lost===5)$("vProgressText").textContent="Mất kết nối, đang nối lại…";continue} // a long run should survive a phone that locks
  if(r.status===404)throw Error("SR Lab đã được mở lại nên lượt chạy này không còn. Hãy mở lại video rồi chạy lại.");
  if(!r.ok)await answer(r);
  if(s.state==="done")return s.result;
  if(s.state!=="running")throw Object.assign(Error(s.error),{stopped:s.state==="cancelled"});
  if(!s.total||!s.done)continue;
  const now=performance.now(),measuring=s.stage<s.stages;
  if(s.stage!==part){part=s.stage;first=null}
  // Preparing the model falls into the first frame, so timing starts after it.
  if(!first||first.done<2)first={done:s.done,at:now};
  const left=s.done>first.done+2?(now-first.at)/(s.done-first.done)*(s.total-s.done)/1000:0;
  v.percent=Math.round(100*s.done/s.total);vBar(s.done/s.total);$("vTabNote").textContent=" · "+v.percent+"%";
  $("vProgressText").textContent=(measuring?"Bước 1/2: đang đo độ sáng":(s.stages>1?"Bước 2/2: "+label.toLowerCase():label))+" "+v.percent+"% · khung "+s.done+"/"+s.total+(left>=3?" · còn "+span(left):"");
 }
}
async function vWork(path,values,label,finish,going){
 const id=going||crypto.randomUUID().replaceAll("-",""); // going: started before the phone threw the page away
 vNotify();vPause();v.job=id;v.percent=null;light(true);$("vProgress").hidden=false;$("vCancel").disabled=false;vBar(null);
 $("vProgressText").textContent=path==="run"&&steady()?"Đang đo độ sáng từng khung…":usesAI()?"Đang nạp mô hình AI…":label+"…";vUpdate();update();
 try{
  const body=new FormData();
  for(const [k,x] of Object.entries({id:v.clip.id,job:id,scale:v.scale,strength:+$("vStrength").value/100,start:vStart(),...values}))body.append(k,x);
  const mine=()=>path==="run"&&keepRun("video",{job:id,clip:v.clip,sample:v.sample,view:{scale:v.scale,chosen:v.chosen,multi:v.multi},ordered:values.methods.split(","),fields:Object.fromEntries(vFields.map(k=>[k,$(k).value])),light:$("vLight").checked,lightChoice});
  if(!going)await answer(await fetch("/api/video/"+path,{method:"POST",body}));
  mine(); // not before: a refused run must not take the place of the one going on
  const result=await follow(id,label);
  v.job=null;await display(()=>finish(result,id));if(path==="run")keepDone();
 }catch(e){vNotify(vError(e),e.stopped?"info":"error");if(keep.note?.job===id&&!(e instanceof TypeError||e.page))keepForget()}
 finally{light(false);v.job=null;v.percent=null;$("vProgress").hidden=true;loadInfo();vUpdate();update()}
}
const vShow=(scale,ordered)=>async(r,id)=>{
 // Played straight from the server: a long result would not fit in the page's memory.
 const files=new Map(["original",...ordered].map(name=>[name,{url:"/api/video/job/"+id+"/"+name+".mp4",size:r.items.find(i=>i.method===name)?.size}]));
 dropResults();v.outputs={...r,scale,files,key:vKey()};v.frame=0;
 for(const id of ["vBefore","vAfter"])$(id).replaceChildren(...[...files.keys()].map(k=>new Option(vName(k),k)));
 for(const m of ordered){
  const b=make("button",vName(m));b.dataset.result=m;b.append(make("small",bytes(files.get(m).size)));
  b.onclick=()=>vPair(showing()&&$("vBefore").value!==m?$("vBefore").value:"original",m);$("vChips").append(b);
 }
 $("vRunMeta").textContent="Xử lý "+r.frames+" khung trong "+(r.seconds>=90?comma(r.seconds/60)+" phút":comma(r.seconds)+" giây")+" bằng "+(r.device==="CPU"?"CPU":"GPU "+r.device)+"."+
  (r.flicker==null?"":r.flicker<.01?" Video gần như không nhấp nháy (độ sáng lệch trung bình "+comma(100*r.flicker)+"%), nên hầu như không có gì thay đổi.":" Đã san phần độ sáng nhấp nháy, trung bình "+comma(100*r.flicker)+"% mỗi khung.");
 await vPair("original",ordered[0]);
 if(phone.matches)openPanel(views.video,"");
 else if(tab==="video"&&matchMedia("(max-width:915px)").matches)$("vStage").scrollIntoView({block:"start",behavior:"smooth"});
};
$("vRun").onclick=()=>{
 if($("vRun").disabled)return;
 const scale=v.scale,ordered=scale===1?["deflicker"]:Object.keys(vMethods).filter(m=>v.chosen.includes(m));
 vWork("run",{length:vLength(),methods:ordered.join(","),deflicker:steady()?1:0},vDoing(scale),vShow(scale,ordered));
};
const vDoing=scale=>scale===1?"Đang khử nhấp nháy":"Đang phóng",vFields=["vStart","vLength","vStrength"];
async function recallVideo(n){
 // The run went on without the page: follow it, or show its result.
 keep.note=n;
 let r;
 for(let tries=1;!r;tries++){ // the phone may need a moment to connect again
  r=await reach("/api/video/job/"+n.job,{signal:AbortSignal.timeout?.(8000)}).catch(()=>null);
  if(!r&&tries>12)return "Chưa kết nối được SR Lab. Video của lượt trước vẫn được nhớ, hãy tải lại trang khi có mạng.";
  if(!r){notify("Đang nối lại với SR Lab…","info");await pause(1500)}
 }
 notify();
 const s=r.ok?await r.json():null;
 if(!s||!["running","done"].includes(s.state)){keepForget();return r.status===404?"SR Lab đã được mở lại nên lượt chạy video trước không còn. Hãy mở lại video rồi chạy lại.":s?.error?"Video của lượt trước: "+s.error:""}
 showTab("video",false);vTake(n.clip,"/api/video/clip/"+n.clip.id+"/file",n.sample);
 vDefaults();Object.assign(v,n.view);for(const k of vFields)$(k).value=n.fields[k];
 $("vLight").checked=n.light;lightChoice=n.lightChoice;
 v.opening=true;vUpdate();await showSource();v.opening=false; // nothing else may start meanwhile
 vWork("run",{methods:n.ordered.join(",")},vDoing(n.view.scale),vShow(n.view.scale,n.ordered),n.job);
 return "";
}
$("vBench").onclick=()=>{if(!$("vBench").disabled)vWork("benchmark",{},"Đang đo",showVideoReport)};
$("vCancel").onclick=()=>{
 if(!v.job)return;
 $("vCancel").disabled=true;$("vProgressText").textContent="Đang dừng…";
 const body=new FormData();body.append("job",v.job);navigator.sendBeacon("/api/cancel",body);
};
// A phone finds its run again when it is back (resume.js).
addEventListener("pagehide",()=>{if(v.job&&(keep.note?.job!==v.job||keep.note.done)){const body=new FormData();body.append("job",v.job);navigator.sendBeacon("/api/cancel",body)}});
addEventListener("beforeunload",e=>{if(v.job)e.preventDefault()});
let vCsvUrl;
function showVideoReport(r){
 const p=r.protocol;
 $("vProtocol").textContent=r.scale===1?"Lấy "+r.frames+" khung "+dims(r.reference.width,r.reference.height)+" px làm chuẩn"+(v.sample?" (bản sạch của clip mẫu)":"")+". Giả lập đèn điện 50 Hz với độ sáng dao động ±"+Math.round(100*p.lamp)+"%, phơi sáng lệch ngẫu nhiên σ="+Math.round(100*p.exposure_sigma)+"%, nhiễu σ="+comma(p.noise_sigma,0)+", nén H.264 CRF "+p.h264_crf+", rồi khử nhấp nháy.":"Lấy "+r.frames+" khung "+dims(r.reference.width,r.reference.height)+" px làm chuẩn"+(v.sample?" (bản sạch của clip mẫu)":"")+". Làm mờ σ="+comma(p.blur_sigma)+", thu nhỏ "+r.scale+" lần, thêm nhiễu σ="+comma(p.noise_sigma,0)+", nén H.264 CRF "+p.h264_crf+", rồi phóng lại từ "+dims(r.degraded.width,r.degraded.height)+" px. Độ mạnh AI "+Math.round(100*r.strength)+"%.";
 const best={psnr:Math.max(...r.items.map(i=>i.psnr??-1)),ssim:Math.max(...r.items.map(i=>i.ssim??-1)),flicker:Math.min(...r.items.map(i=>i.flicker))};
 const csv=["method,scale,strength,frames,reference_w,reference_h,degraded_w,degraded_h,noise_sigma,h264_crf,psnr_db,ssim,flicker"];
 $("vRows").replaceChildren(...r.items.map(i=>{
  const row=make("tr");row.append(make("td",i.method==="original"?"Trước khi khử":vName(i.method)));
  for(const [k,d] of [["psnr",2],["ssim",4],["flicker",2]]){const cell=make("td",i[k]==null?"—":i[k].toFixed(d));if(i[k]===best[k])cell.className="best";row.append(cell)}
  csv.push([i.method,r.scale,r.strength,r.frames,r.reference.width,r.reference.height,r.degraded.width,r.degraded.height,p.noise_sigma,p.h264_crf,i.psnr,i.ssim,i.flicker].join(","));
  return row;
 }));
 if(vCsvUrl)URL.revokeObjectURL(vCsvUrl);
 vCsvUrl=URL.createObjectURL(new Blob([csv.join("\r\n")],{type:"text/csv;charset=utf-8"}));$("vCsv").href=vCsvUrl;
 if(tab!=="video")showTab("video");
 $("vReport").showModal();
}

playIcon();vUpdate();
if(location.hash==="#video")showTab("video",false); // its sample opens once nothing is left to bring back (main.js)
