"use strict";
const $=id=>document.getElementById(id);
const all=selector=>Array.from(document.querySelectorAll(selector));
// In the order in which the page shows them.
const methods={
 auto:["Tự động","Đo ảnh rồi tự chọn cách","Đo sáng, hạt, độ mờ và vết nén rồi tự chọn cách hợp nhất. Có thể chọn nhầm, nên hãy xem lại kết quả ở 100%."],
 learned:["Phục hồi AI","Nhiều lỗi nhẹ","Cho ảnh nhỏ hoặc có nhiều lỗi nhẹ cùng lúc: hạt, vết nén, hơi mờ. AI có thể vẽ sai chữ nhỏ, tóc và họa tiết, nên hãy xem lại ở 100%."],
 ml_denoise:["Khử nhiễu AI","Ảnh nhiều hạt","Cho ảnh đêm hoặc ảnh có hạt rõ. Độ mạnh cao có thể làm mất tóc, vân vải và chữ nhỏ."],
 deblur:["Khử mờ","Mờ đều hoặc rung tay","Cho ảnh mờ đều hoặc rung tay theo một hướng. Chọn sai dạng mờ hoặc để quá mạnh sẽ sinh viền sáng, bóng đôi."],
 jpeg_ai:["Giảm nén AI","Ô vuông do nén","Cho ảnh thấy rõ ô vuông hoặc viền bẩn do nén JPEG mạnh. Chi tiết đã mất khi nén thì không lấy lại được."],
 shadows:["Nâng vùng tối","Mặt hoặc ảnh bị tối","Cho mặt ngược sáng hoặc cả ảnh thiếu sáng; chỗ đang sáng giữ nguyên, ảnh có hạt được khử hạt trước. Giảm Độ mạnh nếu ảnh nhạt đi."],
 letters:["Làm rõ chữ mờ","Màn hình, bảng, giấy","Cho ảnh chụp chữ bị mờ, không dùng cho ảnh người hay phong cảnh. Nét đã dính hẳn thì không lấy lại được: đừng dựa vào kết quả để đọc số hay tên."],
 tone:["Sáng & màu","Ảnh xỉn, nhạt màu","Cho ảnh đủ nét nhưng xỉn hoặc nhạt màu: chỉnh sáng, tương phản và màu, không làm nét hơn. Da người được tăng màu ít hơn, cảnh đêm gần như giữ nguyên."],
 portrait:["Chân dung","Giữ vân da","Cho ảnh người: giảm hạt nhẹ, làm rõ nét vừa phải, không dựng lại khuôn mặt. Giảm Độ mạnh nếu da bị mịn quá."],
 landscape:["Phong cảnh","Cây, nước, nhà cửa","Cho ảnh cây cối, sông hồ, nhà cửa: làm rõ đường viền và vân. Giảm Độ mạnh nếu thấy viền sáng hoặc bầu trời nổi hạt."],
 phone:["Ảnh điện thoại","Thiếu sáng, hạt nhẹ","Cho ảnh điện thoại thiếu sáng, có hạt nhẹ hoặc đã gửi qua ứng dụng chat. Hạt nhiều thì dùng Khử nhiễu AI."],
 denoise:["Khử nhiễu","Không dùng AI","Khử hạt và đốm màu, không dùng AI. Giảm Độ mạnh nếu mất chi tiết nhỏ."],
 deblock:["Giảm lỗi JPEG","Không dùng AI","Làm mềm đường ranh giữa các ô vuông do nén JPEG, không dùng AI. Không thấy rõ lưới ô vuông thì ảnh có thể không đổi."],
 detail:["Làm nét cạnh","Ảnh nhỏ, đã sạch","Cho ảnh đã sạch, chỉ muốn cạnh rõ hơn. Chỉ tăng tương phản quanh cạnh có sẵn, không dựng lại chi tiết đã mất."],
 restore:["Phục hồi kết hợp","Nhiều lỗi, không dùng AI","Giảm lỗi JPEG, khử nhiễu rồi khử mờ trong một lần chạy, không dùng AI. Chọn sai dạng mờ sẽ sinh viền sáng."],
 photo:["Ảnh tự nhiên","Sáng, màu, nét nhẹ","Chỉnh nhẹ sáng, màu và cạnh cho ảnh không có lỗi rõ. Không khử mờ, không lấy lại chi tiết đã mất."],
 face:["Khuôn mặt AI","Chi tiết do AI đoán","Làm rõ khuôn mặt nhỏ hoặc mờ. Chi tiết do AI đoán; màu mắt, tàn nhang, nốt ruồi có thể sai. Không dùng để nhận mặt."],
 sr_ai:["Phóng bằng AI","Đoán thêm nét","Đoán thêm cạnh và vân rồi sửa lại cho khớp ảnh gốc; khoảng 50% là cân bằng, 100% nét nhất. Chữ nhỏ và khuôn mặt có thể bị vẽ sai."],
 sr_text:["Chữ & tài liệu","Ảnh có chữ","Cho trang chữ, ảnh chụp màn hình, biển hiệu; khoảng 50% dễ đọc nhất. Vẫn có thể vẽ sai chữ: đừng dựa vào kết quả để đọc số hay tên."],
 sr_lanczos:["Lanczos","Không dùng AI","Phóng không dùng AI, nét hơn Bicubic một chút. Không thêm chi tiết mới, dùng để so sánh."],
 sr_bicubic:["Bicubic","Không dùng AI","Phóng không dùng AI, hơi mềm. Không thêm chi tiết mới, dùng làm mốc so sánh."]
};
const methodIcons={auto:"wand",learned:"spark",portrait:"person",landscape:"hills",phone:"phone",shadows:"half",tone:"sun",letters:"text",
 denoise:"grain",ml_denoise:"dots",deblock:"blocks",jpeg_ai:"grid",deblur:"focus",detail:"edges",restore:"layers",photo:"leaf",face:"face",
 sr_ai:"spark",sr_text:"text",sr_lanczos:"curve",sr_bicubic:"steps"};
const srMethods=["sr_ai","sr_text","sr_lanczos","sr_bicubic"],MAX_OUTPUT=40000000,SCREEN=3840;
const degradations={
 restore:[["noise","Nhiễu hạt"],["jpeg","Nén JPEG"],["blur","Mờ mềm"],["motion","Rung có hướng"],["mixed","Hỗn hợp"]],
 upscale:[["sr_clean","Chỉ thu nhỏ"],["sr_phone","Thu nhỏ + mờ, nhiễu, JPEG"]]
};
const presets=new Set(["auto","learned","ml_denoise","deblur","jpeg_ai","shadows","letters","tone","portrait"]); // always in sight, the rest is folded up
const gentle=new Set(["learned","shadows","tone","letters","portrait","landscape","phone"]); // Auto may only polish with these
const excludeBenchmark=new Set(["auto","shadows","tone","letters","portrait","landscape","phone","photo","detail","face"]);
const defaults=["learned","deblur","restore"];
const useCaseDefault=["auto"];
const state={scale:1,source:null,multi:false,chosen:[...useCaseDefault],zoom:0,moving:false,denoiseAuto:true,outputs:new Map(),job:null,reading:false,analyzing:false,analysis:null,srAnalysis:null,motionNote:"",active:null};
let sample,cleanSample,sampleName,reportUrl;
const isDemo=()=>!!sample&&[sample,cleanSample].includes(state.source?.file);
const usesBlur=()=>state.chosen.some(id=>id==="restore"||id==="deblur")||upscaling()&&$("first").value==="deblur";
// Step before enlarging: starting strength and what it is for.
const firstSteps={
 auto:[0,"Chỉ thêm bước khi thấy rõ ảnh bị rung, có hạt hoặc là ảnh chụp chữ bị mờ. Lỗi nhẹ hơn thì AI tự xử lý khi phóng."],
 "":[0,"Phóng thẳng từ ảnh gốc."],
 deblur:[75,"Cho ảnh rung tay. Khử vệt rung trên ảnh gốc rồi mới phóng."],
 letters:[55,"Cho ảnh chụp chữ bị mờ: màn hình, bảng, giấy. Tách các nét dính nhau rồi mới phóng."],
 ml_denoise:[50,"Cho ảnh nhiều hạt, nhất là khi Độ mạnh từ 70% trở xuống. Ảnh ít hạt thì bước này làm mất chi tiết."],
 jpeg_ai:[55,"Cho ảnh nén nặng, thấy rõ ô vuông. Cải thiện ít."]
};
const measuring=()=>state.chosen.filter(id=>!excludeBenchmark.has(id));
const upscaling=()=>state.scale!==1;
const denoised=()=>upscaling()?"sr_ai":"learned"; // the method that has the denoise slider
// What gets processed: the cut-out part, or the whole photo.
const input=()=>cropActive()?crop.box:state.source;
// Small photos look soft on a big screen: aim for a long side of about 2000 px.
const roomFor=s=>!s||isDemo()?1:Math.max(s.w,s.h)<=640?4:Math.max(s.w,s.h)<=1280?2:1;
// state.scale is a number or "4k", whose factor depends on the photo.
const factor=s=>state.scale==="4k"?SCREEN/Math.max(s.w,s.h):state.scale;
const outSize=s=>[s.w,s.h].map(n=>Math.floor(n*factor(s)+.5)); // same rounding as superres.py
const times=k=>"×"+k.toLocaleString("vi-VN",{maximumFractionDigits:2});
const sizeTag=()=>state.scale==="4k"?"4k":state.scale+"x";
function sizeProblem(){
 // Why this photo cannot be enlarged by the chosen amount; empty when it can.
 const s=input();if(!s||!upscaling())return"";
 const k=factor(s),[w,h]=outSize(s),cut=cropActive(),what=cut?"Phần trong khung":"Ảnh";
 if(state.scale==="4k"&&k<=1)return what+" đã đủ cỡ 4K (cạnh dài "+Math.max(s.w,s.h)+" px). Muốn lớn hơn, hãy chọn một hệ số phóng.";
 if(k>4)return what+" quá nhỏ để lên 4K: phóng ×4 vẫn chưa đủ. Hãy chọn ×4.";
 return w*h>MAX_OUTPUT?what+" quá lớn để phóng "+times(k)+". Giới hạn đầu vào là "+(Math.floor(MAX_OUTPUT/k**2/1e5)/10).toLocaleString("vi-VN")+" MP."+(cut?" Hãy thu nhỏ khung.":batch.items.length?"":" Dùng Cắt khung để phóng riêng một phần ảnh."):"";
}
const settings=()=>({scale:state.scale,strength:+$("strength").value/100,film:+$("filmAmount").value/100,denoise:state.denoiseAuto?"auto":+$("denoise").value/100,blur:+$("blur").value,motion:usesBlur()&&state.moving?+$("motion").value:0,angle:usesBlur()&&state.moving?+$("angle").value:0,...(upscaling()?{first:$("first").value,first_strength:+$("firstStrength").value/100}:{})});
const make=(tag,txt)=>{const node=document.createElement(tag);if(txt!=null)node.textContent=txt;return node};
const icon=name=>'<svg><use href="#i-'+name+'"/></svg>'; // drawn in index.html
// Phones: smaller files, and a share sheet that can save to the photo library. Sharing needs HTTPS.
const touch=matchMedia("(pointer:coarse)").matches;
const canShare=touch&&!!navigator.canShare?.({files:[new File(["0"],"a.jpg",{type:"image/jpeg"})]});
const remote=!["localhost","127.0.0.1"].includes(location.hostname);
if(touch)$("format").value="jpg";
$("share").hidden=!canShare;
const baseName=()=>state.source?.origin?"Bước trước":"Ảnh gốc";
const dims=(w,h)=>w+" × "+h;
const bytes=n=>n<1048576?Math.max(1,Math.round(n/1024))+" KiB":(n/1048576).toFixed(1)+" MiB";
const took=n=>n>=60000?comma(n/60000)+" phút":n<100?"dưới 0,1 giây":comma(n/1000)+" giây";
const together=text=>text.replaceAll(" ","\u00a0"); // a line does not end between a number and its unit
const pressed=(node,value)=>node.setAttribute("aria-pressed",String(value));
const busy=()=>!!state.job||state.reading||state.analyzing;
// The result on screen was made with other settings than the ones now chosen.
const stale=()=>!!state.active&&state.outputs.get(state.active).key!==batchKey();
// A folded part of the settings. On a phone its contents are always there (style.css).
function unfold(part,on){part.classList.toggle("open",on);part.firstElementChild.setAttribute("aria-expanded",String(on))}
all(".fold>.head").forEach(b=>b.onclick=()=>unfold(b.parentElement,b.getAttribute("aria-expanded")!=="true"));
// The desktop's button for the whole original; on a touch screen a finger is held instead (phone.js).
function peekButton(stage,button,sides){
 button.onclick=()=>{const on=!stage.dataset.peek;stage.dataset.peek=on?(sides()[1]==="original"?"right":"left"):"";pressed(button,on)};
 return ()=>{stage.dataset.peek="";pressed(button,false);button.disabled=!sides().includes("original")};
}
const unpeek=peekButton($("stage"),$("peek"),()=>[$("before").value,$("after").value]);
function tell(box,msg,kind="error"){
 // "info": something happened as asked. "warn": worth knowing before going on. "error": it did not work.
 box.dataset.kind=kind;box.setAttribute("role",kind==="error"?"alert":"status");box.querySelector("use").setAttribute("href","#i-"+kind);
 box.hidden=!msg;box.querySelector("span").textContent=msg||"";if(msg)box.scrollIntoView({block:"nearest"});
}
const notify=(msg,kind)=>tell($("notice"),msg,kind);
$("dismiss").onclick=()=>notify();
all("[data-close]").forEach(b=>b.onclick=()=>b.closest("dialog").close());
async function sampleFile(){
 // Generate the teaching input only. User files go straight to the native API.
 const img=new Image();img.src="/api/sample";await img.decode();
 const c=make("canvas"),x=c.getContext("2d",{willReadFrequently:true});
 c.width=Math.min(img.naturalWidth,480);c.height=Math.min(img.naturalHeight,344);
 // 1:1 crop with no interpolation or scaling.
 x.drawImage(img,-Math.floor((img.naturalWidth-c.width)/2),0);
 const asFile=name=>new Promise((resolve,reject)=>c.toBlob(blob=>blob?resolve(new File([blob],name,{type:"image/png"})):reject(Error("PNG")),"image/png"));
 cleanSample=await asFile("nasa-reference.png");
 const pixels=x.getImageData(0,0,c.width,c.height);
 let seed=913;
 function rnd(){seed=(Math.imul(1664525,seed)+1013904223)>>>0;return (seed+.5)/4294967296}
 for(let i=0;i<pixels.data.length;i++)if(i%4!==3){
  const v=Math.sqrt(-2*Math.log(rnd()))*Math.cos(2*Math.PI*rnd());
  pixels.data[i]+=v*15;
 }
 x.putImageData(pixels,0,0);
 return asFile("nasa-noise.png");
}
function releaseResults(){
 for(const value of state.outputs.values())URL.revokeObjectURL(value.url);
 state.outputs.clear();state.active=null;
 $("badges").hidden=$("splitbox").hidden=$("results").hidden=$("comparebar").hidden=$("tip").hidden=$("front").hidden=$("line").hidden=$("split").hidden=true;unpeek();
 $("idle").hidden=false;$("leftImg").removeAttribute("src");$("download").removeAttribute("href");
 $("split").value=500;splitMoved();
 if(state.source){
  displayImage($("rightImg"),"original");
  $("hint").textContent=isDemo()?(state.source.file===sample?"Ảnh mẫu của NASA, đã thêm hạt để thử. Bấm chạy rồi kéo vạch trên ảnh để so trước và sau.":"Ảnh mẫu chưa thêm hạt, dùng làm chuẩn khi đo chất lượng. Bấm Xem mẫu có hạt để thử khử nhiễu."):"Nhận PNG, JPG, HEIC, WebP và BMP. Giữ 1× để sửa lỗi ở cỡ gốc, hoặc chọn một mức phóng để ảnh lớn hơn.";
 }
 fit();
}
// Shared by the Photo and Video tabs: el is the scrolling frame, board the picture inside it.
function placeSplit(el,board,box,split){
 const pct=split.value/10;
 split.setAttribute("aria-valuetext","Bên trái "+Math.round(pct)+"%");
 if(box.hidden)return;
 // The visible image, not the full image, owns the slider. This avoids losing
 // the divider outside the frame while panning a large photo at 100% or more.
 const rect=el.getBoundingClientRect(),pic=board.getBoundingClientRect(),stretch=pic.width/board.offsetWidth||1; // a pinch in progress stretches the board
 const l=Math.max(0,pic.left-rect.left),t=Math.max(0,pic.top-rect.top);
 const w=Math.max(0,Math.min(el.clientWidth,pic.right-rect.left)-l);
 const h=Math.max(0,Math.min(el.clientHeight,pic.bottom-rect.top)-t);
 Object.assign(box.style,{left:l+"px",top:t+"px",width:w+"px",height:h+"px"});
 box.style.setProperty("--at",pct+"%");
 board.style.setProperty("--at",Math.max(0,rect.left+l-pic.left+w*pct/100)/stretch+"px");
}
const splitMoved=()=>placeSplit($("scroll"),$("board"),$("splitbox"),$("split"));
function fitScale(el,w,h){
 const pad=parseFloat(getComputedStyle(el).paddingLeft);
 return Math.min((el.clientWidth-2*pad-1)/w,(el.clientHeight-2*pad-1)/h);
}
function sizeBoard(el,board,w,h,z){
 board.style.transform="";
 board.style.width=Math.max(1,Math.round(w*z))+"px";board.style.height=Math.max(1,Math.round(h*z))+"px";
 el.classList.toggle("pannable",el.scrollWidth>el.clientWidth||el.scrollHeight>el.clientHeight);
}
function keepSpot(el,board,resize,at){
 // Keep one spot where it is on screen, the middle of the view unless given, so 200% → 400% stays on the same face.
 const view=el.getBoundingClientRect(),[x,y]=at||[view.left+el.clientWidth/2,view.top+el.clientHeight/2];
 const share=(p,from,size)=>size?Math.min(1,Math.max(0,(p-from)/size)):.5;
 let p=board.getBoundingClientRect();const u=share(x,p.left,p.width),v=share(y,p.top,p.height);
 resize();p=board.getBoundingClientRect();
 el.scrollLeft+=p.left+u*p.width-x;el.scrollTop+=p.top+v*p.height-y;
}
$("scroll").addEventListener("scroll",splitMoved,{passive:true});
// On touch screens phone.js handles fingers and pens; the mouse stays here.
const byTouch=e=>touch&&e.pointerType!=="mouse"||e.pointerType==="touch";
$("line").onpointerdown=e=>{if(e.button===0&&!(touch&&byTouch(e)))$("line").setPointerCapture(e.pointerId)};
$("line").onpointermove=e=>{
 if(!$("line").hasPointerCapture(e.pointerId))return;
 const box=$("splitbox").getBoundingClientRect();
 $("split").value=Math.round(1000*(e.clientX-box.left)/Math.max(1,box.width));splitMoved();
};
let drag;
$("scroll").onpointerdown=e=>{
 if(byTouch(e)||e.button!==0||!$("scroll").classList.contains("pannable"))return;
 const el=$("scroll");drag=[e.clientX+el.scrollLeft,e.clientY+el.scrollTop];el.setPointerCapture(e.pointerId);el.classList.add("panning");
};
$("scroll").onpointermove=e=>{
 const el=$("scroll");
 if(!drag||!el.hasPointerCapture(e.pointerId))return;
 el.scrollLeft=drag[0]-e.clientX;el.scrollTop=drag[1]-e.clientY;
};
$("scroll").onlostpointercapture=()=>{drag=null;$("scroll").classList.remove("panning")};
$("split").oninput=splitMoved;
// Pixels of the picture on the board: the photo, or the result once there is one.
const boardSize=()=>state.outputs.size?outSize(input()):[state.source.w,state.source.h];
function fit(){
 const src=state.source;if(!src)return;
 areaView();cropView();
 const size=boardSize();sizeBoard($("scroll"),$("board"),...size,state.zoom||fitScale($("scroll"),...size));splitMoved();
}
new ResizeObserver(fit).observe($("stage"));
function zoom(z,at){
 state.zoom=z;all("[data-zoom]").forEach(b=>pressed(b,+b.dataset.zoom===z));
 keepSpot($("scroll"),$("board"),fit,at);splitMoved();viewUpdate(views.photo);
}
all("[data-zoom]").forEach(b=>b.onclick=()=>zoom(+b.dataset.zoom));
function displayImage(img,key){
 const original=key==="original",item=original?state.source:state.outputs.get(key);
 img.src=item.url;img.alt=original?baseName():methods[key][0]+" "+(state.scale==="4k"?"vừa 4K":times(state.scale));
 img.style.imageRendering="auto";cropShow(img,original);
}
function runText(){
 // Says what the click does. A phone has two buttons beside each other, so less fits there.
 const id=state.chosen[0],again=state.outputs.has(id),short=phone.matches;
 if(state.multi)return "So sánh "+state.chosen.length+" cách";
 if(short&&isDemo())return "Chạy thử ảnh mẫu";
 if(batch.items.length)return short?"Thử ảnh này":"Thử trên ảnh đang xem";
 if(upscaling())return "Phóng "+(again?"lại ":"")+(state.scale==="4k"?"vừa 4K":times(state.scale))+(short?"":" bằng "+({sr_ai:"AI",sr_text:"AI giữ nét chữ"}[id]||methods[id][0]));
 return again?"Chạy lại"+(short?"":" "+methods[id][0]):"Chạy "+methods[id][0];
}
function update(){
 const s=input(),n=state.chosen.length,skip=state.chosen.filter(k=>excludeBenchmark.has(k));
 const problem=sizeProblem();
 $("dims").value=s&&!(problem&&state.scale==="4k")?dims(...outSize(s))+" px"+(state.scale==="4k"?" ("+times(factor(s))+")":""):"";
 all("[data-scale]").forEach(b=>pressed(b,b.dataset.scale===String(state.scale)));
 $("methods").hidden=$("advanced").hidden=$("advancedMethods").hidden=upscaling();$("srMethods").hidden=!upscaling();
 $("strengthWrap").hidden=upscaling()&&!["sr_ai","sr_text"].some(k=>state.chosen.includes(k));
 $("strengthNote").hidden=upscaling()||!state.chosen.includes("face")||+$("strength").value<=55;
 const room=roomFor(s);$("sizeHint").hidden=upscaling()||room===1;
 $("sizeHint").firstChild.textContent=(cropActive()?"Phần trong khung":"Ảnh này")+" khá nhỏ. Phóng ×"+room+" để xem rõ hơn trên màn hình lớn.";$("sizeHint").lastChild.textContent="Phóng ×"+room;
 pressed($("denoiseAuto"),state.denoiseAuto);$("denoiseWrap").classList.toggle("auto",state.denoiseAuto);
 $("denoiseNote").textContent=(state.multi?"Chỉ dùng cho "+methods[denoised()][0]+". ":"")+(state.denoiseAuto?(upscaling()&&s&&factor(s)>2?"Phóng trên ×2 thì luôn chọn 100%, vì cho kết quả sát ảnh thật hơn.":"Đo hạt, độ mờ và vân của từng ảnh rồi chọn mức.")+" Kéo thanh để tự chỉnh.":upscaling()?"Ảnh nhiều nhiễu: để 100%. Ảnh sạch mà lông, vải, cỏ bị mịn quá: kéo về 0–25%.":"Ảnh mờ, hoặc vừa nhiễu vừa nén: để 100%. Ảnh khá sạch hay chỉ bị nén JPEG: kéo về 0–25% để ít mất vân mờ.");
 $("denoiseWrap").hidden=!state.chosen.includes(denoised());
 pressed($("multi"),state.multi);
 for(const area of ["methods","advancedMethods","srMethods"])$(area).classList.toggle("multi",state.multi);
 all("#photoTab .method").forEach(b=>pressed(b,state.chosen.includes(b.dataset.method)));
 const others=state.chosen.filter(k=>!presets.has(k)),film=+$("filmAmount").value;
 $("advancedStatus").textContent=others.length===1?methods[others[0]][0]:others.length?others.length+" cách đang chọn":$("advancedMethods").children.length+" cách";
 $("fileStatus").textContent=$("format").value.toUpperCase()+(film?" · hạt phim":"");
 $("recommend").hidden=state.multi||!upscaling()&&!state.chosen.includes("auto");
 $("analysis").textContent=state.analyzing?"Đang đo ảnh…":(upscaling()?state.srAnalysis:state.analysis)||"Xem ảnh có lỗi gì và nên dùng cách nào, chưa sửa ảnh.";
 $("description").textContent=state.multi?"Chọn từ 2 cách. Mỗi cách chạy riêng trên cùng ảnh gốc.":methods[state.chosen[0]][2];
 $("firstWrap").hidden=!upscaling();$("firstNote").textContent=firstSteps[$("first").value][1];
 $("firstStrengthWrap").hidden=!firstSteps[$("first").value][0];
 $("blurTools").hidden=!usesBlur();
 pressed($("gaussian"),!state.moving);pressed($("directional"),state.moving);
 $("gaussianParams").hidden=state.moving;$("motionParams").hidden=!state.moving;
 $("blurHelp").textContent=state.moving?"Đặt góc theo vệt nhòe: 0° ngang, 90° dọc. Thấy bóng đôi thì rút ngắn vệt.":"Dùng khi cạnh nhòe đều mọi phía. Bắt đầu với 1,2 px; thấy quầng sáng thì giảm Độ mờ hoặc Độ mạnh.";
 for(const k of ["strength","denoise","firstStrength"])$(k+"Value").value=$(k).value+"%";
 $("filmValue").value=film?film+"%":"Tắt";
 if(state.denoiseAuto)$("denoiseValue").value="";
 $("blurValue").value=(+$("blur").value).toLocaleString("vi-VN",{minimumFractionDigits:1})+" px";
 $("motionValue").value=$("motion").value+" px";$("angleValue").value=$("angle").value+"°";
 $("runIcon").setAttribute("href","#i-"+(state.multi?"layers":methodIcons[state.chosen[0]]||"wand"));
 $("runLabel").textContent=runText();
 $("toggleSample").textContent=!isDemo()?"Thử ảnh mẫu":state.source.file===sample?"Xem mẫu sạch":"Xem mẫu có hạt";
 all("#photoTab aside button:not(.head),#photoTab aside input,#photoTab aside select,#areaBar button,#areaBar input,#cropBar button,#open,#choose,#toggleSample,#goBack,#tip button").forEach(el=>el.disabled=busy());
 $("toggleSample").hidden=!sample;
 const held=videoRunning();
 $("analyze").disabled=$("findMotion").disabled=busy()||held||!s;
 $("motionNote").textContent=state.motionNote;
 const blocked=busy()||held||!s||(state.multi&&n<2)||!!problem;
 $("run").disabled=blocked||areaActive()&&!area.share;
 const tooLarge=s&&s.w*s.h>4000000;
 $("bench").disabled=blocked||!measuring().length||tooLarge;
 $("degradation").disabled=$("bench").disabled;
 $("benchInfo").textContent=problem?"":tooLarge?"Chỉ đo được ảnh tối đa 4 MP. "+(cropActive()?"Phần trong khung":"Ảnh này")+" vẫn xử lý được.":!measuring().length?"Cách đang chọn không đo bằng điểm được. Hãy chọn một cách khử nhiễu, khử mờ, giảm nén, Phục hồi AI hoặc Phục hồi kết hợp.":upscaling()?"Thu nhỏ "+(cropActive()?"phần trong khung":isDemo()?"mẫu sạch":"ảnh này")+" "+(s?times(factor(s)).slice(1)+" lần":"")+", phóng lại rồi so với bản đầy đủ. Bicubic luôn là mốc."+($("first").value?" Không đo bước trước khi phóng.":""):(isDemo()?"Làm hỏng ảnh mẫu sạch, phục hồi rồi so với bản sạch.":"Làm hỏng ảnh này, phục hồi rồi so với bản đang mở, nên hãy chọn ảnh nét và sạch.")+(skip.length?" Cách nào không đo được thì bỏ qua.":"")+(areaActive()?" Đo trên cả ảnh.":cropActive()?" Chỉ đo phần trong khung.":"");
 const zero=+$("strength").value===0&&!$("strengthWrap").hidden;
 $("frameAlert").hidden=!zero&&!problem&&!held;$("staleNote").hidden=!stale();
 batchUpdate();areaUpdate();cropView();mapUpdate();viewUpdate(views.photo);
 $("frameAlert").textContent=held?"Tab Video đang xử lý. Hãy đợi xong hoặc bấm Dừng ở tab đó.":problem?problem:upscaling()?"Ở 0%, bước phóng không dùng AI.":"Ở 0%, cách đang chọn không sửa gì trên ảnh.";
}
// What read_image in app.py makes of a photo above the limit.
function sizeFor(w,h){const fit=Math.min(1,Math.sqrt(16000000/(w*h)),16000/Math.max(w,h));return [w,h].map(n=>Math.max(1,Math.trunc(n*fit)))}
async function load(file,force,from){
 if(!file||(busy()&&!force))return;
 notify();state.reading=true;update();
 let url;
 try{
  if(file.size>=64*1024*1024)throw Error("Tệp quá lớn. Mỗi ảnh phải dưới 64 MiB.");
  // Browsers cannot show HEIC, and Windows often reports no type for it.
  const heic=/^image\/hei[cf]/.test(file.type)||/\.hei[cf]$/i.test(file.name);
  if(/dng/i.test(file.type)||/\.dng$/i.test(file.name))throw Error("Chưa mở được ảnh RAW (DNG). Khi chọn ảnh trên iPhone, đổi Định dạng trong mục Tùy chọn thành Tương thích nhất.");
  if(!heic&&file.type&&!["image/jpeg","image/png","image/webp","image/bmp","image/x-ms-bmp"].includes(file.type))throw Error("Hãy chọn ảnh PNG, JPG, HEIC, WebP hoặc BMP.");
  const show=async pic=>{if(url)URL.revokeObjectURL(url);url=URL.createObjectURL(pic);const img=new Image();img.src=url;await img.decode();return [img.naturalWidth,img.naturalHeight]};
  // A copy for the screen only. What gets processed is always the file itself, so that a phone
  // sends the 2 MB it has and not the 14 MB that the same photo takes as PNG.
  const preview=async()=>{
   $("fileMeta").textContent="Đang mở ảnh…";shrink=true;
   const body=new FormData();body.append("image",file);body.append("format","jpg");
   const resp=await fetch("/api/open",{method:"POST",body});
   if(!resp.ok)throw Error((await resp.json().catch(()=>null))?.error||"Không mở được ảnh này.");
   return show(await resp.blob());
  };
  let shrink=false,[w,h]=await show(file).catch(e=>{if(!heic)throw e;return preview()}); // Safari shows HEIC by itself
  if(w*h>16000000||Math.max(w,h)>16000){
   const before=dims(w,h);shrink=true;
   [w,h]=w*h>25000000?await preview():sizeFor(w,h); // the screen copy also spares the phone's memory
   notify("Ảnh "+before+" px lớn hơn 16 MP nên được thu nhỏ về "+dims(w,h)+" px để xử lý. Tệp gốc không đổi.","warn");
  }
  if(!force&&keep.note?.kind!=="video")keepForget(); // a video goes on while photos are looked at
  if(state.source)URL.revokeObjectURL(state.source.url);
  state.source={file,url,w,h,shrink,...from};if(from&&!cropActive())area.image=area.loading=null;else areaClear();cropClear();url=null;batch.shown=null;state.analysis=state.srAnalysis=null;state.motionNote="";
  $("fileName").textContent=file===sample?"NASA · Mẫu có hạt":file===cleanSample?"NASA · Mẫu sạch":file.name;
  $("fileMeta").textContent=dims(w,h)+" px · "+bytes(file.size)+(from?" · đã chỉnh "+from.steps+" bước":"");
  releaseResults();zoom(0);
  return true;
 }catch(e){if(url)URL.revokeObjectURL(url);notify(e.name==="EncodingError"?"Không mở được ảnh này. Tệp có thể bị hỏng, hãy thử ảnh khác.":e.message);if(state.source)$("fileMeta").textContent=dims(state.source.w,state.source.h)+" px · "+bytes(state.source.file.size)}
 finally{state.reading=false;update()}
}
$("open").onclick=$("choose").onclick=()=>$("file").click();
$("file").onchange=e=>{openFiles(e.target.files);e.target.value=""};
$("toggleSample").onclick=()=>load(state.source?.file===sample?cleanSample:sample);
document.addEventListener("paste",e=>{openFiles(e.clipboardData.files)});
const isVideo=f=>/^video\//.test(f.type)||/\.(mp4|mov|m4v|mkv|webm|avi|3gp|mts|m2ts|ts|flv|wmv|mpe?g)$/i.test(f.name);
function openFile(file){
 if(!file)return;
 if(isVideo(file))openVideo(file);else{if(tab!=="photo")showTab("photo");load(file)}
}
const veil=on=>{$("veil").hidden=$("vVeil").hidden=!on};
let depth=0;
document.addEventListener("dragenter",e=>{e.preventDefault();if(!(tab==="video"?vBusy():busy())&&e.dataTransfer.types.includes("Files")){depth++;veil(true)}});
document.addEventListener("dragover",e=>e.preventDefault());
document.addEventListener("dragleave",()=>{depth=Math.max(0,depth-1);if(!depth)veil(false)});
document.addEventListener("drop",e=>{e.preventDefault();depth=0;veil(false);openFiles(e.dataTransfer.files)});
for(const [id,[name,family]] of Object.entries(methods)){
 const b=make("button");b.className="method";b.dataset.method=id;b.title=methods[id][2];
 b.innerHTML='<span class="mark">'+icon("ok")+'</span>'+icon(methodIcons[id]);
 b.append(make("span",name),make("b",family));
 b.onclick=()=>{
  if(state.multi)state.chosen=state.chosen.includes(id)?state.chosen.filter(m=>m!==id):[...state.chosen,id];else state.chosen=[id];
  if(!state.multi&&!upscaling())$("degradation").value=({auto:"noise",learned:"mixed",portrait:"noise",shadows:"noise",tone:"noise",letters:"blur",landscape:"blur",phone:"jpeg",jpeg_ai:"jpeg",denoise:"noise",ml_denoise:"noise",deblock:"jpeg",deblur:state.moving?"motion":"blur",restore:"mixed",photo:"noise",face:"blur"})[id]||$("degradation").value;
  update();
 };
 $(srMethods.includes(id)?"srMethods":presets.has(id)?"methods":"advancedMethods").append(b);
}
$("multi").onclick=()=>{
 if(state.multi){state.multi=false;state.chosen=[state.chosen[0]||"auto"];update();return}
 state.multi=true;if(upscaling()){state.chosen=[...srMethods];update();return}
 state.chosen=[...new Set([...state.chosen.filter(k=>k!=="auto"),...defaults])];$("degradation").value="mixed";unfold($("advanced"),true);update();
};
function fillDegradations(){
 $("degradation").replaceChildren(...degradations[upscaling()?"upscale":"restore"].map(([value,text])=>new Option(text,value)));
}
function setScale(scale){
 if(scale===state.scale)return;
 const switched=(scale!==1)!==upscaling();
 releaseResults();state.scale=scale;
 if(switched){state.chosen=scale!==1?(state.multi?[...srMethods]:["sr_ai"]):(state.multi?[...defaults]:[...useCaseDefault]);fillDegradations()}
 notify();fit();update();
}
all("[data-scale]").forEach(b=>b.onclick=()=>setScale(+b.dataset.scale||b.dataset.scale));
fillDegradations();
function parameterChange(){notify();update()} // the result stays, marked as made before the change
function startOver(){releaseResults();parameterChange()} // it would have another size or show another part of the photo
function motionMode(moving){
 if(state.moving===moving)return;
 state.moving=moving;if(!upscaling())$("degradation").value=moving?"motion":"blur";parameterChange();
}
$("gaussian").onclick=()=>motionMode(false);
$("directional").onclick=()=>motionMode(true);
for(const k of ["strength","firstStrength","filmAmount","angle","motion","blur"])$(k).oninput=parameterChange;
$("denoise").oninput=()=>{state.denoiseAuto=false;parameterChange()};
$("denoiseAuto").onclick=()=>{state.denoiseAuto=!state.denoiseAuto;parameterChange()};
$("sizeHint").lastChild.onclick=()=>setScale(roomFor(input()));
$("first").onchange=()=>{
 const step=$("first").value;
 $("firstStrength").value=firstSteps[step][0];
 if(step==="deblur")state.moving=true; // AI already copes with soft blur, not with shake
 parameterChange();
};
$("reset").onclick=()=>{
 state.scale=1;fillDegradations();
 state.chosen=[...useCaseDefault];state.multi=false;state.moving=false;state.denoiseAuto=true;state.analysis=state.srAnalysis=null;state.motionNote="";unfold($("advanced"),area.on=false);areaClear();cropClear();
 for(const [key,value] of Object.entries({strength:55,filmAmount:0,denoise:100,first:"auto",firstStrength:75,angle:0,motion:9,blur:1.2,degradation:"noise"}))$(key).value=value;
 notify();releaseResults();zoom(0);update();
};
function pair(a,b){
 $("before").value=a;$("after").value=b;
 $("badges").hidden=$("splitbox").hidden=false;unpeek();
 for(const [node,id,other,side] of [[$("leftBadge"),a,b,"Trái"],[$("rightBadge"),b,a,"Phải"]]){
  node.dataset.kind=id==="original"?"before":other==="original"?"after":"method";
  node.replaceChildren(id==="original"?"Trước":other==="original"?"Sau":phone.matches?methods[id][0]:side,make("i"," · "+(id==="original"?baseName():methods[id][0])));
 }
 displayImage($("leftImg"),a);displayImage($("rightImg"),b);
 state.active=b==="original"?a:b;
 const active=state.outputs.get(state.active),name=methods[state.active][0];
 $("download").href=active.url;
 // A transparent photo comes back as PNG even when JPG is selected.
 const type=(active.name?/\.jpg$/.test(active.name):active.blob.type==="image/jpeg")?"JPG":"PNG";$("downloadType").textContent=type;
 $("download").download=active.name||state.source.file.name.replace(/\.[^.]+$/,"")+"-"+state.active+(active.area?"-vung":active.cut?"-cat":"")+"-"+sizeTag()+"."+type.toLowerCase();
 $("download").title="Tải "+type+" · "+name;$("download").setAttribute("aria-label",$("download").title);
 $("resultMeta").replaceChildren(make("b",(active.before?active.before+" → ":"")+(active.detail?(phone.matches?"Đã chọn ":"Tự động đã chọn ")+active.detail:name)+(active.area?" trong vùng tô":active.cut?" trong khung cắt":""))," ",make("span",[
  active.strength!=null&&"Mức "+Math.round(100*active.strength)+"%",active.level&&"khử nhiễu "+Math.round(100*active.level)+"%",active.noFirst&&"không cần bước trước khi phóng",
  active.faces===0?"không thấy khuôn mặt phù hợp":active.faces>0&&active.faces+" khuôn mặt",active.film&&"hạt phim "+active.film+"%",
  dims(active.w,active.h)+" px",bytes(active.size),took(active.ms)].filter(Boolean).map(together).join(" · ")));
 if(active.faces===0)notify(NO_FACE,"info");else if($("noticeText").textContent===NO_FACE)notify();
 all("#chips button").forEach(b=>pressed(b,b.dataset.result===state.active));
 // Auto only polishes a photo without a clear fault. Say so, or it looks as if nothing ran.
 const little=state.active==="auto"&&gentle.has(active.picked)&&active.changed!=null&&active.changed<(active.picked==="tone"?LITTLE_TONE:LITTLE),double=state.source&&input().w*input().h*4<=MAX_OUTPUT;
 $("tip").hidden=!little;$("tipSize").hidden=!double;
 if(little){
  const share=make("span",": "+(active.changed<.005?"gần như không điểm ảnh nào":"khoảng "+Math.round(100*active.changed)+"% ảnh")+" đổi đủ để mắt nhận ra");share.className="far";
  $("tip").firstChild.replaceChildren("Ảnh không có lỗi rõ nên Tự động chỉ chỉnh rất nhẹ",share,".");
 }
 fit();
 mapUpdate();
}
function result(key){
 const keys=["original",...state.outputs.keys()];
 for(const id of ["before","after"]){
  $(id).replaceChildren();
  for(const k of keys)$(id).add(new Option(k==="original"?baseName():methods[k][0],k));
 }
 $("chips").replaceChildren();
 for(const [id,item] of state.outputs){
  const b=make("button",methods[id][0]);b.dataset.result=id;b.append(make("small",took(item.ms)));
  b.onclick=()=>pair($("before").value===id?"original":$("before").value,id);
  $("chips").append(b);
 }
 $("results").hidden=state.outputs.size<2;$("comparebar").hidden=$("front").hidden=$("line").hidden=$("split").hidden=false;
 $("idle").hidden=true;pair("original",key);
}
$("before").onchange=()=>{const a=$("before").value,b=$("after").value;pair(a,a===b?(a==="original"?state.outputs.keys().next().value:"original"):b)};
$("after").onchange=()=>{const a=$("before").value,b=$("after").value;pair(a===b?(b==="original"?state.outputs.keys().next().value:"original"):a,b)};
$("swap").onclick=()=>pair($("after").value,$("before").value);
$("share").onclick=async()=>{
 const item=state.outputs.get(state.active),name=$("download").download;if(!item)return;
 try{
  // Sharing must follow the tap at once, so only photos of a list, kept on the server, are fetched here.
  if(!item.blob){const r=await fetch(item.url);if(!r.ok)throw Error(r.status);item.blob=await r.blob()}
  await navigator.share({files:[new File([item.blob],name,{type:item.blob.type})]});
 }catch(e){
  if(e.name==="NotAllowedError")notify("Ảnh đã sẵn sàng. Bấm Chia sẻ lần nữa.","info");
  else if(e.name!=="AbortError")notify("Không chia sẻ được ảnh này. Hãy dùng nút Tải.");
  if(!["AbortError","NotAllowedError"].includes(e.name))document.documentElement.classList.remove("byshare");
 }
};
function showBenchmark(data){
 const res=data.items;
 const steps=data.protocol?.steps||[];
 const stepText=steps.map(step=>({
  motion:"rung "+step.length_px+" px, "+step.angle_deg+"°",
  gaussian_blur:"mờ mềm σ="+step.sigma_px+" px",
  rgb_noise:"nhiễu RGB σ="+step.sigma+", seed "+step.seed,
  jpeg:"nén JPEG Q"+step.quality,
  downsample:step.scale&&"thu nhỏ "+times(step.scale).slice(1)+" lần"
 })[step.type]).filter(Boolean).join(" + ");
 const sourceName=(cropActive()?"phần trong khung của ":"")+(isDemo()?"ảnh mẫu sạch":"ảnh đang mở");
 $("protocol").textContent="Ảnh chuẩn: "+sourceName+" ("+dims(data.reference.width,data.reference.height)+" px). Lỗi giả lập: "+(stepText||$("degradation").selectedOptions[0].textContent)+(data.scale?"; phóng lại từ "+dims(data.degraded.width,data.degraded.height)+" px.":"; giữ nguyên kích thước.");
 $("stats").textContent=data.scale?"Bicubic là mốc. PSNR đo độ khớp từng điểm ảnh, nên ảnh AI nhìn nét hơn vẫn có thể thấp điểm hơn.":"Dòng đầu là ảnh bị lỗi, trước khi phục hồi. "+(data.protocol?.known_kernel?"Các cách khử mờ không dùng AI được cho biết trước mức mờ đã giả lập, nên có lợi thế hơn so với khi dùng trên ảnh thật. ":"")+"Điểm này đo trên lỗi giả lập, không nói chắc kết quả với ảnh thật của bạn.";
 $("rows").replaceChildren();
 const options=settings(),kind=data.degradation||$("degradation").value;
 const csv=["method,scale,strength,degradation,blur_sigma,motion_length,angle,reference_w,reference_h,degraded_w,degraded_h,psnr_db,ssim,ms,border_px,denoise"];
 const motionStep=steps.find(s=>s.type==="motion");
 const m=motionStep?.length_px??(["blur","mixed"].includes(kind)?0:options.motion),a=motionStep?.angle_deg??options.angle;
 const maxP=Math.max(...res.map(i=>i.psnr_infinite?Infinity:i.psnr??-Infinity)),maxS=Math.max(...res.map(i=>i.ssim??-Infinity));
 for(const item of res){
  const tr=make("tr"),psnr=item.psnr_infinite?Infinity:item.psnr;
  const ptd=make("td",item.psnr_infinite?"∞":psnr?.toFixed(2)??"—"),std=make("td",item.ssim?.toFixed(4)??"—");
  if(res.length>1&&psnr===maxP)ptd.className="best";
  if(res.length>1&&item.ssim===maxS)std.className="best";
  tr.append(make("td",item.method==="input"?"Trước xử lý":(methods[item.method]?.[0]||item.method)),ptd,std,make("td",item.method==="input"?"—":item.ms.toFixed(1)));
  $("rows").append(tr);
  csv.push([item.method,data.scale||1,options.strength,kind,options.blur,m,a,data.reference.width,data.reference.height,data.degraded.width,data.degraded.height,psnr,item.ssim,item.ms,data.protocol?.border_px,item.method===denoised()?data.denoise??"":""].join(","));
 }
 if(reportUrl)URL.revokeObjectURL(reportUrl);
 reportUrl=URL.createObjectURL(new Blob([csv.join("\r\n")],{type:"text/csv;charset=utf-8"}));$("csv").href=reportUrl;
 $("report").showModal();
}
// A phone drops its connections when it locks or switches apps, while the computer keeps working. Each
// request has a ticket, with which the page fetches the reply it missed (replies.py).
const pause=(time,signal)=>new Promise((ok,no)=>{const stop=()=>no(signal.reason),t=setTimeout(()=>{signal?.removeEventListener("abort",stop);ok()},time);signal?.addEventListener("abort",stop,{once:true})});
async function reach(url,options){
 const r=await fetch(url,options);
 if([502,503,504].includes(r.status))throw TypeError("SR Lab is not running"); // said by tailscale serve, never by SR Lab
 return r;
}
async function missed(ticket,signal){
 let lost=0,unknown=0;
 for(;;){
  signal?.throwIfAborted();
  // A dead connection may never answer. The reply itself may take long, so only its start is limited.
  const own=new AbortController(),stop=()=>own.abort(),late=setTimeout(stop,15000);
  signal?.addEventListener("abort",stop);
  try{
   const r=await reach("/api/reply/"+ticket,{signal:own.signal});
   clearTimeout(late);lost=0;
   if(r.status===404){if(++unknown>2)return null}
   else if(r.status!==202)return new Response(await r.blob(),r);
  }catch(e){if(signal?.aborted)throw signal.reason;if(++lost>20)throw TypeError(e.message);$("progressText").textContent="Mất kết nối, đang nối lại…"}
  finally{clearTimeout(late);signal?.removeEventListener("abort",stop)}
  await pause(lost?1500:700,signal);
 }
}
async function deliver(url,body,signal){
 if(!remote)return fetch(url,{method:"POST",body,signal}); // on the computer itself there is no connection to lose
 const old=keepOld(),kept=old&&await missed(old,signal); // sent before the phone threw the page away (resume.js)
 if(kept)return kept;
 for(let tries=0;;){
  const ticket=crypto.randomUUID();keepTicket(ticket);
  const direct=new AbortController(),stop=()=>direct.abort(signal.reason);
  let away=false,back;
  signal?.addEventListener("abort",stop);
  // After a while in the background the old connection may be dead without saying so.
  const returned=new Promise((_,no)=>{back=()=>{if(document.hidden)away=true;else if(away)no(TypeError("returned"))}});
  if(touch)document.addEventListener("visibilitychange",back);
  try{
   const sent=reach(url,{method:"POST",body,signal:direct.signal,headers:{"X-Ticket":ticket}}).then(async r=>{if(r.status===202)throw TypeError("working");return new Response(await r.blob(),r)});
   sent.catch(()=>{});
   return await Promise.race([sent,returned]);
  }catch(e){
   if(signal?.aborted)throw signal.reason;
   direct.abort(); // whatever else went wrong here is the connection
   const reply=await missed(ticket,signal);
   if(reply)return reply;
   if(e.message!=="returned"&&++tries>2)throw TypeError(e.message); // it never arrived: send it again
  }finally{signal?.removeEventListener("abort",stop);document.removeEventListener("visibilitychange",back)}
 }
}
// The screen stays on during a run; the system lets go of it whenever the page is hidden.
const lit={runs:0,lock:null};
async function light(on){
 lit.runs+=on?1:-1;
 if(!lit.runs){lit.lock?.release();lit.lock=null}else if(on)relight();
}
async function relight(){
 if(!touch||!lit.runs||document.hidden)return;
 const lock=await navigator.wakeLock?.request("screen").catch(()=>null);
 if(lit.runs){lit.lock?.release();lit.lock=lock}else lock?.release();
}
document.addEventListener("visibilitychange",relight);
async function request(path,values,signal,file){
 const body=new FormData();
 body.append("image",file||(path==="benchmark"&&isDemo()?cleanSample:state.source.file));
 if(state.job)body.append("job",state.job.id);
 for(const [key,value] of Object.entries({...settings(),...values}))body.append(key,value);
 if(!file&&state.source.shrink)body.append("shrink","1");
 if(!file&&cropActive())body.append("crop",cropField());
 if(path==="restore"&&areaActive())body.append("area",await areaFile(),"area.png");
 const resp=await deliver("/api/"+path,body,signal);
 if(!resp.ok){
  const err=await resp.json().catch(()=>null);
  throw Object.assign(Error(err?.error||(resp.status===413?"Tệp vượt giới hạn 64 MiB.":"Máy chủ báo lỗi "+resp.status+".")),{status:resp.status});
 }
 return resp;
}
async function analyzed(label){
 const controller=new AbortController(),signal=controller.signal;
 controller.id=crypto.randomUUID();state.job=controller;state.analyzing=true;
 $("progressText").textContent=label;$("progress").hidden=false;update();
 try{
  const r=await request("analyze",{scale:1},signal);
  const info=await r.json();
  signal.throwIfAborted();
  return info;
 }catch(e){if(signal.aborted)throw signal.reason;throw e}
 finally{state.job=null;state.analyzing=false;$("progress").hidden=true;update();vUpdate()}
}
$("analyze").onclick=async()=>{
 if(busy()||!state.source)return;
 state.analysis=state.srAnalysis=null;
 try{
  const info=await analyzed("Đang đo ảnh…");
  const key=info.method||info.recommended_method||info.recommended;
  const label=info.label||methods[key]?.[0];
  const why=typeof info.reason==="string"?info.reason:"";
  const suggested=Number.isFinite(info.strength)&&info.strength>0&&info.strength<=1?"Mức tham khảo: "+Math.round(100*info.strength)+"%.":"";
  if(!label&&!why)throw Error("Chưa đo được ảnh này.");
  state.srAnalysis=info.document?"Ảnh giống trang chữ hoặc ảnh chụp màn hình. Nên chọn Chữ & tài liệu, độ mạnh khoảng 50%.":"Không thấy dấu hiệu rõ của trang chữ. Nếu ảnh có chữ quan trọng, hãy thử Chữ & tài liệu rồi so với Phóng bằng AI.";
  state.analysis=[label&&"Gợi ý: "+label+".",why,suggested].filter(Boolean).join(" ");
 }catch(e){state.analysis=state.srAnalysis=e.name==="AbortError"||e.status===409?"Đã dừng đo ảnh.":"Chưa đo được ảnh. Bạn vẫn tự chọn cách xử lý được."}
 update();
};
const LITTLE=.1; // share of the photo; a filter over the whole photo reaches 50% or more
const LITTLE_TONE=.2; // night scenes gain only a little in the lit places
const NO_FACE="Không thấy khuôn mặt phù hợp, ảnh được giữ nguyên.";
$("tipPhoto").onclick=()=>{if(upscaling())setScale(1);state.multi=false;state.chosen=["photo"];update();run(false)};
$("tipSize").onclick=()=>{setScale(2);run(false)};
const interpolates=id=>id==="sr_lanczos"||id==="sr_bicubic";
function applied(res,id){
 // What Auto picked, what ran before the enlarging, and how long the server took.
 const picked=res.headers.get("X-Applied-Method"),[px,deg]=(res.headers.get("X-Applied-Motion")||"").split(",");
 const first=res.headers.get("X-Applied-First"),shake=px?" (rung "+px+" px, "+deg+"°)":"";
 const changed=res.headers.get("X-Changed"),faces=res.headers.get("X-Faces-Restored");
 return {picked,strength:interpolates(id)?null:Number(res.headers.get("X-Applied-Strength")),noFirst:upscaling()&&!first&&$("first").value==="auto",film:+$("filmAmount").value,changed:changed==null?null:Number(changed),faces:faces==null?null:Number(faces),before:first?methods[first][0]+shake:"",level:res.headers.get("X-Auto-Denoise"),detail:id==="auto"&&methods[picked]&&picked!=="auto"?methods[picked][0]+shake:"",ms:Number(res.headers.get("X-Elapsed-Ms"))};
}
let ticker;
function track(label,estimate=true){
 // Poll the tile counter of the running job; quick filters report no total.
 clearInterval(ticker);if(!label)return;
 const id=state.job.id;let first=null;
 $("progressText").textContent=label+"…";
 ticker=setInterval(async()=>{
  const p=await fetch("/api/progress/"+id).then(r=>r.json()).catch(()=>null);
  if(!p?.total||state.job?.id!==id)return;
  const now=performance.now();
  // The first tile includes preparing the model, so it does not count.
  if(!first?.done||p.done<first.done||p.stage!==first.stage)first={done:p.done,stage:p.stage,at:now};
  const left=estimate&&p.stage===p.stages&&p.done>first.done?(now-first.at)/(p.done-first.done)*(p.total-p.done)/1000:0;
  $("progressText").textContent=label+(p.stages>1?" · bước "+p.stage+"/"+p.stages:"")+" · "+Math.round(100*p.done/p.total)+"%"+(left>=60?" · còn khoảng "+Math.round(left/60)+" phút":left>=3?" · còn khoảng "+Math.round(left)+" giây":"");
 },700);
}
function tellStop(job){
 // sendBeacon uses no-cors, so Safari sends Origin: null under Referrer-Policy: no-referrer and gets 403.
 const body=new FormData();body.append("job",job);
 fetch("/api/cancel",{method:"POST",body,keepalive:true}).catch(()=>{});
}
function stopServer(){
 if(!state.job)return;
 tellStop(state.job.id);
}
$("findMotion").onclick=async()=>{
 if(busy()||!state.source)return;
 state.motionNote="Đang tìm vệt rung…";
 let found=null;
 try{
  const {motion:m}=await analyzed("Đang tìm vệt rung…");
  found=m;
  state.motionNote=m?"Tìm thấy vệt rung khoảng "+m.length+" px, góc "+m.angle+"°. "+(m.sure?"Độ tin cậy cao.":"Độ tin cậy thấp: hãy so trước/sau, giảm độ mạnh nếu thấy bóng đôi."):"Không thấy vệt rung thẳng. Hãy chỉnh tay, hoặc dùng Phục hồi AI nếu ảnh mờ đều.";
 }catch(e){state.motionNote=e.name==="AbortError"||e.status===409?"Đã dừng đo ảnh.":"Chưa phân tích được ảnh: "+e.message}
 if(found){$("motion").value=found.length;$("angle").value=found.angle;parameterChange()}else update();
};
async function display(work){
 // The browser reports a lost connection as a TypeError, just like a fault in this page. Keep the two apart.
 try{return await work()}
 catch(e){console.error(e);throw Object.assign(Error("Trang không hiện được kết quả. Hãy tải lại trang rồi thử lại."),{page:true})}
}
async function run(benchmark){
 if(busy()||!state.source||$(benchmark?"bench":"run").disabled)return;
 notify();
 const [w,h]=outSize(input());
 const controller=new AbortController(),signal=controller.signal;controller.id=keepJob();state.job=controller;light(true);update();$("progress").hidden=false;
 try{
  if(benchmark){
   track("Đang đo PSNR và SSIM");
   const res=await request("benchmark",{methods:measuring().join(","),degradation:$("degradation").value},signal);
   const data=await res.json();signal.throwIfAborted();await display(()=>showBenchmark(data));
  }else{
   keepRun("photo",{job:controller.id});const key=batchKey();
   const ordered=Object.keys(methods).filter(m=>state.chosen.includes(m));
   for(const [idx,id] of ordered.entries()){
    keepStep(id);track("Đang chạy "+methods[id][0]+(ordered.length>1?" · "+(idx+1)+"/"+ordered.length:""));
    const res=await request(upscaling()?"upscale":"restore",{method:id,format:$("format").value},signal),blob=await res.blob(),url=URL.createObjectURL(blob);
    try{
     const img=new Image();img.src=url;await img.decode();signal.throwIfAborted();
     if(img.naturalWidth!==w||img.naturalHeight!==h)throw Error("Kết quả bị sai cỡ nên đã bỏ. Hãy chạy lại.");
     if(!idx){const at=$("split").value;releaseResults();$("split").value=at} // only now that there is a new one
     state.outputs.set(id,{key,url,blob,size:blob.size,w,h,...applied(res,id),area:areaActive(),cut:cropActive()});
    }catch(e){URL.revokeObjectURL(url);throw e}
    await display(()=>result(id));
   }
   if(phone.matches)openPanel(views.photo,"");
   else if(matchMedia("(max-width:915px)").matches)$("stage").scrollIntoView({block:"start",behavior:"smooth"});
  }
 }catch(e){if(signal.aborted)notify("Đã dừng xử lý.","info");else notify(e instanceof TypeError?"Không kết nối được SR Lab. Kiểm tra cửa sổ SR Lab trên máy tính còn mở không.":e.message)}
 finally{if(!benchmark)keepDone();light(false);track();state.job=null;$("progress").hidden=true;update();vUpdate()}
}
$("run").onclick=()=>run(false);$("bench").onclick=()=>run(true);$("cancel").onclick=()=>{stopServer();state.job?.abort()};
addEventListener("pagehide",()=>{if(!keep.on||!keep.note||keep.note.done)stopServer()}); // a phone comes back for the result (resume.js)
async function sharedFiles(){
 // Photos picked in Android's share menu, left by sw.js.
 const name="sr-lab-shared";
 if(!await globalThis.caches?.has(name))return [];
 const box=await caches.open(name),files=[];
 for(const key of await box.keys()){
  const r=await box.match(key);files.push(new File([await r.blob()],decodeURIComponent(r.headers.get("X-Name")),{type:r.headers.get("Content-Type")}));
 }
 await caches.delete(name);return files;
}
addEventListener("DOMContentLoaded",()=>{update();
const lost=location.search==="?share";if(lost)history.replaceState(null,"","/");
const shared=sharedFiles().catch(()=>[]).then(async files=>{if(files.length){const said=await keepAside().catch(()=>"");await openFiles(files);return said}else return recall().catch(()=>keepForget())}).finally(()=>{if(tab==="video"&&!v.clip&&!v.opening)openVideo()});
sampleFile().then(async file=>{sample=file;await shared;if(!state.source&&!state.reading)await load(file);else update()}).catch(()=>{
 $("toggleSample").hidden=true;
 if(!state.source)$("hint").textContent="Chọn ảnh để bắt đầu. Ảnh mẫu NASA chưa được nạp.";
}).finally(async()=>{const said=lost?"Chưa nhận được ảnh chia sẻ. Hãy chia sẻ lại lần nữa.":await shared;if(said)notify(said,"warn")})});
