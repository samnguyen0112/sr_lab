/* What the page shows and which buttons are in reach, on a phone and on the computer.
   phone.test.mjs runs these too. Alone: node --test tests/browser/page.mjs */
import assert from "node:assert/strict";
import {describe} from "node:test";
import {check,wait} from "./setup.mjs";

const A="astronaut-noise.png",B="nasa-astronaut.png",C="v4-anh-nho-tham-chieu.png";
const NOTICE="$('noticeText').textContent",RUN="!!$('run').offsetWidth&&!$('run').disabled";
const DONE="!!state.active&&!state.job";
const listDone=n=>`batch.items.length===${n}&&!busy()&&!batch.fetching&&batch.items.every(i=>i.saved)`;
const runList=method=>`state.chosen=['${method}'];update();void runBatch()`;

describe("The run button",{concurrency:3},()=>{
 check("comes back when a finished list is closed before its photos are saved",async({page})=>{
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));
  assert.match(await page.js("$('batchKeep').textContent"),/Lưu 2 ảnh/);
  await page.js("$('batchClose').click()");
  assert.equal(await page.js(RUN),true,"right after Close");
  await page.choose(C);
  assert.equal(await page.js(RUN),true,"with a new photo");
 });
 check("comes back when the last photo of such a list is dropped",async({page})=>{
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));
  await page.js("for(const b of [...document.querySelectorAll('#batchList .drop')])b.click()");
  assert.equal(await page.js(RUN),true);
 });
});

describe("The measurement",{concurrency:3},()=>{
 const measure=async(page,scale,method)=>{
  await page.js(`setScale(${scale});state.chosen=['${method}'];update()`);
  for(const kind of await page.js("[...$('degradation').options].map(o=>o.value)")){
   await page.js(`notify();$('degradation').value='${kind}';$('bench').click()`);
   await page.until("!busy()",40);
   assert.equal(await page.js(NOTICE),"",kind);
   assert.ok(await page.js("$('report').open&&$('rows').children.length>1"),kind);
   assert.doesNotMatch(await page.js("$('protocol').textContent"),/undefined|NaN/,kind);
   await page.js("$('report').close()");
  }
 };
 check("opens its table for every simulated fault at 1×",({page})=>measure(page,1,"deblock"),{phone:false});
 check("opens its table for every simulated fault when enlarging",({page})=>measure(page,2,"sr_lanczos"),{phone:false});
});

describe("What went wrong",{concurrency:3},()=>{
 check("a fault of the page itself is not called a lost connection",async({page})=>{
  await page.choose(B);
  await page.js("result=()=>{throw TypeError('page')};state.chosen=['photo'];update();void run(false)");
  await page.until("!busy()&&!$('notice').hidden");
  assert.match(await page.js(NOTICE),/Trang không hiện được kết quả.*tải lại trang/i);
 },{phone:false});
 check("and does not lose a finished video: opening the page again shows it",async({page,proxy})=>{
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  await page.js("dropResults=()=>{throw TypeError('page')};v.chosen=['vsr_bicubic'];$('vLength').value=1;vUpdate();$('vRun').click()");
  await page.until("!$('vNotice').hidden&&!v.job",40);
  assert.match(await page.js("$('vNoticeText').textContent"),/Trang không hiện được kết quả/);
  await wait(300);await page.reload();await page.until("!!v.outputs&&!v.job");
  assert.equal(proxy.count("POST /api/video/run"),1);
 });
 check("a lost connection still is",async({page})=>{
  await page.choose(B);
  await page.js("window.fetch=()=>Promise.reject(new TypeError('Failed to fetch'));state.chosen=['photo'];update();void run(false)");
  await page.until("!busy()&&!$('notice').hidden");
  assert.match(await page.js(NOTICE),/Không kết nối được SR Lab/);
 },{phone:false});
});

describe("The top of the page",()=>{
 check("has room for the percentage of a video",async({page})=>{
  // With files of one's own: a sample has the button to choose one at the bottom instead.
  await page.choose(B);await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");await page.js("v.sample='';vUpdate()");
  for(const [w,h] of [[393,700],[390,700],[375,667],[360,640],[320,568],[844,390],[667,375]])for(const tab of ["photo","video"]){
   await page.resize(w,h);await page.js(`showTab('${tab}');$('vTabNote').textContent=' · 100%'`);
   const [left,right,wide,width,height,name]=await page.js(`(b=>{const r=b.getBoundingClientRect();return [r.left,r.right,document.documentElement.scrollWidth,r.width,r.height,b.getAttribute('aria-label')]})($('${tab==="video"?"vOpen":"open"}'))`),at=`${tab} at ${w} px`;
   assert.ok(left>=0&&right<=w,at+": "+left+" to "+right);
   assert.ok(wide<=w,at+" scrolls sideways");
   assert.ok(width>=44&&height>=44,at+" is too small to tap");
   assert.ok(name,at+" has no name");
  }
 });
});

describe("Notices",{concurrency:3},()=>{
 const KIND="[$('notice').dataset.kind,$('notice').getAttribute('role')]",SHOWN="!$('notice').hidden";
 check("being stopped is news, not an error",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['learned'];update();void run(false)");await wait(500);
  await page.js("$('cancel').click()");await page.until("!busy()&&"+SHOWN);
  assert.match(await page.js(NOTICE),/Đã dừng/);assert.deepEqual(await page.js(KIND),["info","status"]);
 });
 check("stopping an analysis clears the progress bar and leaves a calm note",async({page})=>{
  await page.choose(B);
  const stop=id=>page.js(`(()=>{$('${id}').click();const s=!$('progress').hidden;$('cancel').click();return s})()`);
  assert.equal(await stop("analyze"),true,"#progress shown for #analyze");
  await page.until("!busy()");
  assert.deepEqual(await page.js("[state.job,$('progress').hidden,$('notice').hidden,state.analysis]"),[null,true,true,"Đã dừng đo ảnh."]);
  assert.equal(await stop("findMotion"),true,"#progress shown for #findMotion");
  await page.until("!busy()");
  assert.deepEqual(await page.js("[state.job,$('progress').hidden,$('notice').hidden,state.motionNote]"),[null,true,true,"Đã dừng đo ảnh."]);
  await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
 });
 check("so is a photo without a face",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  await page.js("state.outputs.get('photo').faces=0;result('photo')");
  assert.match(await page.js(NOTICE),/Không thấy khuôn mặt/);assert.deepEqual(await page.js(KIND),["info","status"]);
 });
 check("a file that cannot be opened is an error, skipped files are a reminder",async({page})=>{
  await page.js("openFiles([new File(['x'],'a.txt',{type:'text/plain'})])");await page.until(SHOWN);
  assert.deepEqual(await page.js(KIND),["error","alert"]);
  await page.js("fetch('/api/sample').then(r=>r.blob()).then(b=>openFiles([new File([b],'a.png',{type:'image/png'}),new File([b],'b.png',{type:'image/png'}),new File(['x'],'a.txt',{type:'text/plain'})]))");
  await page.until("batch.items.length===2&&!busy()&&"+SHOWN);
  assert.match(await page.js(NOTICE),/bỏ qua 1 tệp/);assert.deepEqual(await page.js(KIND),["warn","status"]);
 });
 check("the video tab tells them apart as well",async({page})=>{
  await page.js("vNotify('a','info')");assert.deepEqual(await page.js("[$('vNotice').dataset.kind,$('vNotice').getAttribute('role')]"),["info","status"]);
  await page.js("vNotify('b')");assert.deepEqual(await page.js("[$('vNotice').dataset.kind,$('vNotice').getAttribute('role')]"),["error","alert"]);
 });
});

describe("Only one button at a time is filled",{concurrency:3},()=>{
 // Not counted: buttons over the photo, and the small crosses in the photo list.
 const FILLED=`[...document.querySelectorAll('button,a.btn')].filter(b=>{
  if(!b.offsetWidth||b.closest('#stage,#vStage,dialog,#batchList'))return false;
  const [r,g,b_,a=1]=getComputedStyle(b).backgroundColor.match(/[0-9.]+/g).map(Number);return a===1&&r+g+b_<380;
 }).map(b=>b.id)`;
 const only=async(page,ids,when)=>{await wait(300);assert.deepEqual(await page.js(FILLED),ids,when)}; // colours fade over
 const walk=(save,keep)=>async({page})=>{
  await page.choose(B);await only(page,["run"],"a photo is open");
  await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  await only(page,[save],"it is finished");
  await page.choose(A,B);await only(page,["batchRun"],"a list is open");
  await page.js(runList("photo"));await page.until(listDone(2));
  await only(page,[keep],"the list is finished");
 };
 check("on a phone",walk("share","batchKeep"));
 check("on the computer",walk("download","batchRun"),{phone:false});
 check("in the video tab",async({page})=>{
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  await only(page,["vRun"]);
  await page.js("v.chosen=['vsr_bicubic'];$('vLength').value=1;vUpdate();$('vRun').click()");await page.until("!!v.outputs&&!v.job",40);
  await only(page,["vDownload"]);
 },{phone:false});
});

describe("On the computer",{concurrency:3},()=>{
 // Is the middle of this button in the window, with nothing over it?
 const REACHED=id=>`(b=>{const r=b.getBoundingClientRect();return r.width>0&&r.left>=0&&r.top>=0&&r.right<=innerWidth&&r.bottom<=innerHeight&&b.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2))})($('${id}'))`;
 const SCROLLS="[document.documentElement.scrollHeight-innerHeight,document.documentElement.scrollWidth-innerWidth]";
 const unfold="all('.fold>button').forEach(b=>{if(b.getAttribute('aria-expanded')!=='true')b.click()});scrollTo(0,0)";
 check("the run button is in the window without scrolling, whatever is open",async({page})=>{
  await page.choose(B);
  for(const open of [false,true])for(const [tab,run] of [["photo","run"],["video","vRun"]]){
   await page.js(`showTab('${tab}')`);if(tab==="video")await page.until("!!v.clip&&!vBusy()");
   if(open)await page.js(unfold+";state.chosen=['restore'];update()");
   // The window with a normal bar on top, a page enlarged to 125% (low) and to 200% (narrow).
   for(const [w,h] of [[1440,900],[1280,720],[1920,1080],[1024,560],[960,480],[800,900],[720,450]]){
    await page.resize(w,h);await wait(150);const at=`${tab} at ${w} × ${h}`+(open?", all open":"");
    assert.equal(await page.js(REACHED(run)),true,at);
    const [down,across]=await page.js(SCROLLS);
    assert.ok(across<=0,at+" scrolls sideways");
    if(w>=916&&h>=620)assert.ok(down<=0,at+" scrolls down");
   }
  }
 },{phone:false});
 check("the last setting can be scrolled to, and the button does not cover it",async({page})=>{
  await page.choose(B);await page.js(unfold);
  for(const [w,h] of [[1280,720],[1024,560],[800,900]]){
   await page.resize(w,h);await page.js("$('reset').scrollIntoView({block:'end'});scrollTo(0,document.documentElement.scrollHeight)");await wait(150);
   assert.equal(await page.js(REACHED("reset")),true,`${w} × ${h}`);
  }
 },{phone:false});
 check("nine ways to work are in sight, the others are folded up",async({page})=>{
  const seen=box=>page.js(`all('#${box} .method').filter(b=>b.offsetWidth).map(b=>b.dataset.method)`);
  assert.deepEqual(await seen("methods"),["auto","learned","ml_denoise","deblur","jpeg_ai","shadows","letters","tone","portrait"]);
  assert.deepEqual(await seen("advancedMethods"),[]);
  await page.js("$('advanced').firstElementChild.click()");
  assert.deepEqual(await seen("advancedMethods"),["landscape","phone","denoise","deblock","detail","restore","photo","face"]);
  assert.equal(await page.js("$('advanced').firstElementChild.getAttribute('aria-expanded')"),"true");
 },{phone:false});
 check("a folded part tells what is chosen in it",async({page})=>{
  const says=id=>page.js(`$('${id}').textContent`);
  assert.deepEqual([await says("advancedStatus"),await says("areaStatus"),await says("fileStatus")],["8 cách","Cả ảnh","PNG"]);
  await page.js("state.chosen=['restore'];$('format').value='jpg';$('filmAmount').value=20;parameterChange();cropMode(true)");
  assert.deepEqual([await says("advancedStatus"),await says("areaStatus"),await says("fileStatus")],["Phục hồi kết hợp","Cắt khung","JPG · hạt phim"]);
 },{phone:false});
 check("a result can be saved without scrolling, also in a low or narrow window",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  assert.doesNotMatch(await page.js("$('resultMeta').textContent"),/\s0,0\sgiây/,"it took some time");
  for(const [w,h] of [[1280,720],[1024,560],[960,480],[800,900]]){
   await page.resize(w,h);await wait(150);assert.equal(await page.js(REACHED("download")),true,`${w} × ${h}`);
  }
 },{phone:false});
 check("a long name and a long notice push nothing out of the window",async({page})=>{
  await page.resize(1024,640);
  await page.js("fetch('/api/sample').then(r=>r.blob()).then(b=>openFiles([new File([b],'a'.repeat(200)+' '+'b'.repeat(40)+'.png',{type:'image/png'})]))");
  await page.until("!busy()&&state.source.file.name.length>200");
  await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  await page.js("notify('Không mở được thư mục D:\\\\\\\\'+'c'.repeat(300)+'. Hãy thử lại.')");await wait(200);
  for(const id of ["run","download","swap","peek","dismiss"])assert.equal(await page.js(REACHED(id)),true,id);
  assert.ok(await page.js("$('stage').offsetHeight>150"));
  assert.ok((await page.js(SCROLLS)).every(n=>n<=0));
 },{phone:false});
 check("a long photo list leaves room for the photo",async({page})=>{
  await page.js("fetch('/api/sample').then(r=>r.blob()).then(b=>openFiles(Array.from({length:30},(_,n)=>new File([b],n+'.png',{type:'image/png',lastModified:n}))))");
  await page.until("batch.items.length===30&&!busy()");
  for(const [w,h] of [[1440,900],[1000,640]]){
   await page.resize(w,h);await wait(150);
   assert.equal(await page.js(REACHED("batchRun")),true,`${w} × ${h}`);
   assert.equal(await page.js(REACHED("run")),true,`${w} × ${h}`);
   assert.ok(await page.js("$('batch').offsetHeight<=.41*$('photoTab').offsetHeight&&$('stage').offsetHeight>150"),`${w} × ${h}`);
  }
 },{phone:false});
 check("the photo being worked on stays in sight in a long list",async({page})=>{
  await page.js("fetch('/api/sample').then(r=>r.blob()).then(b=>openFiles(Array.from({length:14},(_,n)=>new File([b],n+'.png',{type:'image/png',lastModified:n}))))");
  await page.until("batch.items.length===14&&!busy()");await page.js(runList("photo"));await page.until(listDone(14),60);
  assert.ok(await page.js("(([a,b])=>a.top>=b.top-1&&a.bottom<=b.bottom+1)([batch.items[13].row,$('batchList')].map(n=>n.getBoundingClientRect()))"));
 },{phone:false});
 check("the original can be looked at alone, and swapped with the result",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  const seen="[$('stage').dataset.peek||'',$('peek').getAttribute('aria-pressed')]",sides="[$('before').value,$('after').value]";
  await page.js("$('peek').click()");assert.deepEqual(await page.js(seen),["left","true"]);
  await page.js("$('peek').click()");assert.deepEqual(await page.js(seen),["","false"]);
  await page.js("$('swap').click()");assert.deepEqual(await page.js(sides),["photo","original"]);
  await page.js("$('peek').click()");assert.deepEqual(await page.js(seen),["right","true"]);
  await page.js("$('swap').click()");assert.deepEqual(await page.js(seen),["","false"],"a new pair is shown as a pair");
 },{phone:false});
 check("the lists of pictures to compare come with the second result",async({page})=>{
  const seen="['before','swap','after','chips'].map(id=>!!$(id).offsetWidth)";
  await page.choose(B);await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  assert.deepEqual(await page.js(seen),[false,true,false,false]);
  await page.js("state.multi=true;state.chosen=['photo','tone'];update();void run(false)");await page.until("state.outputs.size===2&&!state.job");
  assert.deepEqual(await page.js(seen),[true,true,true,true]);
 },{phone:false});
});

describe("The words on the page",{concurrency:3},()=>{
 const RUN="$('runLabel').textContent",V="$('vRunLabel').textContent";
 check("the button says what it will do",async({page})=>{
  await page.choose(B);
  const says=async(change,want)=>{await page.js(change+";update()");assert.equal(await page.js(RUN),want,change)};
  await says("state.chosen=['auto']","Chạy Tự động");
  await says("state.chosen=['deblur']","Chạy Khử mờ");
  await says("state.multi=true;state.chosen=['learned','deblur','restore']","So sánh 3 cách");
  await says("state.multi=false;state.chosen=['photo']","Chạy Ảnh tự nhiên");
  await page.js("void run(false)");await page.until(DONE);
  assert.equal(await page.js(RUN),"Chạy lại Ảnh tự nhiên");
  await says("$('strength').value=80","Chạy lại Ảnh tự nhiên");
  await says("state.chosen=['tone']","Chạy Sáng & màu");
  await says("setScale(2)","Phóng ×2 bằng AI");
  await says("state.chosen=['sr_lanczos']","Phóng ×2 bằng Lanczos");
  await says("setScale('4k');state.chosen=['sr_ai']","Phóng vừa 4K bằng AI");
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  assert.equal(await page.js(V),"Phóng ×2 bằng AI ghép khung");
  await page.js("$('vMulti').click()");assert.equal(await page.js(V),"So sánh 3 cách");
 },{phone:false});
 check("and is shorter on a phone, so that it fits beside Lưu",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['photo'];update()");
  assert.equal(await page.js(RUN),"Chạy Ảnh tự nhiên");
  await page.js("void run(false)");await page.until(DONE);
  assert.equal(await page.js(RUN),"Chạy lại");
  for(const [w,h] of [[360,640],[667,375]]){
   await page.resize(w,h);
   const cut=await page.js("Object.keys(methods).filter(id=>!srMethods.includes(id)).filter(id=>{state.chosen=[id];update();const b=$('run');return b.scrollWidth>b.clientWidth+1||b.scrollHeight>b.clientHeight+1})");
   assert.deepEqual(cut,[],w+" px");
  }
  await page.js("setScale(2);update()");assert.equal(await page.js(RUN),"Phóng ×2");
 });
 check("a phone shows the whole description, its warning too",async({page})=>{
  await page.choose(B);
  for(const [w,h] of [[360,640],[390,844],[667,375],[844,390]]){
   await page.resize(w,h);
   for(const [tab,box,setup] of [["photo","description","setScale(1);openPanel(views.photo,'method')"],["photo","description","setScale(2);openPanel(views.photo,'method')"],["video","vDescription","openPanel(views.video,'method')"]]){
    await page.js(`showTab('${tab}')`);if(tab==="video")await page.until("!!v.clip&&!vBusy()");
    await page.js(setup);
    const cut=await page.js(`(()=>{const d=$('${box}'),panel=d.closest('aside'),out=[];
     const list=${tab==="video"}?Object.keys(vMethods):Object.keys(methods).filter(id=>srMethods.includes(id)===upscaling());
     for(const id of list){if(${tab==="video"}){v.chosen=[id];vUpdate()}else{state.chosen=[id];update()}
      if(!d.offsetHeight||d.scrollHeight>d.clientHeight+1||getComputedStyle(d).webkitLineClamp!=='none'&&d.scrollHeight>d.clientHeight)out.push(id)}
     return out})()`);
    assert.deepEqual(cut,[],w+" px, "+box);
   }
   await page.js("showTab('photo')");
  }
 });
 const guide=async({page})=>{
  for(const [tab,id] of [["photo","guide"],["video","vGuide"]]){
   await page.js(`showTab('${tab}');$('help').click()`);
   assert.ok(await page.js(`$('${id}').open`),id);
   const parts=await page.js(`all('#${id} details').filter(d=>d.offsetWidth).map(d=>{const s=d.firstElementChild;d.open=true;return [s.textContent,s.getBoundingClientRect().height,d.scrollWidth-d.clientWidth]})`);
   assert.ok(parts.length>=8);
   for(const [name,height,over] of parts){assert.ok(height>=44,name+" is hard to tap");assert.ok(over<=0,name+" is cut off")}
   assert.ok(await page.js(`$('${id}').scrollWidth<=$('${id}').clientWidth`),"scrolls sideways");
   await page.js(`$('${id}').querySelector('[data-close]').click()`);assert.equal(await page.js(`$('${id}').open`),false);
  }
 };
 check("the guide of each tab opens part by part, on a phone",guide);
 check("and on the computer",guide,{phone:false});
 check("the AI face note appears only above 55% at 1×",async({page})=>{
  await page.choose(B);
  const shown=async change=>{await page.js(change+";update()");return page.js("!$('strengthNote').hidden")};
  assert.equal(await shown("state.chosen=['face'];$('strength').value=56"),true,"face at 56");
  assert.equal(await shown("state.chosen=['face'];$('strength').value=55"),false,"face at 55");
  assert.equal(await shown("state.chosen=['learned'];$('strength').value=80"),false,"learned at 80");
  assert.equal(await shown("setScale(2);state.chosen=['sr_ai'];$('strength').value=80"),false,"sr_ai at 80");
 },{phone:false});
});

describe("On a phone",{concurrency:3},()=>{
 const SIZES=[[390,844],[360,740],[844,390],[667,375]];
 // Too small for a finger, over each other, cut off, or out of the window. The crosses in the photo list reach further than they look.
 const WRONG=`(()=>{
  const out=[],name=e=>e.id||e.dataset.panel||e.dataset.method||e.getAttribute('aria-label')||e.textContent.trim().slice(0,20),seen=e=>e.offsetWidth&&!e.closest('dialog');
  for(const e of document.querySelectorAll('button,a.btn,select,input:not([type=file])')){
   if(!seen(e)||e.closest('#batchList')||['split','vSplit'].includes(e.id))continue;
   const r=(e.type==='checkbox'?e.closest('label'):e).getBoundingClientRect();
   if(r.width<43.5||r.height<43.5)out.push(name(e)+' is '+Math.round(r.width)+' × '+Math.round(r.height));
  }
  for(const bar of document.querySelectorAll('header,.filebar,.dock,.actions')){
   if(!seen(bar))continue;
   const all=[...bar.querySelectorAll('button,a.btn,.info')].filter(seen).map(e=>[e,e.getBoundingClientRect()]).sort((a,b)=>a[1].left-b[1].left);
   all.forEach(([e,r],i)=>{
    if(r.left<-.5||r.right>innerWidth+.5||r.top<-.5||r.bottom>innerHeight+.5)out.push(name(e)+' is out of the window');
    if(i&&r.left<all[i-1][1].right-.5)out.push(name(e)+' is over '+name(all[i-1][0]));
    if(e.matches('button,a')&&e.scrollWidth>e.clientWidth+1)out.push(name(e)+' is cut off');
   });
  }
  if(document.documentElement.scrollWidth>innerWidth)out.push('the page scrolls sideways');
  return out;
 })()`;
 const fine=async(page,what)=>{for(const [w,h] of SIZES){await page.resize(w,h);await wait(120);assert.deepEqual(await page.js(WRONG),[],`${what} at ${w} × ${h}`)}};
 check("every button can be tapped at every size, in the Photo tab",async({page})=>{
  await fine(page,"the sample");
  await page.choose(B);
  for(const key of ["method","strength","size","area","more"]){await page.js(`openPanel(views.photo,'${key}')`);await fine(page,key)}
  await page.js("openPanel(views.photo,'area');cropMode(true)");await fine(page,"cutting out");
  await page.js("cropMode(false);areaMode(true)");await fine(page,"marking");
  await page.js("areaMode(false);state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  for(const key of ["","more"]){await page.js(`openPanel(views.photo,'${key}')`);await fine(page,"a result, "+key)}
  await page.js("$('filmAmount').value=20;parameterChange()");await fine(page,"an old result");
 });
 check("and in the Video tab",async({page})=>{
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  for(const key of ["method","part","size","light","more"]){await page.js(`openPanel(views.video,'${key}')`);await fine(page,key)}
  await page.js("v.chosen=['vsr_bicubic'];$('vLength').value=1;v.sample='';vUpdate();$('vRun').click()");await page.until("!!v.outputs&&!v.job",40);
  await page.js("openPanel(views.video,'more')");await fine(page,"a result");
 });
 // From left to right, with a star on the filled one.
 const BUTTONS=tab=>`[...$('${tab}').querySelectorAll('.actions button,.actions a')].filter(b=>b.offsetWidth).sort((a,b)=>a.getBoundingClientRect().left-b.getBoundingClientRect().left).map(b=>b.id+(getComputedStyle(b).backgroundColor==='rgb(11, 107, 87)'?'*':''))`;
 const buttons=async(page,tab,want,when)=>{await wait(300);assert.deepEqual(await page.js(BUTTONS(tab)),want,when)};
 check("a sample asks for a photo of your own, and can be tried",async({page})=>{
  const top="!!$('open').offsetWidth";
  await buttons(page,"photoTab",["run","choose*"],"the sample");
  assert.equal(await page.js("$('run').textContent.trim()"),"Chạy thử ảnh mẫu");assert.equal(await page.js(top),false,"one button to choose is enough");
  await page.choose(B);
  await buttons(page,"photoTab",["run*"],"a photo");
  assert.equal(await page.js(top),true);assert.notEqual(await page.js("$('run').textContent.trim()"),"Chạy thử ảnh mẫu");
  await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  await buttons(page,"photoTab",["run","share*"],"a result");
 });
 check("the Video tab has its buttons in the same order",async({page})=>{
  const top="!!$('vOpen').offsetWidth";
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  await buttons(page,"videoTab",["vRun","vChoose*"],"the sample");
  assert.equal(await page.js("$('vRun').textContent.trim()"),"Chạy thử clip mẫu");assert.equal(await page.js(top),false);
  await page.js("v.sample='';vUpdate()");await buttons(page,"videoTab",["vRun*"],"a video");assert.equal(await page.js(top),true);
  await page.js("v.chosen=['vsr_bicubic'];$('vLength').value=1;vUpdate();$('vRun').click()");await page.until("!!v.outputs&&!v.job",40);
  await buttons(page,"videoTab",["vRun","vDownload*"],"a result");
 });
 check("the row of settings has an icon, a name and what is chosen",async({page})=>{
  const row=tab=>`[...$('${tab}').querySelectorAll('.dock button')].map(b=>[b.querySelectorAll('svg use').length,b.querySelector('b').textContent,b.querySelector('span').textContent].join('|'))`;
  await page.choose(B);
  assert.deepEqual(await page.js(row("photoTab")),["1|Cách xử lý|Tự động","1|Độ mạnh|55%","1|Cỡ ảnh|Giữ 1×","1|Phạm vi|Cả ảnh","1|Khác|JPG"]);
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  assert.deepEqual(await page.js(row("videoTab")),["1|Cách phóng|Ghép khung","1|Đoạn|4,0 giây","1|Cỡ video|×2","1|Nhấp nháy|Tắt","1|Khác|MP4"]);
 });
 check("the map's button is under the photo, the original's button under Khác",async({page})=>{
  await page.choose(B);await page.js("state.chosen=['photo'];update();void run(false)");await page.until(DONE);
  assert.ok(await page.js("$('mapOn').offsetWidth>0&&$('mapOn').getBoundingClientRect().top>=$('stage').getBoundingClientRect().bottom"));
  assert.equal(await page.js("!!$('peek').offsetWidth"),false);
  // It keeps its place while the next run goes on, and what it shows stays on in full screen.
  await page.js("state.chosen=['learned'];update();void run(false)");
  assert.deepEqual(await page.js("[busy(),!!$('mapOn').offsetWidth,$('mapOn').disabled]"),[true,true,true]);
  await page.until("!busy()&&!$('mapOn').disabled");
  await page.js("$('mapOn').click();fullView(true)");await page.until("isFull()&&$('stage').classList.contains('mapping')&&!!$('mapCanvas').offsetWidth");
  await page.js("fullView(false)");await page.until("!isFull()");await page.js("$('mapOn').click()");
  await page.js("openPanel(views.photo,'more')");assert.equal(await page.js("!!$('peek').offsetWidth"),true);
  const seen="[$('stage').dataset.peek||'',$('peek').getAttribute('aria-pressed')]";
  await page.js("$('peek').click()");assert.deepEqual(await page.js(seen),["left","true"]);
  // A finger on the photo afterwards: the button must not claim that the original is still shown.
  await page.js("peek(views.photo,false)");assert.deepEqual(await page.js(seen),["","false"]);
 });
 check("on its side, the photo has the whole height",async({page})=>{
  await page.choose(B);
  for(const [w,h] of [[844,390],[667,375]]){
   await page.resize(w,h);await wait(150);
   assert.deepEqual(await page.js("(r=>[r.left,r.top,r.bottom])($('stage').getBoundingClientRect())"),[0,0,h]);
   assert.ok(await page.js("document.querySelector('header').getBoundingClientRect().left>=$('stage').getBoundingClientRect().right-.5"));
  }
 });
});

describe("The settings on a phone",()=>{
 check("each of the five buttons opens its own settings and nothing else",async({page})=>{
  await page.choose(B);
  const ids=["scales","rail","strengthWrap","areaSeg","formatWrap","filmWrap","multi","measure","reset"];
  for(const [key,want] of [["method",["rail"]],["strength",["strengthWrap"]],["size",["scales"]],["area",["areaSeg"]],["more",["formatWrap","filmWrap","multi","measure","reset"]]]){
   await page.js(`openPanel(views.photo,'${key}')`);await wait(100);
   assert.deepEqual(await page.js(`${JSON.stringify(ids)}.filter(id=>$(id).offsetHeight)`),want,key);
   assert.equal(await page.js("views.photo.aside.scrollTop"),0,key);
  }
  await page.js("openPanel(views.photo,'area')");
  assert.equal(await page.js("getComputedStyle($('areaSeg')).backgroundColor===getComputedStyle($('scales')).backgroundColor"),true);
 });
});

describe("A result stays while the settings change",{concurrency:3},()=>{
 const NOTE="$('staleNote').offsetWidth?$('staleNote').textContent:''",URLS="[...state.outputs.values()].map(o=>o.url).join()";
 const go=(page,method)=>page.js(`state.chosen=['${method}'];update();void run(false)`);
 const set=(id,value)=>`$('${id}').value='${value}';$('${id}').dispatchEvent(new Event('${id==="format"||id==="first"?"change":"input"}'))`;
 const changes=phone=>check(phone?"on a phone":"on the computer",async({page})=>{
  await page.choose(B);await go(page,"photo");await page.until(DONE);
  const url=await page.js(URLS),strength=await page.js("$('strength').value"),format=await page.js("$('format').value");
  assert.equal(await page.js(NOTE),"");
  for(const [change,back] of [[set("strength",20),set("strength",strength)],[set("filmAmount",30),set("filmAmount",0)],[set("format",format==="png"?"jpg":"png"),set("format",format)],["state.chosen=['tone'];update()","state.chosen=['photo'];update()"]]){
   await page.js(change);assert.match(await page.js(NOTE),/Thiết lập đã đổi/,change);assert.equal(await page.js(URLS),url,change);
   assert.ok(await page.js("!!$('download').getAttribute('href')&&$('rightImg').src===state.outputs.get('photo').url"),change);
   await page.js(back);assert.equal(await page.js(NOTE),"",back);
  }
 },{phone});
 changes(true);changes(false);
 check("until the new one is there",async({page})=>{
  await page.choose(B);await go(page,"photo");await page.until(DONE);const url=await page.js(URLS);
  await page.js(set("strength",30));await go(page,"learned");await wait(700);
  assert.deepEqual([await page.js("busy()"),await page.js(URLS)],[true,url],"still working");
  await page.until("!busy()");
  assert.deepEqual(await page.js("[[...state.outputs.keys()].join(),"+NOTE+"]"),["learned",""]);
  assert.notEqual(await page.js(URLS),url);
 },{phone:false});
 check("and after Stop or an error",async({page})=>{
  await page.choose(B);await go(page,"photo");await page.until(DONE);const url=await page.js(URLS);
  await go(page,"learned");await wait(500);await page.js("$('cancel').click()");await page.until("!busy()");
  assert.equal(await page.js(URLS),url,"Stop");assert.match(await page.js(NOTE),/Thiết lập đã đổi/);
  await page.js("window.fetch=()=>Promise.reject(new TypeError('Failed to fetch'))");await go(page,"learned");await page.until("!busy()");
  assert.equal(await page.js(URLS),url,"no connection");
 },{phone:false});
 check("but not when size, part of the photo, or the photo itself changes",async({page})=>{
  for(const [name,change] of [["size","setScale(2)"],["marked part","areaMode(true)"],["frame","cropMode(true)"],["reset","$('reset').click()"]]){
   await page.choose(B);await page.js("$('reset').click()");await go(page,"photo");await page.until(DONE);
   await page.js(change);assert.equal(await page.js("state.outputs.size"),0,name);
   assert.equal(await page.js("!!$('download').offsetWidth"),false,name);
  }
  await page.js("$('reset').click()");await go(page,"photo");await page.until(DONE);await page.choose(A);assert.equal(await page.js("state.outputs.size"),0,"photo");
 },{phone:false});
 check("in a list, whose photos wait again and count again when it is changed back",async({page})=>{
  const states="batch.items.map(i=>i.row.dataset.state).join()";
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));
  await page.js("batch.items[0].open.click()");await page.until("!busy()&&state.outputs.size===1");const before=await page.js("$('strength').value");
  await page.js(set("strength",20));
  assert.deepEqual(await page.js("["+states+",state.outputs.size,"+NOTE+"]"),["wait,wait",1,"Thiết lập đã đổi. Kết quả đang xem là của lần chạy trước."]);
  await page.js(set("strength",before));assert.deepEqual(await page.js("["+states+","+NOTE+"]"),["done,done",""]);
 },{phone:false});
 const next=phone=>check("and the filled button is the next step "+(phone?"on a phone":"on the computer"),async({page})=>{
  const save=phone?"share":"download";
  const filled=id=>page.js(`(([r,g,b])=>r+g+b<380)(getComputedStyle($('${id}')).backgroundColor.match(/[0-9.]+/g).map(Number))`);
  await page.choose(B);await go(page,"photo");await page.until(DONE);await wait(300);
  assert.deepEqual([await filled("run"),await filled(save)],[false,true],"just finished");
  await page.js(set("strength",20));await wait(300);
  assert.deepEqual([await filled("run"),await filled(save)],[true,false],"changed");
 },{phone});
 next(true);next(false);
 check("in the video tab too, also after another part is chosen",async({page})=>{
  const NOTE="$('vStaleNote').offsetWidth?$('vStaleNote').textContent:''",shown="[showing(),!!$('vDownload').offsetWidth]";
  await page.js("showTab('video')");await page.until("!!v.clip&&!vBusy()");
  await page.js("v.chosen=['vsr_bicubic'];$('vLength').value=1;vUpdate();$('vRun').click()");await page.until("!!v.outputs&&!v.job",40);
  assert.equal(await page.js(NOTE),"");
  await page.js("v.scale=4;vUpdate()");assert.match(await page.js(NOTE),/Thiết lập đã đổi/);assert.deepEqual(await page.js(shown),[true,true]);
  await page.js("v.scale=2;vUpdate()");assert.equal(await page.js(NOTE),"");
  await page.js("$('vLength').value=2;$('vLength').dispatchEvent(new Event('input'))");await page.until("!showing()");
  assert.ok(await page.js("!!document.querySelector('#vChips button').offsetWidth"),"the way back to it");
  await page.js("document.querySelector('#vChips button').click()");await page.until("showing()");
  assert.match(await page.js(NOTE),/Thiết lập đã đổi/);
 },{phone:false});
});
