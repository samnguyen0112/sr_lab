/* A phone locks, loses its connection, or throws the page away, while the computer goes on working.
   Run with: node --test tests/browser/phone.test.mjs  (Node 22 or later, and Edge or Chrome)
   In slow_app.py "learned" takes 4 seconds, "ml_denoise" 40, and "photo" no time at all. */
import assert from "node:assert/strict";
import {describe} from "node:test";
import {check,wait} from "./setup.mjs";
import "./page.mjs";

const A="astronaut-noise.png",B="nasa-astronaut.png",C="v4-anh-nho-tham-chieu.png";
const RESTORE="POST /api/restore",KEPT="caches.has('sr-lab-run')",NOTICE="$('noticeText').textContent",SAVE="$('batchKeep').textContent";
const DONE="!!state.active&&!state.job",CLIP="!!v.clip&&!vBusy()";
const run=method=>`state.chosen=['${method}'];update();void run(false)`;
const runList=method=>`state.chosen=['${method}'];update();void runBatch()`;
const listDone=n=>`batch.items.length===${n}&&!busy()&&!batch.fetching&&batch.items.every(i=>i.saved)`;

async function startVideo(page,seconds=5){
 await page.js("showTab('video')");await page.until(CLIP);
 await page.js(`v.chosen=['vsr_bicubic'];$('vLength').value=${seconds};vUpdate();$('vRun').click()`);
 await page.until("v.percent>0");
 return page.js("v.job");
}
const share=(page,name)=>page.js(`fetch('/api/sample').then(async r=>(await caches.open('sr-lab-shared')).put('/share/0',new Response(await r.blob(),{headers:{'Content-Type':'image/png','X-Name':'${name}'}}))).then(()=>true)`);

describe("The page is thrown away",{concurrency:3},()=>{
 check("while a photo is worked on: everything is back and it is worked on once",async({page,proxy})=>{
  await page.choose(B);
  await page.js("setScale(2);$('filmAmount').value=20;$('strength').value=70;$('first').value='';cropMode(true);cropSet({x:100,y:120,w:300,h:200});parameterChange()");
  const now="JSON.stringify([settings(),crop.box,state.chosen,state.source.file.size])",before=await page.js(now);
  await page.js("void run(false)");await wait(800);await page.reload();await page.until(DONE);
  assert.equal(await page.js(now),before);
  assert.deepEqual(await page.js("(o=>[o.w,o.h,!!o.cut])(state.outputs.get(state.active))"),[600,400,true]);
  assert.equal(proxy.count("POST /api/upscale"),1);
 });
 check("after the result: it is shown again, until another photo is opened",async({page,proxy})=>{
  const size="state.outputs.get(state.active).size";
  await page.choose(B);await page.js(run("photo"));await page.until(DONE);const before=await page.js(size);
  await page.reload();await page.until(DONE);
  assert.equal(await page.js(size),before);
  assert.equal(proxy.count(RESTORE),1);
  await page.choose(C);await wait(300);await page.reload();await page.until("!!state.source&&!busy()");
  assert.deepEqual([await page.js("isDemo()"),await page.js(KEPT)],[true,false]);
 });
 check("with a marked area",async({page})=>{
  const sum="area.mask.reduce((s,v)=>s+v,0)";
  await page.choose(A);await page.js("areaMode(true)");await page.until("!!area.mask&&!!area.image");
  await page.js("areaBrush(200,200,400,300,60,false);areaPaint();areaChanged()");const before=await page.js(sum);
  await page.js(run("learned"));await wait(400);await page.reload();await page.until(DONE);
  assert.ok(before>0);
  assert.equal(await page.js(sum),before);
  assert.ok(await page.js("area.on&&!!state.outputs.get(state.active).area"));
 });
 check("and the computer has lost the result: the photo is back, nothing runs by itself",async({page,proxy,restart})=>{
  await page.choose(B);await page.js(run("photo"));await page.until(DONE);await restart();
  await page.reload();await page.until(`!busy()&&state.source?.file.name==='${B}'&&!!${NOTICE}`);
  assert.match(await page.js(NOTICE),/tải lại/);
  assert.equal(await page.js("!!state.active"),false);
  assert.equal(proxy.count(RESTORE),1);
  await page.choose(A,C);await wait(300);
  assert.equal(await page.js(KEPT),false,"photos added later take its place");
 });
 check("for more than an hour: nothing is brought back",async({page})=>{
  await page.choose(B);await page.js(run("photo"));await page.until(DONE);await wait(300);
  await page.js("caches.open('sr-lab-run').then(async c=>{const n=await(await c.match('/run/note')).json();n.at-=2*3600e3;await c.put('/run/note',new Response(JSON.stringify(n)))})");
  await page.reload();await page.until("!!state.source&&!busy()");
  assert.deepEqual([await page.js("isDemo()"),await page.js(KEPT)],[true,false]);
 });
 check("during a list: it goes on, and knows what is saved already",async({page,proxy})=>{
  await page.choose(A,B,C);await page.js(runList("learned"));
  await page.until("batch.items.filter(i=>i.saved).length===1&&batch.items[1].running");await wait(300);const id=await page.js("batch.id");
  await page.reload();await page.until(listDone(3));
  assert.equal(await page.js("batch.id"),id);
  assert.match(await page.js(SAVE),/Lưu 3 ảnh/);
  await page.js("batch.items[0].saved.kept=true;keepNote()");await wait(300);
  await page.reload();await page.until(listDone(3));
  assert.match(await page.js(SAVE),/Lưu 2 ảnh/);
  assert.equal(proxy.count(RESTORE),3);
  await page.js("$('batchClose').click()");await wait(300);
  assert.equal(await page.js(KEPT),false);
 });
 check("after a list: new settings give new results",async({page,proxy})=>{
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));const before=await page.js("batch.items[0].saved.size");
  await page.reload();await page.until(listDone(2));
  await page.js("$('strength').value=100;parameterChange();runBatch()");await page.until(listDone(2));
  assert.equal(proxy.count(RESTORE),4);
  assert.notEqual(await page.js("batch.items[0].saved.size"),before);
 });
 check("after one photo of a list was tried with something else: the list is back",async({page})=>{
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));
  await page.js(run("tone"));await page.until(DONE);await wait(300);
  await page.reload();await page.until("!!state.source&&!busy()&&!batch.fetching");
  assert.equal(await page.js("batch.items.length"),2);
  assert.match(await page.js(SAVE),/Lưu 2 ảnh/);
 });
 check("and Stop still reaches the run",async({page})=>{
  await page.choose(B);await page.js(run("ml_denoise"));await wait(800);await page.reload();await page.until("!!state.job");
  await page.until("/%/.test($('progressText').textContent)",8);
  await page.js("$('cancel').click()");await page.until("!busy()",8);
  await page.js(run("photo"));await page.until(DONE,10); // it would wait for the old run otherwise
 });
 check("after Stop: nothing runs by itself",async({page,proxy})=>{
  await page.choose(B);await page.js(run("ml_denoise"));await wait(800);await page.js("$('cancel').click()");await page.until("!state.job");await wait(300);
  await page.reload();await page.until(`!busy()&&state.source?.file.name==='${B}'`);await wait(500);
  assert.equal(await page.js("!!state.active||busy()"),false);
  assert.equal(proxy.count(RESTORE),1);
 });
 check("after the page gave up on the connection: it waits for the computer",async({page,proxy})=>{
  await page.choose(B);await page.js(run("learned"));await wait(800);await page.js("keepDone();state.job=null");await wait(300);
  await page.reload();await page.until(DONE);
  assert.equal(proxy.count(RESTORE),1);
 });
 check("to open a photo shared from another app: the photo run ends",async({page})=>{
  await page.choose(B);await page.js(run("ml_denoise"));await wait(800);await share(page,"shared.png");
  await page.reload();await page.until("!busy()&&state.source?.file.name==='shared.png'");
  await page.js(run("photo"));await page.until(DONE,10);
 });
 check("to open a photo shared from another app: the video goes on",async({page})=>{
  const job=await startVideo(page);await share(page,"shared.png");
  await page.reload();await page.until("!busy()&&state.source?.file.name==='shared.png'");
  assert.deepEqual(await page.js("[v.job,tab]"),[job,"photo"]);
 });
 check("during a video: it is followed, then shown",async({page,proxy})=>{
  const job=await startVideo(page,2);await page.reload();await page.until("!!v.job||!!v.outputs");
  assert.equal(await page.js("keep.note?.job"),job);
  await page.until("!!v.outputs&&!v.job",40);
  assert.ok(await page.js("tab==='video'&&!!$('vDownload').getAttribute('href')&&v.scale===2"));
  await wait(300);await page.reload();await page.until("!!v.outputs&&!v.job");
  assert.equal(proxy.count("POST /api/video/run"),1);
 });
 check("during a video, and the connection is not back at once",async({page,proxy})=>{
  const job=await startVideo(page);let since=0,failed=0; // by time, because the browser itself tries again as well
  proxy.fail=q=>{if(q.url==="/resume.js")since=Date.now();return since&&Date.now()-since<2500&&q.url.includes("/api/video/job/")&&!!++failed};
  await page.reload();await page.until("!!v.job||!!v.outputs");
  assert.ok(failed>0);
  assert.equal(await page.js("keep.note?.job"),job);
 });
 check("during a video that ends badly: the page says why",async({page,proxy,cancel})=>{
  const job=await startVideo(page);await wait(300);
  await page.js("window.follow=()=>new Promise(()=>{})"); // the page does not hear of it any more
  proxy.hang=q=>q.url.includes("/api/video/job/");await wait(600);await cancel(job);await wait(600);
  await page.reload();proxy.hang=()=>false;
  await page.until(`/Đã dừng xử lý/.test(${NOTICE})`,15);
  assert.equal(await page.js(KEPT),false);
 });
 check("during a video measurement: nobody could fetch it, so it ends",async({page})=>{
  await page.js("showTab('video')");await page.until(CLIP);await page.js("v.scale=1;vUpdate();$('vBench').click()");await page.until("!!v.job");await wait(500);
  const job=await page.js("v.job");await page.reload();
  await page.js(`(async()=>{do{await pause(200);window.ended=(await(await fetch('/api/video/job/${job}')).json()).state}while(ended==="running")})()`);
  assert.equal(await page.js("ended"),"cancelled");
 });
});

describe("The page stays",{concurrency:3},()=>{
 check("and the connection breaks: it says so and gets the result",async({page,proxy,offline})=>{
  await page.choose(B);await page.js(run("learned"));await wait(800);
  const back=offline(2500);await page.until("/nối lại/.test($('progressText').textContent)",6);
  await back;await page.until(DONE);
  assert.equal(proxy.count(RESTORE),1);
 });
 check("and a connection dies without a word: it asks again",async({page,proxy,offline})=>{
  await page.js("window.later=setTimeout;window.setTimeout=(f,ms,...more)=>later(f,ms===15000?1500:ms,...more);true"); // not the whole wait
  let hung=0;proxy.hang=q=>q.url.includes("/api/reply/")&&hung++<1;
  await page.choose(B);await page.js(run("learned"));await wait(800);await offline(1000);await page.until(DONE,15);
  assert.ok(hung>1);
  assert.equal(proxy.count(RESTORE),1);
 });
 check("and the user looks at other apps during a slow upload: it is not given up",async({page})=>{
  await page.js(`window.later=setTimeout;window.setTimeout=(f,ms,...more)=>later(f,0,...more);window.gone=false;window.sent=0;window.end="";
   Object.defineProperty(document,"hidden",{get:()=>gone,configurable:true});
   window.fetch=(url,o)=>o?.method==="POST"?(sent++,new Promise((_,no)=>o.signal.addEventListener("abort",()=>no(Error("cut"))))):Promise.resolve(new Response("",{status:404}));
   void deliver("/api/restore",new FormData(),new AbortController().signal).catch(e=>{end=e.message})`);
  for(let n=0;n<4;n++){await page.js("for(gone of [true,false])document.dispatchEvent(new Event('visibilitychange'))");await wait(300)}
  assert.deepEqual(await page.js("[sent,end]"),[5,""]);
 });
 check("and a video gets no answer for too long: that counts as offline",async({page})=>{
  await page.js("window.later=setTimeout;window.setTimeout=(f,ms,...more)=>later(f,0,...more);window.fetch=()=>Promise.reject(new DOMException('signal timed out','TimeoutError'))");
  assert.equal(await page.js("follow('x','y').then(()=>'',e=>e.name)"),"TypeError");
 });
 check("and the photo list is closed during a video: the video is not forgotten",async({page})=>{
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));const job=await startVideo(page);
  await page.js("showTab('photo');$('batchClose').click()");await wait(200);
  assert.equal(await page.js("keep.note?.job"),job);
 });
 check("and a second video is refused: the first is not forgotten",async({page})=>{
  const job=await startVideo(page);
  await page.js("v.job=null;vUpdate();$('vRun').click()");await page.until("!$('vNotice').hidden");
  assert.match(await page.js("$('vNoticeText').textContent"),/đang được xử lý/);
  assert.equal(await page.js("keep.note?.job"),job);
 });
 check("without room on the phone: the run works all the same",async({page})=>{
  await page.choose(B);await page.js("CacheStorage.prototype.open=()=>Promise.reject(new DOMException('','QuotaExceededError'));"+run("photo"));await page.until(DONE);
  assert.ok(await page.js("$('notice').hidden"));
 });
 check("on the computer itself nothing is kept",async({page})=>{
  await page.choose(B);await page.js(run("photo"));await page.until(DONE);
  assert.deepEqual([await page.js("keep.on"),await page.js(KEPT)],[false,false]);
  await page.js("location.hash='#video'");await page.reload();await page.until(CLIP);
  assert.deepEqual(await page.js("[tab,v.sample]"),["video","plain"]);
 },{phone:false});
 check("and a video finishes while the Photo tab is open: Photo is unlocked",async({page})=>{
  await page.choose(B);await startVideo(page,1);await page.js("showTab('photo')");
  assert.equal(await page.js("$('run').disabled"),true);
  assert.match(await page.js("$('frameAlert').textContent"),/Tab Video đang xử lý/);
  await page.until("!v.job&&!!v.outputs&&$('vProgress').hidden",40);
  assert.deepEqual(await page.js("[$('run').disabled,$('frameAlert').hidden]"),[false,true]);
 });
 check("and dropping the last photo clears the list just like Close",async({page})=>{
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));
  const id=await page.js("batch.id");
  await page.js("document.querySelector('#batchList .drop').click()");await wait(200);
  assert.deepEqual(await page.js("[batch.items.length,batch.id,!!batch.folder]"),[1,id,true]);
  await page.js("document.querySelector('#batchList .drop').click()");await wait(200);
  assert.deepEqual(await page.js("[batch.items.length,batch.id,batch.folder,batch.shown]"),[0,"",null,null]);
  assert.equal(await page.js(KEPT),false);
  await page.choose(A,B);await page.js(runList("photo"));await page.until(listDone(2));const job=await startVideo(page);
  await page.js("showTab('photo');for(const b of [...document.querySelectorAll('#batchList .drop')])b.click()");await wait(200);
  assert.equal(await page.js("keep.note?.job"),job);
 });
 check("and Stop ends a video",async({page})=>{
  await startVideo(page,5);await page.js("$('vCancel').click()");
  await page.until("!v.job&&/Đã dừng/.test($('vNoticeText').textContent)",5);
 });
 check("and Stop frees the computer for the next photo",async({page})=>{
  await page.choose(B);await page.js(run("ml_denoise"));await wait(800);
  await page.js("$('cancel').click()");await page.until("!busy()",5);
  await page.js(run("photo"));await page.until(DONE,10);
 });
 check("and the browser sends the same request twice: it is worked on once",async({page,proxy})=>{
  await page.choose(B);
  await page.js(`const real=window.fetch;window.fetch=(url,o)=>{
   if(!o?.headers?.["X-Ticket"])return real(url,o);
   real(url,{...o,signal:undefined}).catch(()=>{});
   return new Promise((ok,no)=>setTimeout(()=>real(url,o).then(ok,no),500));
  };true`);
  await page.js(run("learned"));await page.until(DONE,15);
  assert.ok(await page.js("$('notice').hidden"));
  assert.equal(proxy.count(RESTORE),2);
  assert.ok(proxy.count("GET /api/reply/")>=1);
 });
});
