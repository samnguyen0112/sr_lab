// What phone.test.mjs and page.mjs need: the app, a stand-in for `tailscale serve`, and a browser without a window.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {existsSync,openSync,readFileSync} from "node:fs";
import {mkdtemp,rm} from "node:fs/promises";
import http from "node:http";
import {tmpdir} from "node:os";
import {dirname,join} from "node:path";
import {it} from "node:test";
import {fileURLToPath} from "node:url";

const HERE=dirname(fileURLToPath(import.meta.url)),ROOT=join(HERE,"..",".."),windows=process.platform==="win32";
const PYTHON=join(ROOT,".venv",...(windows?["Scripts","python.exe"]:["bin","python"]));
const IPHONE="Mozilla/5.0 (iPhone; CPU iPhone OS 18_5 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.5 Mobile/15E148 Safari/604.1";
if(typeof WebSocket==="undefined")throw Error("Node 22 or later is needed.");
export const example=name=>join(ROOT,"examples",name);
export const wait=ms=>new Promise(done=>setTimeout(done,ms));

function browserPath(){
 const programs=[process.env["ProgramFiles(x86)"],process.env.ProgramFiles,process.env.LOCALAPPDATA].filter(Boolean);
 const found=[process.env.SR_LAB_BROWSER,
  ...["Microsoft/Edge/Application/msedge.exe","Google/Chrome/Application/chrome.exe"].flatMap(p=>programs.map(dir=>join(dir,p))),
  "/usr/bin/google-chrome","/usr/bin/chromium","/usr/bin/chromium-browser","/usr/bin/microsoft-edge",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(p=>p&&existsSync(p));
 if(!found)throw Error("No Edge or Chrome found. Put its path in SR_LAB_BROWSER.");
 return found;
}
const freePort=()=>new Promise(done=>{const s=http.createServer().listen(0,"127.0.0.1",()=>{const {port}=s.address();s.close(()=>done(port))})});
async function patiently(work,what){
 for(const end=Date.now()+30000;Date.now()<end;await wait(100)){const got=await work().catch(()=>null);if(got)return got}
 throw Error(what+" did not start");
}
const ended=child=>new Promise(done=>{if(child.exitCode!==null||child.signalCode)done();else{child.on("exit",done);child.kill()}});

async function startApp(port,dir){
 const log=openSync(join(dir,"app.log"),"a");
 const child=spawn(PYTHON,[join(HERE,"slow_app.py"),"--port",String(port),"--output",join(dir,"results")],
  {cwd:dir,env:{...process.env,TEMP:dir,TMP:dir,TMPDIR:dir},stdio:["ignore",log,log]});
 await patiently(()=>fetch(`http://127.0.0.1:${port}/manifest.webmanifest`),"The app");
 return child;
}
function startProxy(appPort){
 // Like tailscale serve: another host name than localhost, and 502 when the app is closed.
 const proxy={asked:[],fail:()=>false,hang:()=>false},sockets=new Set;
 const server=http.createServer((req,res)=>{
  proxy.asked.push(req.method+" "+req.url);
  if(proxy.fail(req))return req.socket.destroy();
  if(proxy.hang(req))return;
  const host="127.0.0.1:"+appPort,headers={...req.headers,host};
  // Safari follows the Fetch standard: from a page without referrers, sendBeacon carries no origin. Chromium sends it.
  if(req.method==="POST"&&headers["sec-fetch-mode"]==="no-cors")headers.origin="null";
  else if(headers.origin==="http://"+req.headers.host)headers.origin="http://"+host;
  const on=http.request({port:appPort,host:"127.0.0.1",path:req.url,method:req.method,headers},r=>{res.writeHead(r.statusCode,r.headers);r.pipe(res)});
  on.on("error",()=>{if(res.headersSent)res.destroy();else{res.writeHead(502);res.end()}});
  req.pipe(on);
 });
 server.on("connection",s=>{sockets.add(s);s.on("close",()=>sockets.delete(s))});
 return Object.assign(proxy,{
  count:what=>proxy.asked.filter(q=>q.startsWith(what)).length,
  up:port=>new Promise(done=>server.listen(port,"127.0.0.1",done)),
  down:()=>new Promise(done=>{server.close(done);for(const s of sockets)s.destroy()})
 });
}
async function openPage(dir,url,phone){
 const port=await freePort(),child=spawn(browserPath(),["--headless=new","--remote-debugging-port="+port,"--user-data-dir="+join(dir,"browser"),
  "--no-first-run","--disable-extensions","--disable-sync","--disable-background-networking","about:blank"],{stdio:"ignore"});
 const tab=await patiently(async()=>(await(await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t=>t.type==="page"),"The browser");
 const socket=new WebSocket(tab.webSocketDebuggerUrl),calls=new Map,errors=[];let last=0;
 await new Promise(done=>socket.onopen=done);
 const send=(method,params={})=>new Promise((ok,no)=>{calls.set(++last,[ok,no]);socket.send(JSON.stringify({id:last,method,params}))});
 socket.onmessage=({data})=>{
  const m=JSON.parse(data);
  if(m.id){const [ok,no]=calls.get(m.id);calls.delete(m.id);if(m.error)no(Error(m.error.message));else ok(m.result)}
  else if(m.method==="Runtime.exceptionThrown")errors.push(m.params.exceptionDetails.exception?.description||m.params.exceptionDetails.text);
  else if(m.method==="Page.javascriptDialogOpening")send("Page.handleJavaScriptDialog",{accept:true}); // "Leave site?"
 };
 // Otherwise whoever waits for an answer would wait forever.
 socket.onclose=()=>{for(const [,no] of calls.values())no(Error("The browser is closed"));calls.clear()};
 for(const part of ["Page","Runtime","DOM"])await send(part+".enable");
 const resize=(width,height)=>send("Emulation.setDeviceMetricsOverride",{width,height,deviceScaleFactor:phone?2:1,mobile:phone});
 await (phone?resize(393,700):resize(1280,800));
 if(phone){
  await send("Emulation.setTouchEmulationEnabled",{enabled:true,maxTouchPoints:5});
  await send("Emulation.setUserAgentOverride",{userAgent:IPHONE});
 }
 const js=async text=>{
  const r=await send("Runtime.evaluate",{expression:text,awaitPromise:true,returnByValue:true});
  if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
  return r.result.value;
 };
 const until=async(text,seconds=20)=>{
  for(const end=Date.now()+seconds*1000;Date.now()<end;await wait(50))if(await js(text).catch(()=>false))return;
  throw Error("Waited in vain for: "+text);
 };
 const loaded="document.readyState==='complete'&&typeof keep==='object'";
 const page={js,until,errors,resize,
  reload:async()=>{await js("window.old=true");await send("Page.reload");await until("!window.old&&"+loaded)},
  choose:async(...names)=>{
   const {root}=await send("DOM.getDocument"),{nodeId}=await send("DOM.querySelector",{nodeId:root.nodeId,selector:"#file"});
   await send("DOM.setFileInputFiles",{nodeId,files:names.map(example)});
   await until("!busy()&&"+(names.length>1?"batch.items.length==="+names.length:`state.source.file.name===${JSON.stringify(names[0])}`));
  },
  close:async()=>{
   const gone=new Promise(done=>child.exitCode===null?child.on("exit",done):done());
   send("Browser.close").catch(()=>{});
   await Promise.race([gone,wait(5000)]);await ended(child);
  }
 };
 await send("Page.navigate",{url});
 await until(loaded+"&&!!state.source&&!busy()");
 return page;
}

/** Everything new for one test, gone after it. Without phone: the page as opened on the computer itself. */
export async function start(t,{phone=true}={}){
 const dir=await mkdtemp(join(tmpdir(),"sr-lab-test-")),port=await freePort(),outside=await freePort(),proxy=startProxy(port);
 let app,page;
 t.after(async()=>{
  if(!t.passed)t.diagnostic("Log of the app:\n"+readFileSync(join(dir,"app.log"),"utf8").slice(-2000));
  await page?.close();await proxy.down();if(app)await ended(app);
  await rm(dir,{recursive:true,force:true,maxRetries:20,retryDelay:200});
 });
 await proxy.up(outside);app=await startApp(port,dir);
 page=await openPage(dir,phone?`http://phone.localhost:${outside}/`:`http://127.0.0.1:${port}/`,phone);
 return {page,proxy,
  offline:async ms=>{await proxy.down();await wait(ms);await proxy.up(outside)},
  restart:async()=>{await ended(app);app=await startApp(port,dir)},
  cancel:job=>fetch(`http://127.0.0.1:${port}/api/cancel`,{method:"POST",body:new URLSearchParams({job})})};
}

/** One test with its own app and browser. An error on the page fails it too. */
export function check(name,test,options){
 it(name,{timeout:90000},async t=>{
  const all=await start(t,options);
  await test(all);
  assert.deepEqual(all.page.errors,[]);
 });
}
