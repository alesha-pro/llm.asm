const fs=require('node:fs'), crypto=require('node:crypto'), path=require('node:path');
const file=process.argv[2]; if(!file) throw Error('Usage: node reproduce.cjs /path/to/converter.js');
const hash=crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
if(hash!=='8137cdf0949444f5e7cec215befc9391d768701c9dafc5f93adcf3d0e58ba708') throw Error('SHA256 mismatch');
const cv=require(path.resolve(file)); const st=cv.selfTest(); if(!st.ok) throw Error('selfTest failed');
const train=['Tôi yêu tiếng Việt.','Tiếng Việt là ngôn ngữ của chúng ta.','Học tiếng Việt mỗi ngày.','Máy tính xử lý ngôn ngữ.'];
const test=['Chúng ta học mỗi ngày.','Tôi học ngôn ngữ.'];
const norm=s=>{const x=cv.fromCqn(s.normalize('NFC')).cvss;if(/[^\x00-\x7f]/.test(x))throw Error('non-ASCII CVSS');return x.toLowerCase().replace(/[^a-z]+/g,' ').trim()};
const A='abcdefghijklmnopqrstuvwxyz ', m=Array.from({length:27},()=>Array(27).fill(0));
const tr=train.map(norm), te=test.map(norm); for(const s of tr)for(let i=1;i<s.length;i++){let a=A.indexOf(s[i-1]),b=A.indexOf(s[i]);m[b][a]=Math.min(127,m[b][a]+1)}
const pred=i=>{let scores=m.map(r=>r[i]),v=Math.max(...scores);return v>0?scores.indexOf(v):-1};
let correct=0,total=0;for(const s of te)for(let i=1;i<s.length;i++){correct+=+(pred(A.indexOf(s[i-1]))===A.indexOf(s[i]));total++}
const report={version:cv.VERSION,sha256:hash,selfTest:st,audit:cv.audit(),example:cv.fromCqn('Tôi yêu tiếng Việt'),train:tr,test:te,correct,total,weights:m,note:'Synthetic document split; not independent benchmark. Case and punctuation discarded.'};
fs.writeFileSync('repro-local.json',JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify({...report,weights:undefined},null,2));
