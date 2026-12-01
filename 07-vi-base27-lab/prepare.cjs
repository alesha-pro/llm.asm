// Local converter only: never redistribute the proprietary converter.
const fs=require("node:fs"), path=require("node:path"), crypto=require("node:crypto");
const [file,input,output]=process.argv.slice(2);
if(!file||!input||!output) throw Error("node prepare.cjs converter.js input.txt output.txt");
const bytes=fs.readFileSync(file);
const hash=crypto.createHash("sha256").update(bytes).digest("hex");
if(hash!=="8137cdf0949444f5e7cec215befc9391d768701c9dafc5f93adcf3d0e58ba708") throw Error("converter SHA256 mismatch");
const cv=require(path.resolve(file));
if(cv.VERSION!=="5.0.0-audit-safe"||!cv.selfTest().ok) throw Error("converter failed");
const original=fs.readFileSync(input,"utf8");
const encoded=cv.fromCqn(original.normalize("NFC")).cvss;
if(/[^\x00-\x7f]/u.test(encoded)) throw Error("unsupported non-ASCII output");
const normalized=encoded.toLowerCase().replace(/[^a-z]+/g," ").trim();
if(normalized.length<2) throw Error("corpus too short");
fs.writeFileSync(output,normalized,"utf8");
console.log(JSON.stringify({version:cv.VERSION,hash,originalChars:original.length,encodedChars:encoded.length,trainingChars:normalized.length,lossy:true}));
