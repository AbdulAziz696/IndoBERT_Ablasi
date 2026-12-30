/**
 * Laporan lokal seleksi P3. Node.js dengan @oai/artifact-tool dari runtime.
 * Jalankan node excel.mjs, kemudian node excel.mjs --cek untuk uji salinan di memori.
 * Pada instalasi Codex, tautkan lokal/excel/node_modules ke paket Node bawaan.
 */
import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import assert from "node:assert/strict";

const root = path.dirname(fileURLToPath(import.meta.url));
const scratch = path.join(root, "lokal", "excel");
const target = path.join(root, "lokal", "Tinjau_IndoBERT.xlsx");
await fs.mkdir(scratch, {recursive: true});
const resolveLocal = createRequire(path.join(scratch, "runtime.cjs")).resolve;
const {Workbook, SpreadsheetFile, FileBlob} = await import(
  pathToFileURL(resolveLocal("@oai/artifact-tool")).href
);
const stages = ["P0_raw", "P1_temperature", "P2_neutral", "P3_temperature_neutral"];
const labels = ["Negatif", "Netral", "Positif"];
const scoreColumns = ["p_negatif", "p_netral", "p_positif"];
const actions = ["P0  Awal", "P1  Suhu", "P2  Pergeseran netral", "P3  Suhu dan pergeseran"];
const threshold = 0.15;
const source = "oof_P3_temperature_neutral.csv";
const rgb = {ink:"#16334A", blue:"#235A70", muted:"#4C6672", border:"#A5C6CE",
             pale:"#E3F2F3", band:"#F1F5F7", note:"#FDF0BC", red:"#982828"};
const face = "Helvetica Neue";
const style = (bold=false, color=rgb.ink, size=10) => ({name:face, bold, color, size});
const eq = (a,b) => assert.ok(typeof a==="number" && Math.abs(a-b)<1e-9, String(a)+" vs "+String(b));
const cell = (s, ref) => s.getRange(ref);
const val = (s, ref, x) => {cell(s,ref).values=[[x]];};
const fx = (s, ref, x) => {cell(s,ref).formulas=[[x]];};
const get = (s, ref) => cell(s,ref).values[0][0];
const right = (s, range, fmt) => {
  const z = cell(s,range);
  z.format.horizontalAlignment="right";
  if(fmt) z.setNumberFormat(fmt);
};

// Kedua CSV yang diproduksi kalibrasi.py hanya berisi kode dan angka.
// Tolak perubahan skema, kolom kutipan, ID ganda, atau baris yang hilang.
async function records(file) {
  const txt=(await fs.readFile(path.join(root,file),"utf8")).replace(/^\uFEFF/,"").trimEnd();
  assert.ok(!txt.includes('"'), "Periksa skema CSV kalibrasi.");
  const [top,...lines]=txt.split(/\r?\n/);
  const keys=top.split(",");
  return lines.map(line=>{
    const parts=line.split(",");
    assert.equal(parts.length,keys.length);
    return Object.fromEntries(parts.map((v,i)=>[keys[i],v]));
  });
}

const rows=await records("lokal/kalibrasi/"+source);
const variants=await records("hasil/kalibrasi/ringkas.csv");
assert.deepEqual(variants.map(r=>r.name),stages);
assert.equal(rows.length,11251);
assert.equal(new Set(rows.map(r=>r.id_ulasan)).size,rows.length);
for(const r of rows){
  const p=scoreColumns.map(k=>Number(r[k])).sort((a,b)=>b-a);
  eq(p[0]-p[1],+r.margin);
  eq(p[0]+p[1]+p[2],1);
  assert.equal(labels[+r.y],r.aktual);
  assert.equal(labels[+r.pred],r.prediksi);
  assert.ok(/^[1-5]$/.test(r.fold) && /^[a-z0-9_]/i.test(r.id_ulasan) &&
            /^[a-z0-9_]/i.test(r.id_tempat));
}
// Daftar kerja menempatkan skor terdekat di atas, tanpa mengubah CSV asli.
rows.sort((a,b)=>Number(a.margin)-Number(b.margin));
const start=8, end=start+rows.length-1;
function expected(t, className=null){
  const a=className ? rows.filter(x=>x.aktual===className) : rows;
  const e=a.filter(x=>x.aktual!==x.prediksi);
  const b=a.filter(x=>+x.margin<t);
  const f=b.filter(x=>x.aktual!==x.prediksi).length;
  return [a.length,b.length,a.length-b.length,(a.length-b.length)/a.length,
          e.length,e.length-f,b.length===a.length?"n.a.":(e.length-f)/(a.length-b.length),f];
}

function page(s,title,widths,n) {
  s.showGridLines=false;
  const last=String.fromCharCode(64+widths.length);
  const body=cell(s,"A1:"+last+n);
  body.format.font=style();
  body.format.verticalAlignment="center";
  body.format.rowHeight=16;
  widths.forEach((w,i)=>s.getCell(0,i).format.columnWidth=w);
  cell(s,"A1").format.rowHeight=7;
  val(s,"B2",title);
  const heading=cell(s,"B2:"+last+"2");
  heading.format.borders={bottom:{style:"thin",color:rgb.border}};
  heading.format.rowHeight=24;
  cell(s,"B2").format.font=style(true,rgb.ink,14);
  val(s,"B3",s.name);
  cell(s,"B3").format.font=style(false,rgb.muted);
  cell(s,"A4").format.rowHeight=8;
}

function note(s,ref,text){
  val(s,ref,text);
  cell(s,ref).format.font={...style(false,rgb.muted),italic:true};
}
function band(s,n,upto,title){
  const b=cell(s,"B"+n+":"+upto+n);
  b.format.fill=rgb.pale;
  b.format.borders={preset:"outside",style:"thin",color:rgb.border};
  b.format.rowHeight=19;
  val(s,"B"+n,title);
  cell(s,"B"+n).format.font=style(true,rgb.blue);
  val(s,"A"+n,"x");
  cell(s,"A"+n).format.font=style(false,"#BDD0D8");
  cell(s,"A"+(n+1)).format.rowHeight=6;
}

function header(s,ref,fields,ht=25){
  const b=cell(s,ref);
  b.values=[fields];
  b.format.fill=rgb.band;
  b.format.font=style(true);
  b.format.horizontalAlignment="center";
  b.format.wrapText=true;
  b.format.rowHeight=ht;
}

function buildSummary(s) {
  page(s,"Tinjauan prediksi sentimen IndoBERT",[2,29,14,16,14,15,15,15,16,16],34);
  val(s,"B5","Ambang margin P3");
  cell(s,"B5").format.font=style(true);
  val(s,"C5",threshold);
  const driver=cell(s,"C5");
  driver.format.fill=rgb.note;
  driver.format.font=style(true,"#785306");
  driver.format.rowHeight=21;
  right(s,"C5","0.00##");
  driver.dataValidation={rule:{type:"decimal",operator:"between",formula1:0,formula2:1}};
  fx(s,"D5",'=IF(AND(COUNT(C5)=1,C5>=0,C5<=1),"Valid","Periksa nilai")');
  cell(s,"D5").format.horizontalAlignment="center";
  cell(s,"D5").conditionalFormats.addCustom('=D5<>"Valid"',{
    fill:"#FCE2E2",font:{color:rgb.red,bold:true}});
  val(s,"E5","Masukkan 0 hingga 1. Nilai 0 menonaktifkan peninjauan.");
  note(s,"B6","Jika selisih dua skor tertinggi lebih kecil dari ambang, kolom Hasil laporan pada Prediksi menampilkan needs_review.");
  band(s,8,"J","P3 berdasarkan label aktual dari rating");
  header(s,"B10:J10",["Kelas","Ulasan","Perlu tinjauan","Otomatis","Cakupan\notomatis","Salah\nseluruhnya","Salah\notomatis","Risiko\notomatis","Salah dalam\ntinjauan"],30);
  cell(s,"B11:B14").values=[...labels,"Seluruh kelas"].map(x=>[x]);
  const bounded=k=>"Prediksi!$"+k+"$"+start+":$"+k+"$"+end;
  const actual=bounded("C"), status=bounded("F"), error=bounded("G");
  const whenValid=formula=>'=IF($D$5="Valid",'+formula+',"n.a.")';
  for(let i=11;i<=14;i++){
    const all=i===14;
    const total=k=>"SUM("+k+"11:"+k+"13)";
    const labelsInScope=actual+",$B"+i;
    const reviewed=labelsInScope+','+status+',"needs_review"';
    const parts=[
      "="+(all?total("C"):"COUNTIFS("+labelsInScope+")"),
      whenValid(all?total("D"):"COUNTIFS("+reviewed+")"),
      whenValid("C"+i+"-D"+i),
      whenValid('IF(C'+i+'=0,"n.a.",E'+i+'/C'+i+')'),
      "="+(all?total("G"):"SUMIFS("+error+","+labelsInScope+")"),
      whenValid("G"+i+"-J"+i),
      whenValid('IF(E'+i+'=0,"n.a.",H'+i+'/E'+i+')'),
      whenValid(all?total("J"):"SUMIFS("+error+","+reviewed+")"),
    ];
    cell(s,"C"+i+":J"+i).formulas=[parts];
  }
  right(s,"C11:J14","#,##0");
  for(const k of ["F","I"]) right(s,k+"11:"+k+"14","0.00%");
  const total=cell(s,"B14:J14");
  total.format.font=style(true);
  total.format.fill=rgb.band;
  total.format.borders={top:{style:"thin",color:rgb.border}};
  note(s,"B15","Cakupan adalah proporsi ulasan yang diputuskan otomatis. Risiko adalah proporsi kesalahan di antara keputusan otomatis.");
  band(s,17,"H","Perbandingan seluruh prediksi luar sebelum peninjauan");
  header(s,"B19:H19",["Metode","F1 negatif","F1 netral","F1 positif","F1 makro","Akurasi","NLL"],19);
  cell(s,"B20:H23").values=variants.map((v,i)=>[
    actions[i],+v.f1_neg,+v.f1_neu,+v.f1_pos,+v.f1_macro,+v.accuracy,+v.loss]);
  right(s,"C20:H23","0.0000");
  right(s,"G20:G23","0.00%");
  right(s,"H20:H23","0.00000");
  note(s,"B24","NLL mengukur kerugian logaritmik. Nilai yang lebih rendah menunjukkan skor kelas aktual yang lebih baik.");
  band(s,26,"G","F1 makro rata-rata pada lima fold");
  header(s,"B28:G28",["Metode","Latih","Validasi\ninternal","Selisih","Fold luar","Simpangan\nbaku luar"],30);
  for(let k=0;k<4;k++){
    const n=29+k, v=variants[k];
    fx(s,"B"+n,"=B"+(n-9));
    cell(s,"C"+n+":D"+n).values=[[+v.train_f1,+v.val_f1]];
    fx(s,"E"+n,"=C"+n+"-D"+n);
    cell(s,"F"+n+":G"+n).values=[[+v.outer_mean,+v.outer_sd]];
  }
  right(s,"C29:G32","0.0000");
  note(s,"B33","Selisih dihitung dari F1 latih dikurangi F1 validasi. Data uji akhir tidak digunakan.");
  note(s,"B34","Sumber perbandingan P0 hingga P3 berasal dari ringkas.csv pada tahap kalibrasi.");
}

function buildRows(s){
  page(s,"Keputusan per ulasan untuk P3",[2,10,15,16,15,24,13,31,99],end);
  note(s,"B5","Data berasal dari "+source+". Nilai 1 pada kolom Salah menunjukkan perbedaan antara prediksi dan label aktual.");
  val(s,"B6","Urutan awal mengikuti margin terkecil. Filter Hasil laporan untuk melihat needs_review. Ubah ambang di Ringkasan!C5.");
  header(s,"B7:I7",["Fold","Aktual","Prediksi","Margin","Hasil laporan","Salah","ID tempat","ID ulasan"],23);
  const z=s.tables.add("B7:I"+end,true,"KeputusanP3");
  z.showFilterButton=true;
  z.style="TableStyleLight9";
  cell(s,"B8:E"+end).values=rows.map(r=>[+r.fold,r.aktual,r.prediksi,+r.margin]);
  cell(s,"H8:I"+end).values=rows.map(r=>[r.id_tempat,r.id_ulasan]);
  cell(s,"F8:G"+end).formulas=rows.map((_,k)=>{
    const n=start+k;
    return ['=IF(Ringkasan!$D$5="Valid",IF(E'+n+'<Ringkasan!$C$5,"needs_review",D'+n+'),"Periksa nilai")',
            '=IF(C'+n+'=D'+n+',0,1)'];
  });
  right(s,"B8:B"+end,"0");
  right(s,"E8:E"+end,"0.000000");
  right(s,"G8:G"+end,"0");
  for(const col of ["C","D","F"])cell(s,col+start+":"+col+end).format.horizontalAlignment="center";
  cell(s,"H8:H"+end).format.horizontalAlignment="center";
  cell(s,"F8:F"+end).conditionalFormats.addCustom('=F8="needs_review"',{
    fill:"#FEF1C9",font:{bold:true,color:"#825300"}});
  cell(s,"G8:G"+end).conditionalFormats.addCustom("=G8=1",{
    fill:"#FCE2E2",font:{color:rgb.red,bold:true}});
  s.freezePanes.freezeRows(7);
}

function assertState(s,p,t) {
  for(let n=11;n<=14;n++){
    const results=cell(s,"C"+n+":J"+n).values[0];
    const target=expected(t,n===14?null:labels[n-11]);
    results.forEach((x,i)=>typeof target[i]==="string"?assert.equal(x,target[i]):eq(x,target[i]));
  }
  const k=rows.findIndex(r=>+r.margin>=threshold);
  for(const i of [0,Math.floor(rows.length/2),rows.length-1,k-1,k]){
    const r=rows[i];
    assert.equal(get(p,"I"+(start+i)),r.id_ulasan);
    assert.equal(get(p,"F"+(start+i)),+r.margin<t?"needs_review":r.prediksi);
    assert.equal(get(p,"G"+(start+i)),+(r.aktual!==r.prediksi));
  }
  variants.forEach((v,i)=>eq(get(s,"E"+(29+i)),+v.gap));
  console.log("Ambang",t,cell(s,"C14:J14").values[0]);
}

async function draw(wb,sheetName,range) {
  const image = await wb.render({sheetName,range,scale:1,format:"png"});
  await fs.writeFile(path.join(scratch,sheetName+".png"),new Uint8Array(await image.arrayBuffer()));
}

async function build(){
  const w=Workbook.create({defaultFont:face});
  const s=w.worksheets.add("Ringkasan");
  const p=w.worksheets.add("Prediksi");
  buildSummary(s);
  buildRows(p);
  console.log("Hitung ulang",new Date());
  w.recalculate();
  assertState(s,p,threshold);
  const file=await SpreadsheetFile.exportXlsx(w);
  const out=path.join(scratch,"outputs","IndoBERT_Ablasi");
  await fs.mkdir(out,{recursive:true});
  const xlsx=path.join(out,path.basename(target));
  await file.save(xlsx);
  await fs.copyFile(xlsx,target);
  console.log("Tersimpan",new Date());
  await draw(w,"Ringkasan","A1:J34");
  await draw(w,"Prediksi","A1:I18");
}

async function check(){
  const w=await SpreadsheetFile.importXlsx(await FileBlob.load(target));
  const s=w.worksheets.getItemAt(0),p=w.worksheets.getItemAt(1);
  assert.deepEqual([s.name,p.name],["Ringkasan","Prediksi"]);
  console.log((await w.inspect({kind:"table",range:"Ringkasan!B10:J14",include:"values,formulas",
    tableMaxRows:5,tableMaxCols:9,maxChars:850})).ndjson);
  console.log((await w.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",
    options:{useRegex:true,maxResults:10},summary:"Kesalahan formula"})).ndjson);
  w.recalculate();
  assertState(s,p,threshold);
  for(const t of [0,1,null,1.01,+rows[50].margin,threshold]){
    val(s,"C5",t);
    w.recalculate();
    if(t===null || t>1){
      assert.equal(get(s,"D5"),"Periksa nilai");
      assert.equal(get(p,"F8"),"Periksa nilai");
      assert.equal(get(s,"I14"),"n.a.");
    } else assertState(s,p,t);
  }
  console.log("Pengujian perubahan ambang selesai tanpa menyimpan perubahan.");
}

await (process.argv.includes("--cek")?check():build());
