/**
 * Siapkan hasil/layanan/ringkasan.json dan @oai/artifact-tool di node_modules
 * proyek atau di lokal/excel/node_modules seperti pada excel.mjs.
 * Jalankan node layanan_excel.mjs untuk regenerasi atau tambahkan --cek
 * guna memverifikasi salinan tersimpan tanpa mengubah berkas Excel.
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs/promises";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const resolve = createRequire(path.join(root, "lokal/excel/runtime.cjs")).resolve;
const { Workbook, SpreadsheetFile, FileBlob } = await import(
  pathToFileURL(resolve("@oai/artifact-tool")).href
);
const out = path.join(root, "outputs/layanan_iso");
const target = path.join(out, "Layanan_UMKM.xlsx");
const manifest = path.join(out, "sidik.json");
const work = path.join(root, "lokal/excel_iso");
const source = await fs.readFile(path.join(root, "hasil/layanan/ringkasan.json"));
const data = JSON.parse(source.toString("utf8"));
const digest = bytes => createHash("sha256").update(bytes).digest("hex");
const hashes = async file => ({ringkasan: digest(source), excel: digest(await fs.readFile(file))});
const fields = ["n", "tempat", "b12", "b3", "b45", "negatif", "netral", "positif"];
const extra = ["sinyal", "selaras", "apresiasi"];
const labels = ["Ulasan", "Tempat", "Bintang 1–2", "Bintang 3", "Bintang 4–5", "Negatif", "Netral", "Positif"];
const pages = ["Ringkasan", "Tindakan", "Aspek", "Topik", "Cakupan", "Silang", "Kelompok"];
const font = "Helvetica Neue";
const c = { ink:"#16334A", teal:"#12635F", muted:"#4C6672", line:"#B1CFD2",
  sky:"#E3F2F3", zebra:"#F3F7F8", white:"#FFFFFF", warm:"#FFF4DE", amber:"#7B4506" };
const bad = {fill:"#FCE2E2",font:{bold:true,color:"#982828"}};
const cell = (s, a) => s.getRange(a);
const put = (s, a, v) => {cell(s, a).values = [[v]]};
const fx = (s, a, f) => {cell(s, a).formulas = [["="+f]]};
const get = (s, a) => cell(s, a).values[0][0];
const letter = i => String.fromCharCode(65+i);
const ratio = (n,d) => `IF(${d}>0,${n}/${d},"n.a.")`;
const style = (bold=false,color=c.ink,size=10) => ({name:font, bold, color, size});
const valid = s => typeof s==="string" && s.trim() && !/^[=+@-]/.test(s.trim());

function validate() {
  assert.equal(data.versi, 1);
  assert.ok(valid(data.model));
  const {aspek, topik, acuan, total, tercakup, multi} = data;
  for(const [list, n] of [[aspek,10],[topik,7],[acuan,7]]){
    assert.ok(list.every(r=>valid(r.nama)));
    assert.equal(list.length,n);
    assert.equal(new Set(list.map(r=>r.nama)).size,n);
  }
  for(const r of [...aspek,...topik,total]){
    assert.ok(fields.every(k=>Number.isSafeInteger(r[k]) && r[k]>=0));
    assert.ok(r.tempat<=Math.min(r.n,total.tempat) && r.n<=total.n);
    assert.equal(r.b12+r.b3+r.b45,r.n);
    assert.equal(r.negatif+r.netral+r.positif,r.n);
  }
  for(const k of fields.filter(k=>k!=="tempat"))
    assert.equal(topik.reduce((n,r)=>n+r[k],0),total[k],k);
  assert.ok(Number.isSafeInteger(tercakup) && Number.isSafeInteger(multi));
  assert.ok(total.n>0 && multi>=0 && multi<=tercakup && tercakup<=total.n);
  for(const r of aspek){
    assert.ok(valid(r.aksi) && valid(r.ukur));
    assert.ok(extra.every(k=>Number.isSafeInteger(r[k]) && r[k]>=0 && r[k]<=r.n));
    assert.ok(r.n<=tercakup && r.selaras<=Math.min(r.sinyal,r.b12,r.negatif));
  }
  for(const a of acuan){
    assert.ok(valid(a.tujuan) && /^https:\/\/www\.iso\.org\/standard\/[a-zA-Z0-9.-]+$/.test(a.url));
    assert.ok(!a.nama.includes('"'));
  }
}

function page(s,title,widths,n){
  s.showGridLines=false;
  const end=letter(widths.length-1);
  const area=cell(s,`A1:${end}${n}`);
  area.format.font=style();
  area.format.verticalAlignment="center";
  area.format.rowHeight=17;
  widths.forEach((w,i)=>s.getCell(0,i).format.columnWidth=w);
  cell(s,"A1").format.rowHeight=7;
  put(s,"B2",title);
  cell(s,"B2").format.font=style(true,c.ink,14);
  const head=cell(s,"B2:"+end+"2");
  head.format.borders={bottom:{style:"thin",color:c.line}};
  head.format.rowHeight=26;
  put(s,"B3",s.name);
  cell(s,"B3").format.font=style(false,c.teal);
  cell(s,"A4").format.rowHeight=8;
}

function band(s,i,end,title){
  const z=cell(s,`B${i}:${end}${i}`);
  z.format.fill=c.sky;
  z.format.borders={preset:"outside",color:c.line,style:"thin"};
  z.format.rowHeight=20;
  put(s,"B"+i,title);
  cell(s,"B"+i).format.font=style(true,c.teal);
  put(s,"A"+i,"x");
  cell(s,"A"+i).format.font=style(false,"#BDD0D8");
  cell(s,"A"+(i+1)).format.rowHeight=6;
}

function note(s,i,t){
  put(s,"B"+i,t);
  cell(s,"B"+i).format.font={...style(false,c.muted),italic:true};
}

function header(s,i,labels,ht=30){
  const z=s.getRangeByIndexes(i-1,1,1,labels.length);
  z.values=[labels];
  z.format.fill=c.ink;
  z.format.font=style(true,c.white);
  z.format.borders={insideVertical:{style:"thin",color:c.white}};
  z.format.horizontalAlignment="center";
  z.format.wrapText=true;
  z.format.rowHeight=ht;
}

function numbers(s,addr,fmt="#,##0"){
  const z=cell(s,addr);
  z.format.horizontalAlignment="right";
  z.setNumberFormat(fmt);
}

function table(s,addr,id){
  const t=s.tables.add(addr,true,id);
  t.style="TableStyleLight9";
  t.showFilterButton=true;
}

function stripes(s,first,last,end,height){
  for(let i=first;i<=last;++i){
    const z=cell(s,`B${i}:${end}${i}`);
    if(i%2) z.format.fill=c.zebra;
    z.format.rowHeight=height;
  }
}

function problem(s,addr,formula){
  cell(s,addr).format.horizontalAlignment="center";
  cell(s,addr).conditionalFormats.addCustom("="+formula,bad);
}

function sourceRows(s,aspects){
  const rows=aspects?data.aspek:data.topik;
  const last=rows.length+7;
  const widths=[2,29,11,11,12,11,12,11,11,11];
  const end=aspects?"O":"M";
  page(s,aspects?"Penyebutan aspek layanan":"Kelompok ulasan menurut BERTopic",
    [...widths,...(aspects?[11,11,13,14,10]:[14,14,14])],aspects?24:23);
  band(s,5,end,aspects?"Jumlah ulasan per aspek menurut aturan kosakata":"Satu kelompok per ulasan, termasuk ulasan yang perlu ditinjau");
  const cols=aspects?[...fields,...extra]:fields;
  const final=aspects?"M":"J";
  cell(s,"B8:"+final+last).values=rows.map(r=>[r.nama,...cols.map(k=>r[k])]);
  const heads=[aspects?"Aspek":"Topik",...labels,...(aspects?
    ["Sinyal","Selaras","Apresiasi","Data","Urutan"]:["Bintang 1–2 (%)","Negatif (%)","Data"])];
  header(s,7,heads,40);
  table(s,"B7:"+end+last,aspects?"UlasanAspek":"KelompokTopik");
  stripes(s,8,last,end,24);
  numbers(s,"C8:"+final+last);
  const ctl=aspects?"N":"M";
  for(let i=8;i<=last;++i){
    const base=`B${i}="",COUNTIFS(B$8:B$${last},B${i})<>1,COUNT(C${i}:${final}${i})<>${cols.length},MIN(C${i}:${final}${i})<0,D${i}>C${i},SUM(E${i}:G${i})<>C${i},SUM(H${i}:J${i})<>C${i}`;
    const extended=aspects?`,MAX(K${i}:M${i})>C${i},L${i}>MIN(E${i},H${i},K${i})`:"";
    fx(s,ctl+i,`IF(OR(${base}${extended}),"Periksa","Sesuai")`);
    if(aspects){
      fx(s,"O"+i,`IF(N${i}="Sesuai",COUNTIFS(K$8:K$${last},">"&K${i})+COUNTIFS(K$8:K${i},K${i}),"n.a.")`);
    }else{
      for(const [dst,num] of [["K","E"],["L","H"]]){
        fx(s,dst+i,`IF(M${i}="Sesuai",${ratio(num+i,"C"+i)},"n.a.")`);
      }
    }
  }
  problem(s,ctl+"8:"+ctl+last,ctl+'8="Periksa"');
  if(aspects){
    numbers(s,"O8:O17");
    note(s,19,"Satu ulasan dapat menyebut beberapa aspek. Jumlah antarbaris dapat melebihi jumlah ulasan unik.");
    note(s,20,"Sinyal menunjukkan ungkapan negatif yang terkait dengan aspek. Apresiasi menunjukkan ungkapan positif dan dapat muncul bersamaan.");
    note(s,21,"Selaras menghitung ulasan dengan sinyal pada aspek tersebut, 1–2 bintang dan prediksi negatif sekaligus.");
    note(s,22,"Urutan mengikuti jumlah sinyal terbanyak. Jika jumlahnya sama, urutan baris sumber berlaku.");
    note(s,23,"Kolom Negatif, Netral dan Positif memuat prediksi untuk seluruh ulasan. Penilaian bintang berasal dari pengulas.");
  }else{
    numbers(s,"K8:L14","0.00%");
    put(s,"B15","Semua ulasan");
    for(const k of "CEFGHIJ") fx(s,k+"15",`SUM(${k}8:${k}14)`);
    fx(s,"D15","Cakupan!C8");
    const check=[..."CEFGHIJ"].map(k=>`${k}15<>Cakupan!${k==="C"?"B":letter(k.charCodeAt(0)-66)}8`);
    fx(s,"M15",`IF(OR(COUNTIFS(M8:M14,"Periksa")>0,${check.join(",")}),"Periksa","Sesuai")`);
    problem(s,"M15",'M15="Periksa"');
    fx(s,"K15","Cakupan!D12");
    fx(s,"L15","Cakupan!E12");
    numbers(s,"C15:J15");
    numbers(s,"K15:L15","0.00%");
    cell(s,"B15:M15").format.font=style(true);
    cell(s,"B15:M15").format.borders={top:{style:"thin",color:c.line}};
    note(s,17,"Persentase memakai jumlah ulasan per baris. Tempat yang sama dapat muncul pada beberapa topik.");
    note(s,18,"Total tempat berasal dari hitungan unik. Total ulasan dan kelas mencakup semua baris, termasuk yang tersembunyi oleh filter.");
    note(s,19,"Negatif, Netral dan Positif merujuk pada prediksi sentimen seluruh ulasan. Satu topik dapat memuat pujian dan keluhan.");
    note(s,20,"Ulasan yang perlu ditinjau memiliki kecocokan rendah dengan topik model. Aturan aspek tetap dapat mengenali ungkapan di dalamnya.");
  }
}
function coverage(s){
  page(s,"Sumber ulasan dan acuan pelayanan",[2,31,15,13,13,13,13,13,13,15,15],29);
  band(s,5,"K","Ulasan unik dalam data pengembangan");
  header(s,7,[...labels,"Ada aspek","Dua aspek atau lebih"]);
  cell(s,"B8:K8").values=[[...fields.map(k=>data.total[k]),data.tercakup,data.multi]];
  numbers(s,"B8:K8");
  header(s,11,["Kelengkapan jumlah","Ada aspek (%)","Bintang 1–2 (%)","Negatif (%)","Dua aspek atau lebih (%)","Tanpa aspek"]);
  fx(s,"B12",'IF(OR(COUNT(B8:K8)<>10,MIN(B8:K8)<0,C8>B8,SUM(D8:F8)<>B8,SUM(G8:I8)<>B8,K8>J8,J8>B8),"Periksa","Sesuai")');
  problem(s,"B12",'B12="Periksa"');
  for(const [dst,num] of [["C","J"],["D","D"],["E","G"],["F","K"]]){
    fx(s,dst+"12",`IF(B12="Sesuai",${ratio(num+"8","B8")},"n.a.")`);
  }
  fx(s,"G12",'IF(B12="Sesuai",B8-J8,"n.a.")');
  numbers(s,"C12:F12","0.00%");
  numbers(s,"G12");
  note(s,14,"Sumber agregat penelitian adalah ringkasan layanan setelah deduplikasi. Penyebut semua persentase di atas ialah jumlah ulasan unik.");
  note(s,15,`Prediksi ${data.model} menggunakan model yang dilatih tanpa ulasan tersebut (OOF). Kelas sentimen mencakup seluruh teks.`);
  band(s,17,"K","Ruang lingkup acuan ISO yang diadaptasi");
  data.acuan.forEach(({nama,url,tujuan},i)=>{
    const n=19+i;
    fx(s,"B"+n,`HYPERLINK("${url}","${nama}")`);
    cell(s,"B"+n).format.font={...style(false,"#185DA2"),underline:"single"};
    put(s,"C"+n,tujuan);
    cell(s,"B"+n).format.rowHeight=23;
  });
  note(s,27,"Tautan pada nama acuan mengarah ke katalog ISO. Indikator dan urutan pemeriksaan ditetapkan untuk penelitian ini.");
  note(s,28,"Ulasan menggambarkan persepsi pengulas. Penilaian kepatuhan atau sertifikasi memerlukan bukti tersendiri.");
}

function summary(s){
  page(s,"Prioritas pemeriksaan layanan UMKM",[2,30,12,12,12,13,13,13,14,14,13],31);
  header(s,5,["Data pengembangan","Ulasan","Tempat","Ada aspek","Cakupan","Dua aspek atau lebih","Tanpa aspek","Bintang 1–2 (%)","Negatif (%)","Data aspek"],35);
  put(s,"B6","Semua tempat");
  for(const [dst,src] of [["C","B8"],["D","C8"],["E","J8"],["F","C12"],["G","K8"],["H","G12"],["I","D12"],["J","E12"]]){
    fx(s,dst+"6","Cakupan!"+src);
  }
  fx(s,"K6",'IF(COUNT(Aspek!O8:O17)=ROWS(Aspek!O8:O17),"Sesuai","Periksa")');
  problem(s,"K6",'K6="Periksa"');
  numbers(s,"C6:H6");
  numbers(s,"F6","0.00%");
  numbers(s,"I6:J6","0.00%");
  cell(s,"B6:K6").format.font=style(true);
  cell(s,"B6:K6").format.rowHeight=23;

  band(s,8,"K","Aspek dengan sinyal masalah terbanyak ditampilkan terlebih dahulu");
  header(s,10,["Aspek layanan","Ulasan","Tempat","Sinyal","Sinyal (%)","Selaras","Apresiasi","Bintang 1–2 (%)","Negatif (%)","Baris asal"]);
  stripes(s,11,20,"K",22);
  numbers(s,"C11:K20");
  numbers(s,"F11:F20","0.00%");
  numbers(s,"I11:J20","0.00%");
  for(let i=11;i<=20;++i){
    const source=`$K${i}`;
    fx(s,"K"+i,`IF($K$6="Sesuai",MATCH(ROW()-ROW($B$10),Aspek!O$8:O$17,0)+ROW(Aspek!B$7),"n.a.")`);
    const val = col => `INDEX(Aspek!${col}$1:${col}$17,${source})`;
    const rule = expression => `IF($K$6="Sesuai",${expression},"n.a.")`;
    for(const [dest,col] of [["B","B"],["C","C"],["D","D"],["E","K"],["G","L"],["H","M"]]){
      fx(s,dest+i,rule(val(col)));
    }
    fx(s,"F"+i,rule(ratio("E"+i,"C"+i)));
    for (const [dst,col] of [["I","E"],["J","H"]]){
      fx(s,dst+i,rule(ratio(val(col),"C"+i)));
    }
  }
  cell(s,"E11:E20").format.font=style(true,c.teal);
  cell(s,"E11:E20").conditionalFormats.addCustom("=AND(COUNT(E11)=1,E11>0,E11=MAX(E$11:E$20))",{fill:c.warm,font:{bold:true,color:c.amber}});
  cell(s,"K11:K20").format.font=style(false,c.muted);
  band(s,22,"K","Cara membaca hasil");
  note(s,24,"Sinyal menghitung ulasan dengan ungkapan negatif terkait aspek. Buka Tindakan untuk memeriksa proses di tempat usaha.");
  note(s,25,"Selaras menghitung sinyal yang juga mendapat 1–2 bintang dan prediksi negatif. Setiap persentase memakai jumlah ulasan pada baris itu.");
  note(s,26,"Prediksi negatif berlaku untuk seluruh teks. Dalam satu ulasan, pelanggan dapat memuji satu aspek dan mengeluhkan aspek lain.");
  note(s,27,"Baris asal merujuk ke lembar Aspek. Satu ulasan dapat muncul di beberapa baris. Lembar Topik memakai satu kelompok per ulasan.");
  note(s,28,"Urutan ini membantu memilih hal yang perlu diperiksa. Banyaknya sinyal dipengaruhi volume ulasan dan belum menunjukkan jumlah keluhan resmi.");
  note(s,29,"Tanda n.a. berarti jumlah tidak tersedia atau persentase tidak terdefinisi. Periksa data sumber bila ada peringatan.");
}

function actions(s){
  page(s,"Pemeriksaan di tempat usaha dan ukuran tindak lanjut",[2,27,13,50,50],22);
  band(s,5,"E","Usulan untuk diuji setelah isi ulasan diperiksa");
  header(s,7,["Aspek","Sinyal","Pemeriksaan lapangan","Indikator yang perlu dikumpulkan"]);
  const ordered=[...data.aspek].sort((a,b)=>b.sinyal-a.sinyal);
  for (const [idx,a] of ordered.entries()){
    const i=8+idx;
    put(s,"B"+i,a.nama);
    fx(s,"C"+i,`IF(COUNTIFS(Aspek!B$8:B$17,B${i},Aspek!N$8:N$17,"Sesuai")=1,SUMIFS(Aspek!K$8:K$17,Aspek!B$8:B$17,B${i}),"n.a.")`);
    put(s,"D"+i,a.aksi);
    put(s,"E"+i,a.ukur);
  }
  table(s,"B7:E17","UjiLayanan");
  cell(s,"D8:E17").format.wrapText=true;
  stripes(s,8,17,"E",35);
  numbers(s,"C8:C17","#,##0_0");
  cell(s,"C8:C17").format.font=style(true,c.teal);
  note(s,19,"Sinyal dihitung dari ulasan. Untuk mengukur hasil perbaikan, catat indikator layanan sebelum dan sesudah perubahan pada periode sebanding.");
  note(s,20,"Catat lokasi, waktu, pembilang dan penyebut bila menghitung persentase. Untuk durasi, gunakan cap waktu dari transaksi yang sama.");
  note(s,21,"Nilai nol berarti aturan tidak menemukan sinyal pada data ini. Masalah layanan masih mungkin terjadi.");
}
function cross(s){
  page(s,"Aspek layanan dalam setiap topik BERTopic",[2,29,14,14,15,14,16,15,14,12,13],37);
  for(const [beg,key,src,title] of [
    [5,"sinyal","K","Ulasan dengan indikasi keluhan pada aspek terkait"],
    [20,"n","C","Ulasan yang menyebut aspek terkait"]
  ]){
    band(s,beg,"K",title);
    header(s,beg+2,["Aspek",...data.topik.map(t=>t.nama),"Jumlah","Data"],52);
    const first=beg+3;
    const last=first+9;
    stripes(s,first,last,"K",19);
    numbers(s,"C"+first+":J"+last);
    for(const [j,a] of data.aspek.entries()){
      const i=first+j;
      const matches=data.silang.filter(v=>v.kode===a.kode);
      assert.equal(matches.length,data.topik.length);
      const counts=data.topik.map(t=>matches.find(v=>v.topik===t.nama)[key]);
      assert.ok(counts.every((n,t)=>Number.isSafeInteger(n) && n>=0 && n<=data.topik[t].n));
      assert.equal(counts.reduce((x,y)=>x+y,0),a[key]);
      cell(s,"B"+i+":I"+i).values=[[a.nama,...counts]];
      fx(s,"J"+i,`IF(COUNT(C${i}:I${i})=COLUMNS(C${i}:I${i}),SUM(C${i}:I${i}),"n.a.")`);
      fx(s,"K"+i,`IF(OR(MIN(C${i}:I${i})<0,J${i}<>SUMIFS(Aspek!${src}$8:${src}$17,Aspek!B$8:B$17,B${i})),"Periksa","Sesuai")`);
    }
    problem(s,"K"+first+":K"+last,`K${first}="Periksa"`);
    cell(s,"J"+first+":J"+last).format.font=style(true,c.teal);
  }
  note(s,34,"Setiap ulasan masuk ke satu kolom topik dan dapat masuk ke beberapa baris aspek. Baca jumlah secara mendatar.");
  note(s,35,"Kolom Data memeriksa kecocokan jumlah dengan lembar Aspek. Sinyal menunjukkan indikasi keluhan yang masih perlu dikonfirmasi.");
}

function folds(s){
  page(s,"Cakupan dan indikasi keluhan menurut kelompok tempat",[2,26,13,13,14,15,15,15,15,15],25);
  band(s,5,"J","Penyaringan ulasan sebelum pemodelan topik");
  header(s,7,["Ulasan awal","Duplikat","Kosong","Digunakan","Belum ada topik","Sinyal unik","Selaras unik","Data"]);
  const a=data.audit;
  cell(s,"B8:D8").values=[[a.n_awal,a.duplikat,a.kosong]];
  cell(s,"F8:H8").values=[[a.perlu_tinjauan,a.sinyal_unik,a.selaras_unik]];
  fx(s,"E8",'IF(COUNT(B8:D8)=3,B8-C8-D8,"n.a.")');
  fx(s,"I8",'IF(OR(COUNT(B8:H8)<>7,MIN(B8:H8)<0,E8<>Cakupan!B8,F8>E8,G8>E8,H8>G8),"Periksa","Sesuai")');
  numbers(s,"B8:H8");
  problem(s,"I8",'I8="Periksa"');
  band(s,10,"J","Lima kelompok tempat pada evaluasi luar BERTopic");
  header(s,12,["Kelompok uji","Ulasan","Tempat","Ada aspek","Sinyal unik","Selaras unik","Cakupan (%)","Sinyal (%)","Data"]);
  stripes(s,13,17,"J",20);
  for(const r of data.fold){
    const i=12+r.fold;
    cell(s,"B"+i+":G"+i).values=[["Fold "+r.fold,r.n,r.tempat,r.tercakup,r.sinyal_unik,r.selaras_unik]];
    fx(s,"J"+i,`IF(OR(COUNT(C${i}:G${i})<>5,MIN(C${i}:G${i})<0,MAX(D${i}:E${i})>C${i},F${i}>E${i},G${i}>F${i}),"Periksa","Sesuai")`);
  }
  put(s,"B18","Semua kelompok");
  for(const k of "CDEFG") fx(s,k+"18",`SUM(${k}13:${k}17)`);
  fx(s,"J18",'IF(OR(COUNTIFS(J13:J17,"Periksa")>0,C18<>E8,D18<>Cakupan!C8,E18<>Cakupan!J8,F18<>G8,G18<>H8),"Periksa","Sesuai")');
  for(let i=13;i<=18;++i){
    for(const [dst,num] of [["H","E"],["I","F"]])
      fx(s,dst+i,`IF(J${i}="Sesuai",${ratio(num+i,"C"+i)},"n.a.")`);
  }
  numbers(s,"C13:G18");
  numbers(s,"H13:I18","0.00%");
  cell(s,"B18:J18").format.font=style(true);
  cell(s,"B18:J18").format.borders={top:{style:"thin",color:c.line}};
  problem(s,"J13:J18",'J13="Periksa"');
  note(s,20,"Sinyal unik menghitung sekali setiap ulasan yang menunjukkan masalah pada sedikitnya satu aspek. Selaras unik menerapkan tiga kriteria sekaligus.");
  note(s,21,"Cakupan dan persentase sinyal memakai seluruh ulasan dalam kelompok masing-masing. Setiap tempat muncul di satu kelompok.");
  note(s,22,"Perbedaan antar kelompok dapat mencerminkan komposisi usaha. Data ini belum mengukur ketepatan aturan aspek.");
}

function checkValues(w){
  const [summary,actions,aspects,topics,scope,grid,groups]=pages.map((name,i)=>{
    const sheet=w.worksheets.getItemAt(i);
    assert.equal(sheet.name,name);
    assert.equal(get(sheet,"B3"),name);
    return sheet;
  });
  const eq=(sheet,addr,expected)=>{
    const v=get(sheet,addr);
    if(typeof expected==="number") assert.ok(typeof v==="number" && Math.abs(v-expected)<1e-9,`${sheet.name} ${addr} ${v} vs ${expected}`);
    else assert.equal(v,expected,sheet.name+"!"+addr+" berisi "+v);
  };
  const frac=(n,d)=>d>0?n/d:"n.a.";
  eq(summary,"K6","Sesuai");
  eq(summary,"C6",data.total.n);
  eq(summary,"F6",data.tercakup/data.total.n);
  eq(summary,"I6",data.total.b12/data.total.n);
  eq(summary,"J6",data.total.negatif/data.total.n);
  eq(groups,"J18","Sesuai");
  eq(groups,"I8","Sesuai");
  eq(groups,"I18",data.audit.sinyal_unik/data.total.n);
  eq(topics,"M15","Sesuai");
  for(const [i,t] of data.topik.entries()){
    eq(topics,"K"+(i+8),frac(t.b12,t.n));
    eq(topics,"L"+(i+8),frac(t.negatif,t.n));
  }
  for(const [idx,a] of [...data.aspek].sort((a,b)=>b.sinyal-a.sinyal).entries()){
    const j=data.aspek.indexOf(a);
    const i=idx+11;
    eq(summary,"B"+i,a.nama);
    eq(summary,"E"+i,a.sinyal);
    eq(summary,"F"+i,frac(a.sinyal,a.n));
    eq(summary,"I"+i,frac(a.b12,a.n));
    eq(summary,"J"+i,frac(a.negatif,a.n));
    eq(actions,"C"+(idx+8),a.sinyal);
    eq(aspects,"N"+(j+8),"Sesuai");
    eq(grid,"K"+(j+8),"Sesuai");
    eq(grid,"K"+(j+23),"Sesuai");
  }
  for(const [i,a] of data.acuan.entries()){
    const addr="B"+(19+i);
    eq(scope,addr,a.nama);
    assert.ok(cell(scope,addr).formulas[0][0].includes(a.url));
  }
}

async function verify(file){
  const w=await SpreadsheetFile.importXlsx(await FileBlob.load(file));
  w.recalculate();
  checkValues(w);
  console.log((await w.inspect({kind:"table",range:"Ringkasan!B10:J13",include:"values,formulas",tableMaxRows:4,tableMaxCols:9,maxChars:620})).ndjson);
  console.log((await w.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:8}})).ndjson);
  for(const name of pages){
    const sheet=w.worksheets.getItem(name);
    const z=sheet.getUsedRange();
    assert.doesNotMatch(JSON.stringify(z.values),/#(REF!|DIV\/0!|VALUE!|NAME\?|N\/A|NUM!|NULL!|SPILL!|CALC!)/);
    const image=await w.render({sheetName:name,range:z.address.split("!").pop(),scale:1,format:"png"});
    await fs.writeFile(path.join(work,name+".png"),new Uint8Array(await image.arrayBuffer()));
  }
  const s=w.worksheets.getItem("Ringkasan"),a=w.worksheets.getItem("Aspek");
  const r=get(s,"K11");
  const original=cell(a,"C"+r+":M"+r).values;
  for(const x of [null,-1]){
    put(a,"K"+r,x);
    w.recalculate();
    assert.equal(get(s,"K6"),"Periksa");
    assert.equal(get(s,"F11"),"n.a.");
  }
  put(a,"K"+r,0);
  put(a,"L"+r,0);
  w.recalculate();
  if(data.aspek.filter(x=>x.sinyal>0).length>1) assert.notEqual(get(s,"K11"),r);
  const y=get(a,"O"+r)+10;
  assert.equal(get(s,"F"+y),0);
  cell(a,"C"+r+":M"+r).values=[Array(11).fill(0)];
  w.recalculate();
  assert.equal(get(s,"F"+y),"n.a.");
  cell(a,"C"+r+":M"+r).values=original;
  w.recalculate();
  checkValues(w);
  console.log("Jumlah, proporsi, urutan, nilai kosong, nol dan hasil pemulihan telah diperiksa.");
}

validate();
await fs.mkdir(work,{recursive:true});
if(process.argv.includes("--cek")){
  assert.deepEqual(await hashes(target),JSON.parse(await fs.readFile(manifest,"utf8")));
  await verify(target);
}else{
  const w=Workbook.create({defaultFont:font});
  const [s,t,a,b,v,g,f]=pages.map(n=>w.worksheets.add(n));
  coverage(v);
  sourceRows(a,true);
  sourceRows(b,false);
  summary(s);
  actions(t);
  cross(g);
  folds(f);
  w.recalculate();
  checkValues(w);
  const file=path.join(work,"Layanan_UMKM.xlsx");
  await (await SpreadsheetFile.exportXlsx(w)).save(file);
  await verify(file);
  await fs.mkdir(out,{recursive:true});
  await fs.copyFile(file,target);
  await fs.writeFile(manifest,JSON.stringify(await hashes(target),null,2)+"\n","utf8");
  console.log("Tersimpan",target);
}
