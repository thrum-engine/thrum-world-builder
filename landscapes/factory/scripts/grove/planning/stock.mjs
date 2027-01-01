// Condense the verified list to one inexpensive image and a machine-readable
// bill. Missing and private assets remain distinct from catalogue releases.
import {existsSync,mkdirSync} from 'node:fs'
import {join} from 'node:path'
import sharp from 'sharp'
import {fileHash,save,stamp} from '../files.mjs'
import {needs,warehouse} from './supply.mjs'

const ink='#152421',paper='#edf1eb',soft='#61706a'
const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const ellipsis=(s,n)=>s.length<=n?s:s.slice(0,n-1)+'…'
const script=(w,h,rows)=>Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'">'+
  rows.map(([x,y,size,weight,content,fill=ink])=>'<text x="'+x+'" y="'+y+'" font-size="'+size+
    '" font-family="sans-serif" font-weight="'+weight+'" fill="'+fill+'">'+escape(content)+'</text>').join('')+'</svg>')
const priority={building:1,landscape:2,patch:3,ground:4,cast:5,prop:6,freight:7,attachment:8,deck:9,structure:10}

async function board(path,title,rows,totals){
  const gap=16,w=252,h=152,cols=4,width=gap+(w+gap)*cols
  const height=125+gap+(h+67+gap)*Math.ceil(rows.length/cols)
  const status=totals.missing?'Needs attention':'Available to build'
  const summary=totals.catalogue+' verified kits    /    '+totals.generator+' local generators    /    '+totals.private+' private studies    /    '+totals.missing+' gaps'
  const labels=[[gap,28,13,700,'THRUM     /     SOURCING',soft],[gap,65,28,700,ellipsis(title,48)],
    [width-209,65,16,600,status,totals.missing?'#8f3a2c':'#2e694d'],[gap,96,16,400,summary,soft]]
  const tiles=[]
  for(const [i,row] of rows.entries()){
    const x=gap+(w+gap)*(i%cols),y=125+Math.floor(i/cols)*(h+67+gap)
    const color=row.source==='private'?'#9b4f2e':'#236952'
    labels.push([x,y+h+23,15,700,ellipsis(row.label??row.id,29)],[x,y+h+42,13,500,
      ellipsis(row.id+'   /   '+row.source,36),color],[x,y+h+61,13,400,ellipsis(row.members.join(', ')||row.usage.join(', '),33),soft])
    const image=await sharp(row.image).resize(w,h,{fit:'contain',background:paper}).png().toBuffer()
    tiles.push({left:x,top:y,input:image})
  }
  tiles.push({left:0,top:0,input:script(width,height,labels)})
  return sharp({create:{width,height,channels:3,background:paper}}).composite(tiles).png().toFile(path)
}

export async function stockReview(root,assets,base,title,sites,production,cast,queue){
  const lookup=warehouse(root,assets,production)
  const worlds={},unique=new Map()
  for(const [id,ctx] of Object.entries(sites)){
    const parts=needs(production.worlds[id],cast.worlds[id],ctx.stand,ctx.biome)
    worlds[id]=parts.map(row=>{
      const part=lookup(row)
      if(part.source==='missing')queue.push({world:id,id:part.id,action:'source',reason:part.reason,places:part.places})
      if(!unique.has(part.id))unique.set(part.id,part)
      return part
    })
  }
  const totals={catalogue:0,private:0,generator:0,missing:0}
  const grade=r=>Math.min(...r.usage.map(k=>priority[k]??10))
  const rows=[...unique.values()].sort((a,b)=>grade(a)-grade(b)||a.id.localeCompare(b.id))
  for(const row of rows)totals[row.source]++
  totals.missing+=queue.filter(q=>q.action!=='plan visit'&&q.action!=='source').length
  const visible=rows.filter(r=>r.image&&existsSync(r.image))
  const content={schema:1,title,totals,worlds,queue}
  const dir=join(base,'plans','stock-'+stamp([2,content,visible.map(row=>fileHash(row.image))]))
  mkdirSync(dir,{recursive:true})
  const bill=join(dir,'sources.json'),boards=[]
  if(!existsSync(bill))save(bill,content)
  for(let i=0;i<visible.length;i+=20){
    const sheet=join(dir,'stock-'+(i/20+1)+'.png')
    if(!existsSync(sheet))await board(sheet,title,visible.slice(i,i+20),totals)
    boards.push(sheet)
  }
  return {...totals,bill,boards}
}
