// Read a cutout once. Keep the existing seven stations for single blades,
// and fit the margins of folded sprays from every opaque row.
import assert from 'node:assert/strict'
import sharp from 'sharp'
import {clamp} from './math.mjs'
import {taper} from './mask-quad.mjs'

export async function traceLeafAtlas(file,cols=2){
  return (await traceBlades(file,cols)).leafForms
}

export async function traceBlades(file,cols=2){
  const {data,info:{width,height,channels}}=await sharp(file).ensureAlpha().raw().toBuffer({resolveWithObject:true})
  assert(channels===4&&width%cols===0&&height%cols===0,'Expected RGBA leaf atlas divisible by grid size')
  const cellW=width/cols,cellH=height/cols,forms=[],outlines=[]
  for(let index=0;index<cols*cols;index++){
    const ox=(index%cols)*cellW,oy=Math.floor(index/cols)*cellH
    const rows=[]
    for(let j=cellH-1;j>=0;j--){
      let l=cellW,r=-1
      for(let i=0;i<cellW;i++)if(data[((oy+j)*width+ox+i)*4+3]>127){l=Math.min(i,l);r=i}
      if(r>=0)rows.push({l,r,j,w:r-l+1})
    }
    outlines.push({rows,ox,oy,fitted:[]})
    if(rows.length<cellH*.4){
      forms.push([0,.1,.3,.55,.8,.94,1].map(t=>{
        const w=.26*Math.sin(Math.max(.04,t)*Math.PI)
        return {t,v:(oy+cellH*(.92-.84*t))/height,samples:[
          {u:(ox+cellW*(.5-w))/width,x:-w},
          {u:(ox+cellW*.5)/width,x:0},
          {u:(ox+cellW*(.5+w))/width,x:w}
        ]}
      }))
      continue
    }
    const maxW=Math.max(...rows.map(p=>p.w))
    const neck=Math.max(2,rows.findIndex(p=>p.w>maxW*.15))
    const base=Math.max(0,neck-2),last=rows.length-1,span=Math.max(1,last-base)
    forms.push([0,.081,.29,.54,.79,.94,1].map((t,i)=>{
      const row=rows[Math.min(last,base+Math.floor(span*t))]
      const centre=(row.l+row.r+1)*.5
      const extra=i===0?maxW*.24:i===6?maxW*.05:maxW*.06
      return {
        t,
        v:(oy+row.j+.5)/height,
        samples:[row.l-extra,centre,row.r+1+extra].map(px=>({
          u:clamp((ox+px)/width,ox/width+.002,(ox+cellW)/width-.002),
          x:(px-centre)/span
        }))
      }
    }))
  }
  // The same small set of chart rectangles is used by thousands of tips.
  // Cache only for this decoded sheet. A different season has its own mask.
  function margins(slot,rect,segments){
    // The visible pin can sit a little inside the tile. Match spray()'s
    // UV range so a tapered edge cannot clip a needle near the foot.
    const [u0,v0,u1,bottom,,end=1]=rect
    const v1=v0+(bottom-v0)*end
    // Tiles in a column share u0. A column-wide cache would refit the
    // blade every time growth alternates between two rows of the sheet.
    const {rows,ox,oy,fitted}=outlines[slot]
    const shapes=fitted[segments]??=[]
    for(const c of shapes)if(c.u0===u0&&c.u1===u1&&c.v0===v0&&c.v1===v1)return c.edges
    const x=u=>clamp(((ox+u)/width-u0)/(u1-u0))
    const y=v=>clamp((v1-(oy+v)/height)/(v1-v0))
    // Include a filter margin on each side and both ends of a texel.
    const cloud=[]
    // Several separate sprigs can share a grid cell. Clamping the full
    // cell's bounds here would also include their transparent gutters.
    const left=Math.max(0,Math.floor(u0*width)-ox)
    const right=Math.min(cellW-1,Math.ceil(u1*width)-ox-1)
    for(const row of rows){
      let a=Math.max(left,row.l),b=Math.min(right,row.r)
      const first=4*((oy+row.j)*width+ox)+3
      while(a<=b&&data[first+a*4]<128)a++
      while(b>=a&&data[first+b*4]<128)b--
      if(a>b)continue
      const l=x(a-2),r=x(b+3)
      cloud.push([y(row.j+3),l,r],[y(row.j-2),l,r])
    }
    const edges=fitMargins(cloud,segments)
    shapes.push({u0,u1,v0,v1,edges})
    return edges
  }
  return {leafForms:forms,margins}
}

// Bound each fold independently. A texel which straddles a fold belongs
// to both sides. Take the union at the seam, keeping the petiole centred.
export function fitMargins(cloud,segments){
  const stations=Array.from({length:segments+1},()=>[.475,.525])
  const bands=Array.from({length:segments},()=>[])
  for(let k=0;k<cloud.length;k+=2){
    const [a,l,r]=cloud[k],b=cloud[k+1][0]
    for(let i=Math.min(segments-1,Math.floor(a*segments));i<=Math.min(segments-1,Math.floor(b*segments));i++)
      bands[i].push([clamp(a*segments-i),l,r],[clamp(b*segments-i),l,r])
  }
  for(const [i,band] of bands.entries()){
    if(!band.length)continue
    for(const [j,l,r] of taper(band,.5)){
      const station=stations[i+j]
      station[0]=Math.min(station[0],l)
      station[1]=Math.max(station[1],r)
    }
  }
  return stations
}
