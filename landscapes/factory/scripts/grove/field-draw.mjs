import sharp from 'sharp'
import {clamp,mix} from './math.mjs'
const teal=[45,118,124],cyan=[94,196,182],ochre=[246,187,94],mint=[170,218,163]
const night=[22,38,44],sand=[208,188,140],rust=[189,99,66]
const rgb=(a,b,t)=>a.map((v,k)=>mix(v,b[k],clamp(t)))
const xml=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const lerp=(a,b,t)=>t<.5?rgb(a,teal,2*t):rgb(teal,b,t*2-1)
const labels=['Shore','Dense cover','High point','Shade','Clearing','Slope']
const kinds=['bank','cover','high','shade','open','slope']
export async function drawField(f,title,sites,path){
  const {nx,nz,n,dx,dz,bounds:[l,t,r,b]}=f.g
  const {info,wet,sun,shelter,decay,elevation,trail,water,light,flag,region,parts,sites:shapes,quantity}=f
  const summary=info.density.perSquareMetre
  const [min,max]=info.elevationM
  const step=Math.max(1,Math.ceil((max-min)/28))
  const images=Array.from({length:4},()=>Buffer.alloc(n*3))
  function put(which,k,channels,s=1){
    const im=images[which]
    for(let i=0;i<3;i++)im[k*3+i]=Math.round(clamp(channels[i]*s,0,255))
  }
  for(let k=0;k<n;k++){
    const y=elevation[k],z=water[k]
    const first=Math.floor(y/step)
    const line=k>=nx&&(Math.floor(elevation[k-nx]/step)!==first||
      k%nx&&Math.floor(elevation[k-1]/step)!==first)
    const band=(y-min)/Math.max(max-min,.1)
    const hill=.44+.74*light[k],s=hill*(line?.71:1)
    let land=rgb([110,145,111],sand,band)
    if(trail[k]<0)land=[246,213,147]
    if(shapes[k]===3)land=[32,69,57]
    if(shapes[k]===4)land=[80,55,42]
    if(shapes[k]===5)land=[67,58,68]
    if(shapes[k]===2)land=[117,113,94]
    const area=rgb([157,125,75],cyan,wet[k])
    const under=rgb(area,[39,78,59],shelter[k]*.86)
    const scale=Math.log1p(quantity[k])/Math.max(.09,Math.log1p(summary.p99))
    const heat=lerp(night,ochre,scale)
    put(0,k,land,s)
    put(1,k,rgb(under,mint,decay[k]*.47),(.7+.4*sun[k])*(line?.87:1))
    put(2,k,heat,.88+.17*light[k])
    if(z>0){
      const river=rgb([74,166,185],[21,61,97],z*.58)
      for(let j=0;j<3;j++)put(j,k,river,j?.68:1)
    }
    const blocked=[null,[28,58,80],night,rust]
    const free=region[k]===parts[0]?.id?cyan:[97,151,134]
    put(3,k,blocked[flag[k]]??(trail[k]<=0?[243,218,155]:free),.75+.28*light[k])
  }
  const wMax=652,hMax=592,ratio=Math.min(wMax/nx,hMax/nz)
  const w=Math.max(1,Math.round(nx*ratio)),h=Math.max(1,Math.round(nz*ratio))
  const pw=Math.max(w,455),ph=h+89,pad=43,gap=36
  const W=pw*2+2*pad+gap,H=141+ph*2+79
  const layers=[]
  let svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" font-family="Helvetica, sans-serif">'
  const text=(x,y,s,size=16,color='#b5c3c0',bold=400,anchor='start')=>{
    svg+='<text x="'+Math.round(x)+'" y="'+Math.round(y)+'" fill="'+color+'" font-size="'+size+'" font-weight="'+bold+'" text-anchor="'+anchor+'">'+xml(s)+'</text>'
  }
  text(pad,42,'GROVE    /    LANDSCAPE SURVEY',14,'#87cfc0',700)
  text(pad,85,title,36,'#faf6e9',700)
  text(pad,115,[l,t].join(', ')+'   to   '+[r,b].join(', ')+' m    ·    +X right, −Z up    ·    '+info.pages+' source pages',17)
  text(W-pad,83,(r-l).toFixed(0)+' × '+(b-t).toFixed(0)+' m',23,'#f1dfbf',600,'end')
  text(W-pad,114,info.sampleMetres.join(' × ')+' m samples',16,'#a5b7b2',400,'end')
  const rows=[
    ['Landform & stands','Dark green trees    ·    Sand trail    ·    '+step+' m contours'],
    ['Soil & shelter','Ochre dry    ·    Teal damp    ·    Green sheltered'],
    [info.density.focus[0].toUpperCase()+info.density.focus.slice(1)+' density','Dark to gold    ·    0 to '+summary.p99+' per m² at the 99th percentile'],
    ['On foot, estimated','Teal open    ·    Rust steep    ·    Ink blocked or deep']
  ]
  for(let j=0;j<4;j++){
    const left=pad+(j%2)*(pw+gap)+Math.round((pw-w)/2),top=141+Math.floor(j/2)*ph+56
    const input=await sharp(images[j],{raw:{width:nx,height:nz,channels:3}})
      .resize(w,h,{fit:'fill',kernel:sharp.kernel.nearest}).png().toBuffer()
    layers.push({input,top,left})
    text(left,top-29,rows[j][0],20,'#fcf9eb',700)
    text(left,top-8,rows[j][1],14)
    if(j===0||j===3)sites.forEach((v,i)=>{
      const x=Math.round(left+(v.x-l)/dx*w/nx),y=Math.round(top+(v.z-t)/dz*h/nz)
      svg+='<circle cx="'+x+'" cy="'+y+'" r="11" fill="#15252d" stroke="#fdf1d6" stroke-width="1.8"/>'
      text(x,y+5,i+1,14,'#fdf1d6',700,'middle')
    })
  }
  const key=sites.map((v,i)=>(i+1)+'   '+(v.name==='cover'&&info.density.focus!=='understory'?'Most '+info.density.focus:labels[kinds.indexOf(v.name)])).join('     /     ')
  text(pad,H-53,key||'No accessible stations in this sample',17,'#f4e3bf',600)
  text(pad,H-23,'Numbers mark suggested camera stations. Confirm footing and sight lines in the game.',15)
  layers.push({input:Buffer.from(svg+'</svg>'),left:0,top:0})
  await sharp({create:{width:W,height:H,channels:3,background:'#142126'}})
    .composite(layers).png().toFile(path)
}

