// Portable elevation and field plates. The float survey remains the
// authority. Display ranges and transfer functions always travel beside
// the PNGs so a darker plate cannot be mistaken for a drier watershed.
import {join} from 'node:path'
import {writeFileSync} from 'node:fs'
import sharp from 'sharp'
import {clamp} from './math.mjs'
import {save,sha} from './files.mjs'
import {requireValue} from './problems.mjs'

const plates={
  height:['Elevation','m','#152d37','#f5e1af'],
  flow:['Catchment','m²','#173530','#8ededb','log1p'],
  wetness:['Wetness','fraction','#a18c61','#154d5e'],
  sediment_depth:['Alluvium and sand','m','#3a3835','#ffca78','sqrt'],
  talus:['Talus','m','#313c40','#f3ab8d','sqrt'],
  bedrock_exposure:['Bedrock exposure','fraction','#244238','#d7cab9'],
  slope:['Slope','rise/run','#173737','#ed8855','sqrt'],
  insolation:['Sun exposure','fraction','#314154','#ffe1a0'],
  wet_fraction:['Normal inundation time','fraction','#f9e6aa','#154d5e'],
  connected:['Connected at surge','fraction','#e9dcc8','#1f6775'],
  flood_threshold:['First connected stage','m','#142c48','#f6dd96'],
  wind_exposure:['Wind exposure','fraction','#262f4c','#f5e5bb'],
  fetch:['Open water upwind','m','#2d313f','#57d3d9','sqrt'],
  spray:['Spray exposure','fraction','#303443','#a6f2e3'],
  storm_damage:['Residual storm damage','fraction','#2c4445','#ff9058'],
  drift:['Stranding likelihood','fraction','#154045','#ffb04a'],
  high_water:['High water surface','m','#135063','#b5decb'],
  surge_water:['Surge surface','m','#643c5e','#f6b08c'],
  high_depth:['Depth at high water','m','#e9dcc8','#155062','sqrt'],
  surge_depth:['Depth under surge','m','#e9dcc8','#623a64','sqrt'],
  scour:['Flood scour','m','#403330','#ef8155','sqrt'],
  accretion:['Flood deposition','m','#293f3e','#ffdb93','sqrt']
}

const channel=t=>parseInt(t,16)
const rgb=hex=>[channel(hex.slice(1,3)),channel(hex.slice(3,5)),channel(hex.slice(5,7))]
const transfer={linear:x=>x,sqrt:Math.sqrt,log1p:Math.log1p}
const value=x=>+x.toPrecision(4)

function plate(name,data){
  const [label,unit,low,high,encoding='linear']=plates[name]
  let min=Infinity,max=-Infinity
  for(const s of data){min=Math.min(min,s);max=Math.max(max,s)}
  const absolute=['height','high_water','surge_water','flood_threshold'].includes(name)
  const range=absolute?[min,max]:[0,unit==='fraction'?1:max]
  const how=transfer[encoding]
  const scale=how(range[1]-range[0])||1
  const pixels=new Uint16Array(data.length)
  for(let i=0;i<data.length;i++)pixels[i]=Math.round(65535*clamp(how(data[i]-range[0])/scale))
  const file=name==='height'?'terrain.height.png':name+'.map.png'
  const hash=sha(Buffer.from(data.buffer,data.byteOffset,data.byteLength))
  return {pixels,record:{file,label,unit,min,max,encoding,range,colors:[low,high],sha256F32:hash}}
}

function panel(i,info,pixels,nx,nz){
  const side=336,w=Math.max(1,Math.round(side*nx/Math.max(nx,nz))),h=Math.max(1,Math.round(side*nz/Math.max(nx,nz)))
  const input=Buffer.alloc(w*h*3)
  const [a,b]=info.colors.map(rgb)
  for(let j=0,k=0;j<h;j++)for(let u=0;u<w;u++){
    const p=Math.floor((u+.5)*nx/w)+Math.floor((j+.5)*nz/h)*nx
    const t=pixels[p]/65535
    for(let n=0;n<3;n++)input[k++]=Math.round(a[n]+(b[n]-a[n])*t)
  }
  const x=38+378*(i%4),y=128+434*Math.floor(i/4)
  const at=(u,v)=>'x="'+u+'" y="'+v+'" '
  const label='<text '+at(x,y-14)+'font-size="20" font-weight="700">'+info.label+'</text>'
  const gradient='<linearGradient id="r'+i+'"><stop stop-color="'+info.colors[0]+'"/><stop offset="1" stop-color="'+info.colors[1]+'"/></linearGradient>'
  const bar='<rect '+at(x,y+side+10)+'width="'+side+'" height="4" fill="url(#r'+i+')"/>'
  const legend='<text '+at(x,y+side+36)+'font-size="14">'+value(info.range[0])+' — '+value(info.range[1])+' '+info.unit+'</text>'
    +'<text '+at(x+side,y+side+36)+'text-anchor="end" font-size="14" fill="#42655e">'+({linear:'Linear',sqrt:'Square root',log1p:'Log'}[info.encoding])+'</text>'
  return {svg:label+gradient+bar+legend,layer:{input,raw:{width:w,height:h,channels:3},left:x+Math.floor((side-w)/2),top:y+Math.floor((side-h)/2)}}
}

export async function publishGeomaps(folder,world,{nx,nz,h,fields}){
  const images=[],maps={},panels=[]
  for(const [name,values] of Object.entries({height:h,...fields})){
    const {record,pixels}=plate(name,values)
    const raw={width:nx,height:nz,channels:1}
    const png=await sharp(pixels,{raw}).toColourspace('grey16').png({compressionLevel:4}).toBuffer()
    requireValue(png[24]===16&&png[25]===0,'Physical field must be 16-bit greyscale.',
      'TERRAIN_DEPTH',name,png[24],16,'Verify the installed image encoder.')
    writeFileSync(join(folder,record.file),png)
    images.push(record.file)
    maps[name]=record
    if(fields&&['high_water','surge_water'].includes(name)){
      // The coast has a horizontal stage. Show the connected depth in
      // the preview, while preserving the absolute Y in the field PNG.
      const depth=Float32Array.from(values,(y,i)=>fields.flood_threshold[i]<=y+1e-6?Math.max(0,y-h[i]):0)
      const layer=plate(name.replace('_water','_depth'),depth)
      panels.push(panel(panels.length,layer.record,layer.pixels,nx,nz))
    }else if(fields)panels.push(panel(panels.length,record,pixels,nx,nz))
  }
  if(fields){
    const W=1546,H=100+434*Math.ceil(panels.length/4)
    const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" font-family="Helvetica,Arial,sans-serif" fill="#193733">'
      +'<text x="38" y="52" font-weight="700" font-size="26" letter-spacing="2">THRUM    /    TERRAIN FIELDS</text>'
      +'<text x="1508" y="52" text-anchor="end" font-size="17">'+nx+' × '+nz+' samples    /    '+world.grid.step+' m grid    /    +X east, −Z up</text>'
      +'<path d="M38 74H1508" stroke="#9dac9a"/>'
      +panels.map(p=>p.svg).join('')+'</svg>'
    await sharp({create:{width:W,height:H,channels:3,background:'#f6f3e8'}})
      .composite([...panels.map(p=>p.layer),{input:Buffer.from(svg),left:0,top:0}])
      .png().toFile(join(folder,'fields.png'))
    images.push('fields.png')
  }
  save(join(folder,'fields.json'),{schema:1,nx,nz,origin:world.grid.origin,step:world.grid.step,order:'X then Z',diagonal:'00-11',bits:16,maps})
  return [...images,'fields.json']
}
