import sharp from 'sharp'

// Paths are overlaid on the controller map, never on a beauty render.
export async function drawCoverage(file,title,grid,observed,visited,plan,forecast){
  const {mask,reach,shore,penalty,area}=grid
  const {size:[w,h],bounds:[l,t,r,b]}=reach
  const raw=Buffer.alloc(mask.length*3)
  for(let k=0;k<mask.length;k++){
    const color=mask[k]<2?mask[k]===1?[77,70,66]:[22,33,40]:
      visited[k]?[26,147,132]:forecast[k]&&plan.length?[165,118,53]:
      penalty[k]>.995?[116,103,87]:shore[k]?[45,75,92]:[54,84,78]
    for(let i=0;i<3;i++)raw[k*3+i]=color[i]
  }
  const W=840,pad=42,scale=Math.min((W-2*pad)/(r-l),755/(b-t))
  const width=Math.round((r-l)*scale),height=Math.round((b-t)*scale)
  const left=Math.round((W-width)/2),top=155,H=height+top+126
  const map=await sharp(raw,{raw:{width:w,height:h,channels:3}})
    .resize(width,height,{fit:'fill',kernel:'nearest'}).png().toBuffer()
  const at=([x,z])=>[left+(x-l)*width/(r-l),top+(z-t)*height/(b-t)]
  let svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+H+'" font-family="Helvetica, sans-serif">'
  const text=(x,y,s,size=18,color='#d1dfd9',weight=400,end=false)=>{
    svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" font-weight="'+weight+'" text-anchor="'+(end?'end':'start')+'">'+s+'</text>'
  }
  const line=(track,color,dash='')=>{
    svg+='<polyline stroke="'+color+'" stroke-linecap="round" stroke-linejoin="round" stroke-width="3.3" '+dash+' fill="none" points="'+
      track.map(p=>at(p).map(v=>v.toFixed(1)).join(',')).join(' ')+'"/>'
  }
  text(pad,42,'THRUM     /     PLAYER EXPLORATION',15,'#8edbcc',700)
  const name=String(title).slice(0,22).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
  text(pad,91,name,Math.min(37,Math.floor(560/Math.max(1,title.length))),'#faf6e9',700)
  text(W-pad,91,area(visited).percent.toFixed(1)+'% visited',27,'#91e0c8',700,true)
  text(pad,124,'Reachable ground within 3 m of a recorded player position',18)
  text(W-pad,124,Math.round(reach.reachableM2).toLocaleString('en-US')+' m² total',18,'#d1dfd9',400,true)
  for(const path of observed)line(path,'#c7ffed')
  if(plan.length)line(plan,'#ffdb85','stroke-dasharray="7 7"')
  const [x,y]=at(reach.origin)
  svg+='<circle cx="'+x+'" cy="'+y+'" r="7" stroke="#14272c" stroke-width="3" fill="white"/>'
  const yy=top+height
  text(pad,yy+40,'Recorded movement',18,'#9bedd7',700)
  text(W-pad,yy+40,Math.round(area(visited).m2)+' m²',19,'#9bedd7',700,true)
  text(pad,yy+72,plan.length?'Proposed walk   ·   dashed':'No further walk suggested',18,'#ffdb85',700)
  if(plan.length)text(W-pad,yy+72,'~'+Math.round(area(forecast).m2-area(visited).m2)+' m² new',19,'#ffdb85',700,true)
  text(pad,yy+104,(r-l)+' × '+(b-t)+' m     ·     White dot marks spawn     ·     −Z up     ·     3 m radius ignores occlusion',15,'#b3c2c2')
  await sharp({create:{width:W,height:H,channels:3,background:'#111f25'}})
    .composite([{input:map,left,top},{input:Buffer.from(svg+'</svg>')}]).png().toFile(file)
}
