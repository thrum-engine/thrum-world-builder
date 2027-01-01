// Curved strips for strap leaves, folded fans and narrow sheaths. The mesh
// sets the outline. The photograph supplies registered fibres and wear.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {sources} from './files.mjs'
import {specimens} from './specimen-sheet.mjs'
import {rawImage} from './materials.mjs'
import {limb} from './mesh.mjs'
import {clamp,point,scale,still} from './math.mjs'

const width=512, lane=64, pad=5, top=8, bottom=504

// Eight independent strips, each sampling one of six approved specimens.
// Keep the full-width basal sheath and a few pixels of bleed for mip levels.
export function strapAtlas(name,stages){
  assert.match(name,/^[a-z][a-z0-9-]*$/)
  assert.equal(stages.length,width/lane)
  const file=name+'.cutout.png'
  return {file,width,height:width,rgba8Mips:1398101,blockMips:349525,
    cutout:true,windGrid:0,sources:['sedge'],
    async compile(dir){
      const samples=specimens(await sharp(join(sources,'sedge.png')).raw().toBuffer({resolveWithObject:true}),6)
      const pixels=Buffer.alloc(width*width*4,255)
      for(const [col,{source,gain,flip=false}] of stages.entries()){
        const blade=samples[source]
        for(let y=0;y<width;y++)for(let x=0;x<lane;x++){
          const u=clamp((x+.5-pad)/(lane-2*pad))
          // Average along the grain rather than blurring across the veins.
          const t=clamp((bottom-y-.5)/(bottom-top))*.979+.01
          const a=blade.colour(flip?1-u:u,t-.00058)
          const b=blade.colour(flip?1-u:u,t+.00058)
          const i=(y*width+col*lane+x)*4
          for(let c=0;c<3;c++)pixels[i+c]=clamp(Math.round(.5*(a[c]+b[c])*gain[c]),0,255)
        }
      }
      await rawImage(pixels,width,4).png().toFile(join(dir,file))
      return {file,width,height:width}
    }}
}

// Across x along gives the visible face. Preserve a strand's own normals
// on either side of a pleat. All points in a section share the same wind.
export function strap(surface,tile,rows,{fold=true}={}){
  const cols=fold?3:2
  for(const [j,row] of rows.entries()){
    const low=rows[Math.max(j-1,0)],high=rows[Math.min(j+1,rows.length-1)]
    for(let i=0;i<cols;i++){
      const column=fold?i:2*i
      const p=row.rails[column]
      const a=fold&&i===2?1:0,b=fold&&!i?1:2
      const across=row.rails[b].clone().sub(row.rails[a])
      const along=high.rails[column].clone().sub(low.rails[column])
      const normal=point().crossVectors(across,along).normalize()
      const u=(tile*lane+pad+column*(lane/2-pad))/width
      const v=(bottom-(bottom-top)*row.t)/width
      const color=scale(row.color,fold&&i===1?1.01:.95)
      const k=surface.vertex(p,normal,u,v,color,p.y<=.0002?still:row.wind)
      if(i&&j)surface.quad(k-cols-1,k-cols,k,k-1)
    }
  }
}

// Route narrow culms, pedicels and seed cases down the same registered
// strip as their leaves. Keep the underlying limb's transported frame.
export function culm(surface,tile,path,radii,sides,opt){
  const first=surface.count
  let length=0
  for(let i=1;i<path.length;i++)length+=path[i].distanceTo(path[i-1])
  limb(surface,path,radii,sides,{...opt,tile:length,repeats:1})
  for(let i=first*2;i<surface.uv.length;i+=2){
    surface.uv[i]=(tile*lane+pad+surface.uv[i]*(lane-2*pad))/width
    const tip=opt.pointed&&i===surface.uv.length-2
    surface.uv[i+1]=(bottom-(bottom-top)*(tip?1:clamp(-surface.uv[i+1])))/width
  }
}

export function detail(name,center,direction,span,bareWood=false){
  return {name,point:center.toArray(),eye:center.clone().addScaledVector(direction.clone().normalize(),span*2.7).toArray(),
    width:span,fov:21,bareWood}
}
