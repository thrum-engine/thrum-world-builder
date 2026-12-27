// Verify that an opaque housing has not trapped its own lights. Keep the
// luminous glass in both shots. Measure the path and foot of the post.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {json,fileHash} from '../files.mjs'

export async function lamplight(id,lit,control,retain){
  const load=(run,key)=>json(join(run.out,key+'.json'))
  const {lights,lightSetting,...scene}=load(lit,'scene')
  const {lightSetting:off,...unlit}=load(control,'scene')
  assert.equal(lightSetting,'dusk')
  assert.equal(off,'control')
  assert.equal(lights.length,6)
  assert.deepEqual(scene,unlit,'The only physical change must be the fitted lights')
  const a=load(lit,'thrum'),b=load(control,'thrum')
  assert.equal(a.dropped+b.dropped,0)
  assert.deepEqual(a.extent,b.extent)
  const pose=({file,name,eye,at,fov,frame,simulationUs})=>({file,name,eye,at,fov,frame,simulationUs})
  assert.deepEqual(a.shots.map(pose),b.shots.map(pose))
  assert(control.summary.images.every(q=>!q.clipped))
  const pixels=async(run,i)=>{
    const {file,hash}=run.summary.images[i]
    assert.equal(file,a.shots[i].file)
    const image=join(run.out,file)
    assert.equal(fileHash(image),hash)
    const [width,height]=a.extent
    const top=Math.floor(height*2/3)
    return sharp(image).removeAlpha().extract({left:0,top,width,height:height-top}).raw().toBuffer()
  }
  const images=[]
  for(const name of ['Lens','Boot','Parting','Lane','Twilight']){
    const i=a.shots.findIndex(q=>q.name===name)
    assert(i>=0,'Missing lamp camera '+name)
    const {file,simulationUs}=a.shots[i]
    const baseline=retain(join(control.out,file),id+'-control-'+file)
    const row={name,file:id+'-'+file,baseline,simulationUs}
    if(name==='Boot'||name==='Lane'){
      const [x,y]=await Promise.all([pixels(lit,i),pixels(control,i)])
      assert.equal(x.length,y.length)
      const samples=x.length/3
      let warm=0
      for(let j=0;j<x.length;j+=3){
        const red=x[j]-y[j],blue=x[j+2]-y[j+2]
        if(red>=15&&red-blue>=15)warm++
      }
      assert(warm>samples*.01,name+' needs visible warm light on the lower third of the frame')
      Object.assign(row,{samples,warm})
    }
    images.push(row)
  }
  return {extent:a.extent,poses:a.shots.length,images,
    receipt:retain(join(control.out,'receipt.json'),id+'-control-receipt.json')}
}
