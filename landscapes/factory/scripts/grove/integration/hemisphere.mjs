// A controlled test for dark outlines under curved foliage.
// All four shading normals point out of the triangle's +Z hemisphere.
import {resolve,join} from 'node:path'
import {mkdirSync,copyFileSync} from 'node:fs'
import {mesh} from '../exhibit.mjs'
import {cook} from '../thrum.mjs'
import {save} from '../files.mjs'
const [from,to,exe]=process.argv.slice(2)
const dir=resolve(to),source=join(dir,'source')
mkdirSync(source,{recursive:true})
for(const file of ['ivory.png','still.linear.png'])copyFileSync(join(from,'source',file),join(source,file))
const r=.68,d=Math.sqrt(1-r*r)
const points=[-.84,.95,0,.84,.95,0,.84,2.09,0,-.84,2.09,0]
const triangles=[0,1,2,0,2,3],uv=new Float32Array([0,1,1,1,1,0,0,0])
mesh('leaf',source,points,triangles,uv,new Float32Array([r,0,d,-r,0,d,-r,0,d,r,0,d]))
mesh('flat',source,points,triangles,uv,new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]))
const publication=cook({dir,expected:8,textureCount:2,meshCount:2},resolve(exe),false)
const draws=[{mesh:'leaf',color:'ivory',tint:[.72,.72,.72,1],rough:.85,shadow:false,mask:'still',cutout:true,
  instances:[{key:'1',root:[0,0,0],scale:1,yaw:0}]}]
const shots=[[0,2.5],[1.8,1.8],[2.4,1.15],[2.4,.63],[2.4,-1.15]].map(([x,z])=>({
  name:'view '+x+' '+z,eye:[x,1.52,z],at:[0,1.52,0],fov:40}))
save(join(dir,'probe.json'),{extent:[800,450],fps:30,settle:7,interval:3,temporal:'spatial',
  sun:[184,48],exposure:-.72,grove:{indexed:true},draws,shots})
console.log(publication.head)

