// Fused corollas in the heath family taper at the neck and flare at
// the rim. The stalk ends at the centre of the base even on a coarse
// cup. Keep the stalk and that vertex on the same wind channels.
import {limb} from './mesh.mjs'
import {blend,clamp,mix,plus,TAU} from './math.mjs'

export function heathCup(surface,ped,axis,height,fixed,{
  chart=[0,0,1,1],pink=.72,fruit=false,compact=false,slender=false,globose=false,throat=.178
}={}){
  const [u0,v0,u1,v1]=chart
  const widths=globose&&!fruit?(compact?[.2,.46,throat-.013]:[.18,.346,.442,.492,.485,.431,.323,throat-.016,throat]):fruit?[.12,.34,.47,.54,.52,.41,.23,0]:
    compact?[.23,.42,.24]:slender?[.147,.329,.33,.28,.198,.216]:[.19,.36,.41,.26,.24,.31]
  const path=widths.map((_,j)=>plus(ped,axis,height*j/(widths.length-1)))
  const start=surface.count,sides=compact&&!fruit?4:globose?fruit?10:20:fruit?9:10
  limb(surface,path,widths.map(w=>w*height),sides,{
    tile:height,repeats:1,wind:()=>fixed,pointed:fruit,
    flute:globose?((t,dir,a)=>1+(fruit?.087:.028)*Math.cos(5*a)*Math.sin(t*Math.PI)):undefined,
    color:t=>fruit?blend([.23,.019,.012],[.72,.085,.025],(.57-.49*Math.cos(TAU*t))*pink):
      globose?blend([.93,.056,.29],[1,.968,.99],clamp(.038+.59*pink+.44*Math.sin(Math.PI*t)*(.68+.32*pink))):
      slender?blend([.91,.141,.32],[1,.948,.99],pink*(1-.37*t)+.21*Math.sin(Math.PI*t)):
      blend([1,.54,.51],[1,.98,1],pink+(1-pink)*t),
    move:(q,i,k,a)=>{
      if(fruit||compact)return
      if(globose&&i===widths.length-1)q.addScaledVector(axis,-height*.029*(1-Math.cos(5*a)))
      if(!globose&&i===5&&k%2)q.addScaledVector(axis,-height*(slender?.036:.095))
    }
  })
  for(let i=start;i<surface.count;i++){
    if(globose&&!compact){
      const rib=Math.cos(TAU*5*surface.uv[2*i])
      surface.c[4*i+1]=Math.round(surface.c[4*i+1]*(.942+.058*rib))
      surface.c[4*i+2]=Math.round(surface.c[4*i+2]*(.971+.029*rib))
    }
    surface.uv[2*i]=mix(u0,u1,surface.uv[2*i])
    surface.uv[2*i+1]=mix(v0+.014,v1,clamp(-surface.uv[2*i+1]))
  }
  const cap=surface.vertex(ped,axis.clone().negate(),mix(u0,u1,.5),v0,[.44,.19,.06],fixed)
  for(let k=0;k<sides;k++)surface.i.push(cap,start+k+1,start+k)
}
