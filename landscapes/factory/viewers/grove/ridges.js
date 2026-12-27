// A non-playable continuation of the survey. Weld the first ring to every
// boundary sample and progressively decimate the next rings. The channel
// continues between ridges instead of spreading across an infinite plane.
export function ridges(world,heights,{section,noise,ramp,clamp,mix},landscape={}){
  // Optional high country belongs outside the playable survey. The first
  // ring is still welded sample for sample, independent of the recipe.
  const summit=landscape?.height??0
  const outlet=landscape?.downstream??1
  if(!Number.isFinite(outlet)||outlet<0||outlet>2)throw Error('Invalid downstream scale')
  const rotation=(landscape?.strike??27)*Math.PI/180
  if(!Number.isFinite(summit)||summit<0||!Number.isFinite(rotation))throw Error('Invalid surrounding range')
  const sine=Math.sin(rotation),cosine=Math.cos(rotation)
  const {origin:[x0,z0],width,length}=world.grid,x1=x0+width,z1=z0+length
  const pos=[],indices=[],offset=world.seed
  const field=(x,z,d)=>{
    const u=clamp(x,x0,x1),v=clamp(z,z0,z1)
    const edge=heights[Math.round(v-z0)*(width+1)+Math.round(u-x0)]
    if(!d)return edge
    const row=section(world,v),delta=z-v
    const stage=-world.river.fall*z+(world.river.datum??0)
    const channel=row.center+Math.sin(delta/76)*44+Math.sin(delta/32)*11
    const bank=world.river.enabled===false?Math.max(56,d*.56):Math.abs(x-channel)-row.half
    const f=(s,i)=>noise(x/s,z/s,offset+i)
    const shoulder=clamp(bank*.69,-2,world.relief?.height??120)
    // Smaller clefts follow the long ridges. A warped domain keeps
    // diagonals and straight grid rows from printing on a silhouette.
    const s0=x+28*(f(91,16)-.5)+9*(f(29,17)-.5)
    const t=z+36*(f(127,10)-.5)+9*(f(32,32)-.5)
    const tooth=(s,n)=>1-Math.abs(noise((s0*.83+t*.56)/s,(t*.83-s0*.56)/s,offset+n)*2-1)
    const blade=tooth(86,3)
    const fold=blade*(.27+.11*tooth(48,13))+.129*tooth(28,15)
    const grit=.058*tooth(14,39)+.034*tooth(6.7,22)
    const ridge=.27+.61*f(184,25)+fold+.117*f(49,31)+grit
    const shards=.041*tooth(4,58)+.03*tooth(3.2,68)
    // Keep an open middle distance before the high folds of the basin.
    const edgeFade=ramp(12,65,d)
    const h=shoulder*(ridge+shards*edgeFade)*(.79-.2*ramp(80,240,d)+.84*ramp(290,660,d))+stage
    const foot=mix(edge,h,ramp(0,87,d))
    const base=mix(foot,h,.88*(1-ramp(2,26,bank))*ramp(0,24,d))+
      ramp(0,18,d)*ramp(0,16,bank)*(f(7,53)-.5)*2.5
    if(!summit||d<68)return base
    // Beyond the river's last bend, adjacent watersheds overlap. A common
    // strike shapes their crests. Smaller folds cut the spurs on a bias.
    // The outlet turns before the divide so it never cuts a straight V
    // all the way up a mountain in the distance.
    const warpX=s0+67*(f(256,416)-.5)
    const warpZ=t+72*(f(221,731)-.5)
    const along=warpX*cosine+warpZ*sine
    const across=warpZ*cosine-warpX*sine
    const fault=(size,i,tilt=0,ratio=1.27)=>{
      const value=noise((along+across*tilt)/(size*ratio),(across-along*tilt)/size,offset+i)
      return 1-Math.abs(2*value-1)
    }
    const faultLine=fault(254,583,.13,1.63)
    const crest=fault(147,814,-.08)
    const spine=.26+.43*f(319,1193)+.19*faultLine+.17*crest
    const rib=.085*fault(72,282,.58)+.047*fault(41,828,-.37)+.031*fault(29,109,.42)
    const talus=.017*tooth(16,87)+.013*tooth(8,175)
    const headwaters=mix(1,outlet,ramp(z0-60,z1+40,z))
    const altitude=summit*headwaters*(spine*.95+rib+talus-.187)
    const shelf=ramp(68,147,d)*(1-ramp(156,272,d))
    const lower=.22*altitude*shelf*ramp(7,84,bank)
    const front=.49*altitude*ramp(142,317,d)*(1-.32*ramp(337,445,d))
    const running=clamp(1.09-.84*ramp(373,572,d),.32,1)
    const end=altitude*ramp(346,558,d)*(1.02-.21*ramp(666,846,d))
    return mix(base,Math.max(base*running,lower,front,end),ramp(68,144,d))
  }
  for(const [size,position] of [
    [width,(u,d)=>[x0-d+(width+2*d)*u,z0-d]],
    [length,(u,d)=>[x1+d,z0-d+(length+2*d)*u]],
    [width,(u,d)=>[x1+d-(width+2*d)*u,z1+d]],
    [length,(u,d)=>[x0-d,z1+d-(length+2*d)*u]]
  ]){
    let previous
    for(let n=0;n<=134;n++){
      const d=Math.round(1.65*n+.012*n**2.24)
      const stride=n<3?1:n<28?3:n<91?6:4
      const ring=[]
      for(let j=0;j<size+stride;j+=stride){
        const i=Math.min(size,j)
        const [x,z]=position(i/size,d)
        ring.push({i,id:pos.length/3})
        pos.push(x,field(x,z,d),z)
      }
      if(previous){
        let a=0,b=0
        while(a<previous.length-1||b<ring.length-1){
          const p=previous[a].id,q=ring[b].id
          if((previous[a+1]?.i??Infinity)<=(ring[b+1]?.i??Infinity))indices.push(p,previous[++a].id,q)
          else indices.push(p,ring[++b].id,q)
        }
      }
      previous=ring
    }
  }
  return {pos,indices}
}
