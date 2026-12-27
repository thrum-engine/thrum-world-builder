// The same 00–11 diagonal as the survey. This view over a bounded refinement
// is shared by the compiler, player movement, mesh export and review renderer.
export function refined(coarse,meta,heights){
  if(!meta)return coarse
  const {origin:[x0,z0],step,nx,nz}=meta
  if(heights.length!==nx*nz)throw Error('Incorrect local surface size')
  return (x,z)=>{
    const a=(x-x0)/step,b=(z-z0)/step
    if(a<0||b<0||a>nx-1||b>nz-1)return coarse(x,z)
    const i=Math.min(nx-2,Math.floor(a)),j=Math.min(nz-2,Math.floor(b)),u=a-i,v=b-j,k=j*nx+i
    return heights[k]*(1-Math.max(u,v))+heights[k+nx+1]*Math.min(u,v)+heights[k+(u>v?1:nx)]*Math.abs(u-v)
  }
}
