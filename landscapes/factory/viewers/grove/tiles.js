// Coarsen only the interior. Every boundary sample stays in the triangle list,
// so two neighbours can select any level independently. X east and Z south.
export function grid(w,h,stride){
  const indices=[]
  const at=(x,z)=>z*w+x
  for(let j=0;j<h-1;j+=stride)for(let i=0;i<w-1;i+=stride){
    const x=Math.min(w-1,i+stride),z=Math.min(h-1,j+stride)
    if(stride===1||i>0&&j>0&&x<w-1&&z<h-1){
      indices.push(at(i,j),at(i,z),at(x,z),at(i,j),at(x,z),at(x,j))
    }else if(x-i<2||z-j<2){
      for(let b=j;b<z;b++)for(let a=i;a<x;a++){
        indices.push(at(a,b),at(a,b+1),at(a+1,b+1),at(a,b),at(a+1,b+1),at(a+1,b))
      }
    }else{
      const ring=[at(i,j)]
      if(!i)for(let b=j+1;b<z;b++)ring.push(at(i,b))
      ring.push(at(i,z))
      if(z===h-1)for(let a=i+1;a<x;a++)ring.push(at(a,z))
      ring.push(at(x,z))
      if(x===w-1)for(let b=z-1;b>j;b--)ring.push(at(x,b))
      ring.push(at(x,j))
      if(!j)for(let a=x-1;a>i;a--)ring.push(at(a,j))
      const middle=at((i+x)>>1,(j+z)>>1)
      for(let k=0;k<ring.length;k++)indices.push(middle,ring[k],ring[(k+1)%ring.length])
    }
  }
  return w*h>65535?new Uint32Array(indices):new Uint16Array(indices)
}


// A refined rectangle replaces a piece of the survey. Along its four outer
// sides remove all intermediate edge vertices, keeping the 00–11 diagonal
// in the transition strip. Interior tile seams keep every high sample.
export function stitched(w,h,stride,ratio,sides){
  const tri=grid(w,h,stride)
  if(!sides||ratio===1)return tri
  const indices=[]
  if(stride>1&&stride<=ratio){
    const at=(x,z)=>z*w+x
    for(let i=0;i<w-1;i+=ratio)for(let j=0;j<h-1;j+=ratio){
      const x=i+ratio,z=j+ratio
      if(i>0&&j>0&&x<w-1&&z<h-1){
        for(let a=i;a<x;a+=stride)for(let b=j;b<z;b+=stride){
          indices.push(at(a,b),at(a,b+stride),at(a+stride,b+stride),at(a,b),at(a+stride,b+stride),at(a+stride,b))
        }
        continue
      }
      const ring=[]
      for(let v=j;v<z;v+=i?stride:sides&1?ratio:1)ring.push(at(i,v))
      for(let u=i;u<x;u+=z<h-1?stride:sides&8?ratio:1)ring.push(at(u,z))
      for(let v=z;v>j;v-=x<w-1?stride:sides&2?ratio:1)ring.push(at(x,v))
      for(let u=x;u>i;u-=j?stride:sides&4?ratio:1)ring.push(at(u,j))
      const mid=at(i+ratio/2,j+ratio/2)
      for(let b=0;b<ring.length;b++)indices.push(mid,ring[b],ring[(b+1)%ring.length])
    }
    return w*h>65535?new Uint32Array(indices):new Uint16Array(indices)
  }
  const snap=i=>{
    let x=i%w,z=Math.floor(i/w)
    if((sides&1)&&!x)z=Math.ceil(z/ratio)*ratio
    if((sides&2)&&x===w-1)z=Math.floor(z/ratio)*ratio
    if((sides&4)&&!z)x=Math.ceil(x/ratio)*ratio
    if((sides&8)&&z===h-1)x=Math.floor(x/ratio)*ratio
    return z*w+x
  }
  for(let i=0;i<tri.length;i+=3){
    const a=snap(tri[i]),b=snap(tri[i+1]),c=snap(tri[i+2])
    if(a!==b&&a!==c&&b!==c)indices.push(a,b,c)
  }
  return w*h>65535?new Uint32Array(indices):new Uint16Array(indices)
}

// Split the survey on the refinement boundary so the ground draws once.
export function blocks(world,local){
  const {origin:[x,z],width,length,step}=world.grid
  const [a,b]=local?.origin||[x,z]
  const f=local?.step||step
  const c=local?a+(local.nx-1)*f:x,d=local?b+(local.nz-1)*f:z
  const X=[...new Set([x,a,c,x+width])],Z=[...new Set([z,b,d,z+length])]
  const result=[]
  for(let u=0;u<X.length-1;u++)for(let v=0;v<Z.length-1;v++){
    const fine=X[u]===a&&Z[v]===b&&!!local
    const resolution=fine?f:step,limit=fine?16:64*step
    for(let i=X[u];i<X[u+1];i+=limit)for(let j=Z[v];j<Z[v+1];j+=limit){
      const right=Math.min(i+limit,X[u+1]),bottom=Math.min(j+limit,Z[v+1])
      const w=(right-i)/resolution+1,h=(bottom-j)/resolution+1
      const sides=fine?+(i===a)+2*(right===c)+4*(j===b)+8*(bottom===d):0
      result.push({left:i,top:j,w,h,step:resolution,ratio:step/resolution,sides,fine})
    }
  }
  return result
}
