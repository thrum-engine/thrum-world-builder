// How different two ways of drawing the same moment look, for choosing where the coarser versions may take over.

export function pixels(canvas){return canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data}
export function difference(a,b){
  let sum=0,most=0,seen=0;const n=a.length/4,w=[]
  for(let i=0;i<a.length;i+=4){const d=Math.max(Math.abs(a[i]-b[i]),Math.abs(a[i+1]-b[i+1]),Math.abs(a[i+2]-b[i+2]));sum+=d;if(d>most)most=d;if(d>8)seen++}
  return {mean:+(sum/n).toFixed(3),most,over8:+(100*seen/n).toFixed(3)} // of 255; over8: percent of the picture that differs by more than 8
}
