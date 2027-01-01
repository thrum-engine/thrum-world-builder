// What lies behind the words. They stand straight on the place, which is out of focus; where it is too bright or too dark for small letters it is shaded, from the
// border of the window inwards and without an edge. Only where her hair or a sleeve comes under the words there is paper behind them, in the colours of the place.
// Dark ink on bright places, light ink on dark ones, and always as far apart as small letters need.

import {shown} from '../skin/film.js'

const coded=v=>v<=.0031308?12.92*v:1.055*Math.min(1,v)**(1/2.4)-.055,linear=v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4
export const bright=c=>.2126*c[0]+.7152*c[1]+.0722*c[2]
export const css=c=>c.map(v=>Math.round(255*coded(v))).join(' ')
export const contrast=(a,b)=>(Math.max(a,b)+.05)/(Math.min(a,b)+.05)
export const toned=(c,to,a)=>c.map(v=>linear(coded(v)*(1-a)+to*a)) // with white (1) or black (0) laid over it, as a browser does that
const DARK=.012,LIGHT=.92,MOST=.22 // the two inks of showcase.css, and the deepest shade that nobody takes for a box

// What stands behind her in one direction, as the picture shows it: linear numbers, 1 is white. Null while there is nothing to read.
export function placeAt(T,{scene,renderer},d){
  const {background:b,backgroundIntensity:k,backgroundRotation:turn}=scene,{data,width:w,height:h}=b?.image??{}
  if(!(data?.length>=4*w*h))return null
  const u=((Math.atan2(d.z,d.x)+turn.y)/(2*Math.PI)+.5)%1,i=Math.floor((u+1)%1*w),j=Math.min(h-1,Math.floor((Math.asin(Math.max(-1,Math.min(1,d.y)))/Math.PI+.5)*h)),o=4*(j*w+Math.min(w-1,i))
  return shown([0,1,2].map(c=>(data instanceof Uint16Array?T.DataUtils.fromHalfFloat(data[o+c]):data[o+c])*k*renderer.toneMappingExposure))
}
// places: the colours that lie behind the words. Gives the ink; how much shade each place needs, and whether that is not enough there (short); the paper for each; one colour
// for the whole page; and the quieter ink of what is not chosen.
export function inks(places){
  const dark=places.reduce((s,c)=>s+bright(c),0)/places.length>.19,to=dark?1:0,fits=(c,low,high)=>dark?bright(c)>=high:bright(c)<=low
  const papers=places.map(c=>{while(!fits(c,.10,.52))c=c.map(v=>v+(to-v)*.05);return c})
  const shades=places.map(c=>{let a=0;while(a<MOST&&!fits(toned(c,to,a),.15,.30))a+=.01;return Math.min(a,MOST)}),short=places.map((c,i)=>!fits(toned(c,to,shades[i]),.17,.27))
  const all=[...papers,...places.flatMap((c,i)=>short[i]?[]:[toned(c,to,shades[i])])].map(bright),worst=dark?Math.min(...all):Math.max(...all)
  const soft=dark?Math.max(DARK,Math.min(.07,(worst+.05)/4.5-.05)):Math.min(LIGHT,Math.max(.66,4.5*(worst+.05)-.05))
  return {ink:dark?'dark':'light',shades,short,papers,page:papers[0].map((v,k)=>papers.reduce((s,p)=>s+p[k],0)/papers.length),soft:[soft,soft,soft],least:contrast(worst,dark?DARK:LIGHT)}
}
const down=colours=>`linear-gradient(180deg,${colours.map((c,i)=>`rgb(${c}) ${((i+.5)/colours.length*100).toFixed(0)}%`).join()})` // from top to bottom
export const washed=papers=>down(papers.map(css))
export const shaded=(shades,ink)=>down(shades.map(a=>`${ink==='dark'?'255 255 255':'0 0 0'}/${a.toFixed(2)}`))
