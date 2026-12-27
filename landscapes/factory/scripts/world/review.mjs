// Fully local, isolated captures of the actual reviewer. No running server required.
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createRequire} from 'node:module'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {homedir} from 'node:os'
import {createHash} from 'node:crypto'
const root=resolve(process.argv[2])
const repo=fileURLToPath(new URL('../../../',import.meta.url))
const json=path=>JSON.parse(readFileSync(path))
const list=json(join(root,'shortlist.json'))
const shots=process.argv.slice(3)
const defaults=!shots.length
if(defaults)shots.push('first','last')
const items=[list.base,...list.best]
const files={'/':'factory/viewers/world/index.html','/style.css':'factory/viewers/world/style.css',
  '/scene.js':'factory/viewers/world/scene.js','/terrain.mjs':'factory/scripts/world/terrain.mjs',
  '/three.js':'factory/node_modules/three/build/three.module.js'}
const hash=createHash('sha256').update(JSON.stringify([list,shots])).update(readFileSync(fileURLToPath(import.meta.url)))
for(const file of Object.values(files))hash.update(readFileSync(join(repo,file)))
const output=join(root,'review-'+hash.digest('hex').slice(0,12)+'.jpg')
if(existsSync(output)){console.log(output);process.exit(0)}
const require=createRequire(import.meta.url)
const bundled=join(homedir(),'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright')
const {chromium}=require(process.env.PLAYWRIGHT_PATH||(existsSync(bundled)?bundled:'playwright'))
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader']})
try{
  const w=448,h=252
  const cells=[]
  for(const item of items){
    const folder=join(root,item.revision)
    const report=json(join(folder,'build.json'))
    const views=report.recipe.views
    const names=defaults?[item===list.base?list.view:list.primary,views.at(-1).name]:shots
    if(defaults&&list.camera){
      const [x,y,z,yaw,pitch]=list.camera
      const {sample}=await import('./terrain.mjs')
      const h=new Float32Array(readFileSync(join(folder,'height.f32')).buffer.slice(0))
      const floor=Math.max(sample({...report,h},report.recipe,x,z),-z*report.recipe.river.fall)
      views.push({name:'Pinned camera',x,z,height:y-floor,yaw:yaw*180/Math.PI,pitch:pitch*180/Math.PI})
      names[0]='Pinned camera'
    }
    const page=await browser.newPage({viewport:{width:960,height:540}})
    page.setDefaultTimeout(10000)
    const errors=[]
    page.on('pageerror',err=>errors.push(err.message))
    await page.route('**/*',route=>{
      const {pathname,origin}=new URL(route.request().url())
      if(origin!=='http://terrain.test')return route.abort()
      if(pathname==='/state')return route.fulfill({json:{current:report}})
      if(pathname==='/notes')return route.fulfill({json:[]})
      if(Object.hasOwn(files,pathname))return route.fulfill({path:join(repo,files[pathname]),
        ...(pathname.endsWith('mjs')?{contentType:'text/javascript'}:{})})
      for(const f of ['ground.bin','surface.bin'])if(pathname==='/'+item.revision+'/'+f)
        return route.fulfill({path:join(folder,f)})
      return route.abort()
    })
    await page.goto('http://terrain.test/')
    await page.addStyleTag({content:'header,aside,footer,#tools,#status{display:none} main{display:block;height:100vh} section{height:100%}'})
    await page.waitForSelector('nav button',{state:'attached'})
    for(const name of names){
      await page.evaluate(async name=>{
        const el=[...document.querySelectorAll('nav button')].find(b=>b.textContent===name)
        if(!el)throw Error('Missing view '+name)
        el.click()
        for(let i=0;i<3;i++)await new Promise(requestAnimationFrame)
        if(document.querySelector('#status').textContent)throw Error(document.querySelector('#status').textContent)
      },name)
      if(errors.length)throw Error(errors.join(', '))
      const img=await page.screenshot({type:'jpeg',quality:90})
      const label=item===list.base?'Original':item.seed!=null?'Seed '+item.seed:'Option '+(item.i+1)
      cells.push({src:img.toString('base64'),label:label+'   ·   '+name+'   ·   '+item.revision.slice(0,7)})
    }
    await page.close()
  }
  const sheet=await browser.newPage()
  const src=await sheet.evaluate(async({cells,w,h,n})=>{
    const canvas=document.createElement('canvas')
    canvas.width=n*w;canvas.height=cells.length/n*(h+30)
    const ctx=canvas.getContext('2d')
    ctx.fillStyle='#182221';ctx.fillRect(0,0,canvas.width,canvas.height)
    ctx.font='14px sans-serif';ctx.fillStyle='#f6ead8'
    for(const [i,cell] of cells.entries()){
      const img=new Image()
      img.src='data:image/jpeg;base64,'+cell.src
      await img.decode()
      const x=i%n*w,y=Math.floor(i/n)*(h+30)
      ctx.fillText(cell.label,x+10,y+20)
      ctx.drawImage(img,x,y+30,w,h)
    }
    return canvas.toDataURL('image/jpeg',.91).split(',')[1]
  },{cells,w,h,n:shots.length})
  writeFileSync(output,Buffer.from(src,'base64'))
  console.log(output)
}finally{await browser.close()}
