import {inspector} from './compare.js'

const el = key => document.getElementById(key)
const text = (key, value) => { el(key).textContent = value }
const show = (key, visible) => { el(key).hidden = !visible }
const value = key => el(key).value.trim()
const put = (key, data) => { el(key).value = data ?? '' }
const options = (key, entries) => el(key).replaceChildren(...entries.map(([id, label]) => new Option(label, id)))
const api = '/api/references'
let catalogue, pack, slot, dirty = false, busy = false, forking = false, timeout
const current = () => pack.views.find(v => v.slot === slot)
const preset = () => catalogue.presets[pack.archetype]
const path = () => api + '/' + pack.id
const viewPath = id => path() + '/views/' + id
const url = view => view && viewPath(view.slot) + '?sha=' + view.sha256
const previous = () => ({revision:pack.revision})
const selected = () => pack.views.find(v => v.slot === value('comparison'))

function report(message, error = false) {
  clearTimeout(timeout)
  el('message').classList.toggle('error', error)
  el('message').querySelector('span').textContent = message
  show('message', true)
  if (!error) timeout = setTimeout(() => show('message', false), 4800)
}
el('message').querySelector('button').onclick = () => show('message', false)
const viewer = inspector(report)

async function request(endpoint, method = 'GET', body) {
  const headers = {'X-Thrum-Reference':'1'}
  if (body && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json'
    body = JSON.stringify(body)
  }
  const response = await fetch(endpoint, {method, headers, body, cache:'no-store'})
  const result = await response.json()
  if (!response.ok) {
    const errors = result.detail
    throw Error(Array.isArray(errors) ? errors.map(e => e.loc.at(-1) + ' · ' + e.msg).join(' / ') : errors)
  }
  return result
}

async function task(work) {
  if (busy) return
  busy = true
  show('message', false)
  const surfaces = ['actions','slots','details','newForm']
  surfaces.forEach(id => { el(id).inert = true })
  el('new').disabled = true
  try { await work() }
  catch (err) {
    if (el('create').open) text('formError', err.message)
    else report(err.message, true)
  } finally {
    busy = false
    surfaces.forEach(id => { el(id).inert = false })
    el('new').disabled = false
  }
}

function status() {
  text('status', pack.locked ? 'Locked' : dirty ? 'Unsaved' : 'Saved')
  el('save').disabled = !dirty
  el('lock').disabled = !pack.views.length || !value('intent')
}

function details(view) {
  const on = view && !!current()
  show('view', on)
  show('brief', !on)
  el('briefTab').setAttribute('aria-pressed', String(!on))
  el('viewTab').setAttribute('aria-pressed', String(on))
}

function edits() {
  const axes = ['x','y','z'].map(id => value(id))
  if (axes.some(Boolean) && !axes.every(Boolean)) throw Error('Enter all three dimensions or leave all three empty.')
  const constraints = {
    size_m: axes.every(Boolean) ? axes.map(Number) : null,
    placement:value('placement'), avoid:value('avoid'), clearance_m:Number(value('clearance'))
  }
  const labels = {}
  if (current()) {
    labels[slot] = {
      label:value('label'), role:value('role'), origin:value('origin'), notes:value('notes'),
      span_m:value('span') ? Number(value('span')) : null
    }
    if (!labels[slot].label) throw Error('Name this view before saving.')
  }
  return {...previous(), title:value('title'), intent:value('intent'), constraints, labels}
}

async function save() {
  if (!dirty) return
  pack = await request(path(), 'PUT', edits())
  dirty = false
  status()
}

function dropTarget(node, target) {
  node.ondragover = e => {
    e.preventDefault()
    if (!pack.locked) node.classList.add('dropping')
  }
  node.ondragleave = () => node.classList.remove('dropping')
  node.ondrop = e => {
    e.preventDefault()
    node.classList.remove('dropping')
    if (!pack.locked) receive(target(), [...e.dataTransfer.files])
  }
}

function slots() {
  el('slots').replaceChildren()
  const bySlot = new Map(pack.views.map(view => [view.slot, view]))
  const available = preset().slots.filter(([key]) => !pack.locked || bySlot.has(key))
  text('count', pack.views.length + (pack.locked ? '' : ' / ' + available.length))
  for (const [key,label,role] of available) {
    const view = bySlot.get(key)
    const button = document.createElement('button')
    button.setAttribute('aria-pressed', String(key === slot))
    const preview = document.createElement(view ? 'img' : 'span')
    preview.className = 'thumb'
    if (view) {
      preview.alt = ''
      preview.src = url(view) + '&thumbnail=1'
      preview.loading = 'lazy'
      preview.draggable = false
    } else preview.textContent = '+'
    const words = document.createElement('span')
    const name = document.createElement('strong')
    const sub = document.createElement('small')
    name.textContent = view?.label || label
    sub.textContent = view ? view.origin : role[0].toUpperCase() + role.slice(1)
    words.append(name,sub)
    button.append(preview,words)
    button.onclick = () => task(async () => {
      await save()
      slot = key
      render()
      if (!view && !pack.locked) el('files').click()
    })
    dropTarget(button, () => key)
    el('slots').append(button)
    if (slot === key) button.scrollIntoView({block:'nearest', inline:'nearest'})
  }
}

function picture() {
  const view = current(), other = selected()
  show('tools', !!other)
  show('empty', !view)
  show('surface', !!view)
  for (const key of ['fit','native','minus','plus','zoom']) show(key, !!view)
  show('replace', view && !pack.locked)
  const caption = preset().slots.find(([id]) => id === slot)[1]
  text('heading', view?.label || caption)
  text('dimensions', view ? view.width + ' × ' + view.height + ' px' : '')
  text('dropTitle', 'Add ' + caption.toLowerCase())
  const hints = view ? view.audit.warnings : []
  const hint = other ? 'Drag to pan. Scroll to zoom. Hold Blink or press Tab on the image to switch views. Escape exits the image.'
    : view ? 'Drag to pan. Scroll to zoom. Set an image width in View details for a scale bar.'
      : 'Multiple pictures fill empty views in order. Sources stay local.'
  text('summary', hints.length ? hints.join(' · ') + ' · ' + hint : hint)
  viewer.show(url(view), url(other), view?.span_m).catch(() => report('Could not decode the checked image. Reload this pack.',true))
}

function render() {
  show('workspace', true)
  show('intro', false)
  show('actions', true)
  const record = {id:pack.id,title:pack.title}
  const index = catalogue.packs.findIndex(p => p.id === pack.id)
  if (index < 0) catalogue.packs.push(record)
  else catalogue.packs[index] = record
  options('pack',catalogue.packs.map(p => [p.id, p.title]))
  put('pack',pack.id)
  text('kind',preset().label)
  slots()
  const view = current()
  const other = pack.views.filter(v => v.slot !== slot)
  options('comparison', [['','Compare with…'],...other.map(v => [v.slot,v.label])])
  show('comparison',view && other.length)
  el('viewTab').disabled = !view
  el('brief').disabled = el('view').disabled = pack.locked
  for (const field of ['title','intent']) put(field,pack[field])
  el('intent').placeholder = preset().prompt
  for (const field of ['placement','avoid']) put(field, pack.constraints[field])
  put('clearance',pack.constraints.clearance_m)
  for (const [i,key] of ['x','y','z'].entries()) put(key,pack.constraints.size_m?.[i])
  if (view) {
    for (const field of ['label','role','origin','notes']) put(field,view[field])
    put('span',view.span_m)
    text('digest','PNG SHA-256 · ' + view.sha256)
  }
  details(!el('view').hidden)
  for (const key of ['save','lock','remove','intake']) show(key,!pack.locked)
  show('export',pack.locked && catalogue.game)
  text('export','Export to ' + catalogue.game)
  text('handoffHeading',pack.locked ? 'Agent handoff' : 'Construction view')
  text('instruction',pack.locked
    ? 'refs/' + pack.id + '/manifest.json · SHA-256 ' + pack.manifest_sha256
    : preset().peel)
  text('copy',pack.locked ? 'Copy handoff' : 'Copy peel brief')
  history.replaceState(null,'','?pack=' + pack.id + '&slot=' + slot)
  picture()
  status()
}

async function openPack(id, focus) {
  const next = await request(api + '/' + encodeURIComponent(id))
  pack = next
  const allowed = preset().slots.map(item => item[0])
  slot = allowed.includes(focus) && (!pack.locked || pack.views.some(v => v.slot === focus))
    ? focus : pack.views[0]?.slot || allowed[0]
  dirty = false
  render()
}

function receive(first, files) {
  task(async () => {
    if (!files.length) throw Error('Drop a local picture file.')
    const all = preset().slots.map(([key]) => key)
    const next = all.slice(all.indexOf(first) + 1).concat(all.slice(0,all.indexOf(first)))
    const targets = [first,...next.filter(key => !pack.views.some(v => v.slot === key))]
    if (files.length > targets.length) throw Error('There are only ' + targets.length + ' available views in this pack.')
    if (pack.views.some(v => v.slot === first) && !confirm('Replace this picture and reset its notes and scale?')) return
    await save()
    let count = 0
    try {
      for (const file of files) {
        const data = new FormData()
        data.append('revision',pack.revision)
        data.append('file',file)
        pack = await request(viewPath(targets[count]),'POST',data)
        count++
      }
    } finally {
      slot = first
      render()
      details(true)
    }
    report(count + (count === 1 ? ' view added.' : ' views added.'))
  })
}

function create(type = 'world', fork = false) {
  forking = fork
  el('newForm').reset()
  put('preset',type)
  el('preset').disabled = fork
  text('formError','')
  text('newTitle',fork ? 'New version' : 'New brief')
  text('start',fork ? 'Create version' : 'Create brief')
  show('idea',!fork)
  el('purpose').placeholder = catalogue.presets[type].prompt
  if (fork) {
    put('name',pack.title + ' v2')
    put('key',pack.id.slice(0,45) + '-v2')
  }
  el('key').dataset.edited = ''
  el('create').showModal()
  el('name').focus()
}

el('newForm').onsubmit = e => {
  e.preventDefault()
  task(async () => {
    if (pack) await save()
    const base = {id:value('key'),title:value('name')}
    const next = forking
      ? await request(path() + '/fork','POST',{...base,...previous()})
      : await request(api,'POST',{...base,archetype:value('preset'),intent:value('purpose')})
    el('create').close()
    pack = next
    slot = pack.views[0]?.slot || preset().slots[0][0]
    render()
    details(false)
  })
}
el('new').onclick = () => create()
el('fork').onclick = () => create(pack.archetype,true)
el('newForm').querySelector('.close').onclick = () => el('create').close()
el('key').oninput = () => { el('key').dataset.edited = 'yes' }
el('name').oninput = () => {
  if (!el('key').dataset.edited) put('key',value('name').toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-|-$/g,'').slice(0,48))
}
el('preset').onchange = () => { el('purpose').placeholder = catalogue.presets[value('preset')].prompt }
el('details').onsubmit = e => e.preventDefault()
el('details').oninput = () => {
  dirty = true
  status()
  viewer.setSpan(Number(value('span')) || null)
}
el('briefTab').onclick = () => details(false)
el('viewTab').onclick = () => details(true)
el('browse').onclick = el('replace').onclick = () => el('files').click()
el('files').onchange = e => {
  receive(slot,[...e.target.files])
  e.target.value = ''
}
dropTarget(el('viewport'), () => slot)
el('comparison').onchange = picture
el('pack').onchange = () => task(async () => {
  const next = value('pack')
  put('pack',pack.id)
  await save()
  await openPack(next)
})
el('save').onclick = () => task(async () => {
  await save()
  render()
  report('Changes saved.')
})
el('remove').onclick = () => task(async () => {
  if (!confirm('Clear this view from the draft?')) return
  await save()
  pack = await request(viewPath(slot),'DELETE',previous())
  render()
})
el('lock').onclick = () => task(async () => {
  if (!confirm('Lock ' + pack.views.length + ' reference views? You can start another version later.')) return
  await save()
  const receipt = await request(path() + '/lock','POST',previous())
  await openPack(pack.id,slot)
  report('Saved ' + receipt.path)
})
el('export').onclick = () => task(async () => {
  if (!confirm('Copy these private references into ' + catalogue.game + '/world/refs/' + pack.id + '?')) return
  const receipt = await request(path() + '/export','POST',previous())
  text('instruction',receipt.path + ' · SHA-256 ' + receipt.manifest_sha256)
  report('Verified ' + receipt.path)
})
el('copy').onclick = () => task(async () => {
  const brief = pack.locked ? [pack.title,pack.intent,el('instruction').textContent,
    JSON.stringify(pack.constraints),'Private references only. Verify each file against the manifest before use.']
    : [value('intent'),preset().peel]
  await navigator.clipboard.writeText(brief.filter(Boolean).join('\n'))
  report(pack.locked ? 'Handoff copied.' : 'Construction brief copied.')
})
window.onbeforeunload = e => {
  if (dirty) { e.preventDefault(); e.returnValue = '' }
}

const icons = {
  world:'M2 18 9 5l4 7 3-5 6 11ZM6 12l3 2 2-2 2 1',
  district:'M3 20V8l7-3v15m0-10 5-3v13m0-16 6-2v18M1 20h22M6 11v1m0 3v1m12-9v1m0 3v1m0 3v1',
  building:'M2 10 12 3l10 7M5 8v12h14V8m-9 12v-8h4v8',
  flora:'M12 22v-8C4 15 3 10 3 5q9 0 9 9Zm0-3q1-9 10-9c0 5-3 9-10 9Z',
  creature:'M7 17c0-3 3-6 5-6s5 3 5 6-3 2-5 2-5 1-5-2ZM5 9q-3-3-3 1t4 2ZM10 5q-3-4-3 0t4 2ZM14 5q3-4 3 0t-4 2ZM19 9q3-3 3 1t-4 2Z',
  vehicle:'M4 13h16l-2-7H6ZM2 18h20v-3l-2-2H4l-2 2Zm3 0v3m14-3v3M5 15h2m10 0h2',
  mechanism:'M2 12h5m10 0h5M12 2v5m0 10v5M5 5l3 3m8 8 3 3M5 19l3-3m8-8 3-3M4 12a8 8 0 1 0 16 0 8 8 0 1 0-16 0Zm6 0a2 2 0 1 0 4 0 2 2 0 1 0-4 0Z',
  equipment:'M8 3q4 5 8 0l6 4-3 5-3-2v11H8V10l-3 2-3-5Z',
  prop:'M3 7l9-5 9 5v10l-9 5-9-5Zm0 0 9 5 9-5m-9 5v10',
  material:'M2 7l10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5'
}

task(async () => {
  catalogue = await request(api)
  options('preset',Object.entries(catalogue.presets).map(([id,item]) => [id,item.label]))
  for (const id of ['role','origin']) options(id,catalogue[id + 's'].map(name => [name,name]))
  if (catalogue.packs.length) {
    const params = new URLSearchParams(location.search)
    const target = catalogue.packs.find(p => p.id === params.get('pack')) || catalogue.packs[0]
    await openPack(target.id,params.get('slot'))
    return
  }
  show('intro',true)
  for (const [id,type] of Object.entries(catalogue.presets)) {
    const button = document.createElement('button')
    const ns = 'http://www.w3.org/2000/svg'
    const svg = document.createElementNS(ns,'svg'), graphic = document.createElementNS(ns,'path')
    svg.setAttribute('viewBox','0 0 24 24')
    svg.setAttribute('fill','none')
    graphic.setAttribute('stroke','currentColor')
    graphic.setAttribute('stroke-width','1.4')
    graphic.setAttribute('stroke-linejoin','round')
    graphic.setAttribute('stroke-linecap','round')
    graphic.setAttribute('d',icons[id] || icons.prop)
    svg.append(graphic)
    const title = document.createElement('strong'), caption = document.createElement('span')
    title.textContent = type.label
    caption.textContent = type.slots.length + ' suggested views'
    button.append(svg,title,caption)
    button.onclick = () => create(id)
    el('templates').append(button)
  }
})
