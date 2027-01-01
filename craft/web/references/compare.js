// Pick points in native pixels. The two-point similarity transform
// preserves aspect ratio, so framing changes cannot hide local drift.
export function matchPair([p, q], [a, b]) {
  const x = b.x - a.x, y = b.y - a.y
  const dx = q.x - p.x, dy = q.y - p.y
  const d = x * x + y * y
  if (d < 4 || dx * dx + dy * dy < 4) throw Error('Pick two separated points on each picture.')
  const c = (x * dx + y * dy) / d, s = (x * dy - y * dx) / d
  return [c, s, -s, c, p.x - c * a.x + s * a.y, p.y - s * a.x - c * a.y]
}

export function unitBar(pixelsPerMetre) {
  const limit = 104 / pixelsPerMetre
  const scale = 10 ** Math.floor(Math.log10(limit))
  return [5, 2, 1].find(n => n * scale <= limit) * scale
}

const load = async src => {
  if (!src) return null
  const image = new Image()
  image.src = src
  await image.decode()
  return image
}

export function inspector(report) {
  const el = key => document.getElementById(key)
  const canvas = el('surface'), ctx = canvas.getContext('2d')
  let primary, secondary, generation = 0, span = null
  let zoom = 1, pan = {x: 0, y: 0}, drag = null, blink = false
  let picking = false, marks = [], transform
  let w, h, dpr

  const fit = img => Math.min(w / img.width, h / img.height)
  const paint = (image, align = false) => {
    ctx.save()
    ctx.translate(w / 2 + pan.x, h / 2 + pan.y)
    const basis = align ? primary : image
    const scale = fit(basis) * zoom
    // At inspection magnification expose native texels, not resampling blur.
    ctx.imageSmoothingEnabled = scale * dpr < 3
    ctx.scale(scale, scale)
    ctx.translate(-basis.width / 2, -basis.height / 2)
    if (align) ctx.transform(...transform)
    ctx.drawImage(image, 0, 0)
    ctx.restore()
  }

  function ruler() {
    const ppm = fit(primary) * zoom * primary.width / span
    const metres = unitBar(ppm), end = metres * ppm + 20
    const label = metres < 1 ? +(metres * 100).toPrecision(3) + ' cm' : +metres.toPrecision(3) + ' m'
    ctx.fillStyle = '#09121bda'
    ctx.fillRect(10, h - 48, end + 4, 38)
    ctx.font = '12px system-ui'
    ctx.fillStyle = '#fcfcfc'
    ctx.fillText(label, 20, h - 32)
    ctx.fillRect(20, h - 21, end - 20, 2)
    for (const x of [20, end]) ctx.fillRect(x, h - 26, 2, 7)
  }

  function draw() {
    dpr = window.devicePixelRatio || 1
    w = canvas.clientWidth
    h = canvas.clientHeight
    if (!w || !h) return
    const width = Math.round(w * dpr), height = Math.round(h * dpr)
    if (width !== canvas.width || height !== canvas.height) {
      canvas.width = width
      canvas.height = height
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, w, h)
    el('zoom').value = +zoom.toFixed(2) + '×'
    el('alignment').hidden = !picking
    el('align').textContent = picking ? 'Cancel' : transform ? 'Reset points' : 'Align'
    if (!primary) return
    if (picking) {
      const first = marks.length < 2, image = first ? primary : secondary
      paint(image)
      const n = marks.length % 2 + 1
      el('alignment').textContent = (first ? 'First picture' : 'Second picture') + ' · pick landmark ' + n
      for (const [i, p] of marks.slice(first ? 0 : 2).entries()) {
        const x = w / 2 + (p.x - image.width / 2) * fit(image)
        const y = h / 2 + (p.y - image.height / 2) * fit(image)
        ctx.beginPath()
        ctx.arc(x, y, 10, 0, Math.PI * 2)
        ctx.fillStyle = '#4ecdc4'
        ctx.fill()
        ctx.fillStyle = '#09121b'
        ctx.fillText(String(i + 1), x - 3, y + 3)
      }
      return
    }
    if (!secondary || !blink) paint(primary)
    if (secondary) {
      const split = el('mix').value / 100
      const wipe = el('mode').value === 'Wipe'
      ctx.save()
      if (!blink && wipe) {
        ctx.beginPath()
        ctx.rect(0, 0, w * split, h)
        ctx.clip()
      } else if (!blink) ctx.globalAlpha = split
      paint(secondary, !!transform)
      ctx.restore()
      if (wipe && !blink) {
        ctx.fillStyle = '#4ecdc4'
        ctx.fillRect(w * split - 1, 0, 2, h)
      }
    }
    if (span && !blink) ruler()
  }

  const reset = () => {
    zoom = 1
    pan = {x: 0, y: 0}
    draw()
  }
  function magnify(target, x = w / 2, y = h / 2) {
    if (!primary || picking) return
    const next = Math.min(256, Math.max(.25, target)), ratio = next / zoom
    pan.x = (x - w / 2) * (1 - ratio) + ratio * pan.x
    pan.y = (y - h / 2) * (1 - ratio) + ratio * pan.y
    zoom = next
    draw()
  }

  canvas.onwheel = e => {
    if (!primary) return
    e.preventDefault()
    magnify(zoom * Math.exp(-e.deltaY * .002), e.offsetX, e.offsetY)
  }
  canvas.onpointerdown = e => {
    if (!primary) return
    canvas.focus()
    if (picking) {
      const image = marks.length < 2 ? primary : secondary
      const x = (e.offsetX - w / 2) / fit(image) + image.width / 2
      const y = (e.offsetY - h / 2) / fit(image) + image.height / 2
      if (x < 0 || y < 0 || x >= image.width || y >= image.height) return
      marks.push({x, y})
      if (marks.length === 4) {
        picking = false
        try { transform = matchPair(marks.slice(0, 2), marks.slice(2)) }
        catch (err) { report(err.message, true) }
      }
      draw()
      return
    }
    canvas.setPointerCapture(e.pointerId)
    drag = {x: e.clientX - pan.x, y: e.clientY - pan.y}
  }
  canvas.onpointermove = e => {
    if (!drag) return
    pan = {x: e.clientX - drag.x, y: e.clientY - drag.y}
    draw()
  }
  canvas.onlostpointercapture = () => { drag = null }
  el('fit').onclick = reset
  el('native').onclick = () => { if (primary) magnify(1 / (dpr * fit(primary))) }
  el('minus').onclick = () => magnify(zoom / 1.4)
  el('plus').onclick = () => magnify(zoom * 1.4)
  el('mix').oninput = draw
  el('mode').onchange = draw
  el('align').onclick = () => {
    if (!secondary) return
    picking = !picking && !transform
    transform = null
    marks = []
    reset()
  }

  const flash = on => {
    if (!secondary || picking) return
    blink = on
    draw()
  }
  el('blink').onpointerdown = e => {
    e.currentTarget.setPointerCapture(e.pointerId)
    flash(true)
  }
  el('blink').onlostpointercapture = () => flash(false)
  el('blink').onkeydown = e => { if (e.key === ' ') flash(true) }
  el('blink').onkeyup = () => flash(false)
  canvas.onkeydown = e => {
    if (e.key === 'Tab' && !e.shiftKey && secondary && !picking) {
      e.preventDefault()
      flash(true)
    }
    if (e.key === 'Escape') {
      picking = false
      flash(false)
      el('comparison').focus()
    }
  }
  canvas.onkeyup = canvas.onblur = () => flash(false)
  new ResizeObserver(draw).observe(el('viewport'))

  return {
    setSpan(value) { span = value; draw() },
    async show(url, other, width) {
      const version = ++generation
      picking = blink = false
      marks = []
      transform = null
      span = width
      primary = secondary = null
      reset()
      const images = await Promise.all([load(url), load(other)])
      if (generation !== version) return
      primary = images[0]
      secondary = images[1]
      draw()
    }
  }
}
