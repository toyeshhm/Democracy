// The landing film: 150 rendered frames of a model shop. 0-29 play once on load,
// 30-149 follow the scroll bar. Frame numbers match the Blender script.
const FIRST = 30
const LAST = 149
// With reduced motion the camera does not fly: one still for each thing said.
const STILLS = [FIRST, 75, 97, 114, 131, LAST]
const FEED_FIRST = 74
const FEED_LAST = 148

type Point = [number, number]
type Mark = 'spill' | 'phone'
type Marks = Record<Mark, Point>

const clamp = (n: number) => Math.min(1, Math.max(0, n))
const pad = (n: number) => String(n).padStart(3, '0')

function nearest(list: Array<HTMLImageElement | undefined>, i: number): HTMLImageElement | undefined {
  for (let d = 0; d <= LAST; d += 1) {
    const found = list[i - d] ?? list[i + d]
    if (found) return found
  }
  return undefined
}

function find<T extends Element>(root: Element, selector: string): T {
  const el = root.querySelector<T>(selector)
  if (!el) throw new Error(`film: ${selector} is missing`)
  return el
}

/** Plays the film inside `film` and returns the function that stops it. */
export function playFilm(film: HTMLElement): () => void {
  const stage = find<HTMLElement>(film, '.film-stage')
  const canvas = find<HTMLCanvasElement>(film, '.film-canvas')
  const hero = find<HTMLElement>(film, '.film-hero')
  const feed = find<HTMLElement>(film, '.feed')
  const feedCanvas = find<HTMLCanvasElement>(feed, 'canvas')
  const g = canvas.getContext('2d')
  const feedContext = feedCanvas.getContext('2d')
  if (!g || !feedContext) return () => undefined

  const timed = [...film.querySelectorAll<HTMLElement>('[data-from]')].map((el) => ({
    el,
    from: Number(el.dataset.from),
    to: Number(el.dataset.to),
  }))
  const pins = [...film.querySelectorAll<HTMLElement>('[data-at]')].map((el) => ({
    el,
    at: el.dataset.at as Mark,
  }))
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  const heldParam = new URLSearchParams(window.location.search).get('frame')
  const held = heldParam === null ? null : Number(heldParam)
  const tall = window.innerWidth / window.innerHeight < 0.8
  const set = tall ? 'tall' : 'wide'
  const pics: Array<HTMLImageElement | undefined> = []
  const feeds: Array<HTMLImageElement | undefined> = []
  const listeners = new AbortController()
  let marks: Marks[] = []
  let now = calm ? FIRST : 0
  let pan = 0
  let panGoal = 0
  let last = 0
  let queued = 0
  let ready = false
  let intro = !calm && held === null

  const queue = () => {
    if (!queued && !listeners.signal.aborted) queued = requestAnimationFrame(tick)
  }
  const load = (list: Array<HTMLImageElement | undefined>, src: string, i: number) =>
    new Promise<void>((done) => {
      const image = new Image()
      image.onload = () => {
        list[i] = image
        done()
        queue()
      }
      // A missing frame is covered by its nearest neighbour.
      image.onerror = () => done()
      image.src = src
    })
  const progress = () =>
    clamp(-film.getBoundingClientRect().top / (film.offsetHeight - window.innerHeight))

  function tick(time: number) {
    queued = 0
    const dt = Math.min(0.05, (time - last) / 1000 || 0.016)
    last = time
    const scrolled = FIRST + progress() * (LAST - FIRST)
    const still = STILLS.reduce((a, b) => (Math.abs(b - scrolled) < Math.abs(a - scrolled) ? b : a))
    const goal = held ?? (calm ? still : scrolled)
    if (intro && progress() > 0.01) intro = false
    if (held !== null || calm) now = goal
    else if (intro) {
      if (ready) now += dt * 23
      if (now >= FIRST) {
        now = FIRST
        intro = false
      }
    } else now = goal + (now - goal) * Math.exp(-9 * dt)
    if (Math.abs(goal - now) < 0.02) now = goal
    pan = panGoal + (pan - panGoal) * Math.exp(-6 * dt)
    if (Math.abs(pan - panGoal) < 0.002) pan = panGoal
    draw()
    if ((intro && ready) || (!intro && now !== goal) || pan !== panGoal) queue()
  }

  function draw() {
    const image = nearest(pics, Math.round(now))
    if (!image || !g || !feedContext) return
    const ratio = Math.min(window.devicePixelRatio, 2)
    const w = stage.clientWidth
    const h = stage.clientHeight
    if (canvas.width !== Math.round(w * ratio)) canvas.width = Math.round(w * ratio)
    if (canvas.height !== Math.round(h * ratio)) canvas.height = Math.round(h * ratio)
    const scale = Math.max(w / image.naturalWidth, h / image.naturalHeight) * 1.03
    const iw = image.naturalWidth * scale
    const ih = image.naturalHeight * scale
    const x = (w - iw) / 2 - pan * w * 0.014
    const y = (h - ih) / 2
    g.setTransform(ratio, 0, 0, ratio, 0, 0)
    g.drawImage(image, x, y, iw, ih)

    // The opening words leave as the camera goes in.
    const out = clamp((now - 40) / 12)
    hero.style.opacity = String(1 - out)
    hero.style.transform = `translateY(${-60 * out}px)`
    hero.style.visibility = out === 1 ? 'hidden' : 'visible'
    for (const { el, from, to } of timed) el.classList.toggle('on', now >= from && now <= to)
    feed.classList.toggle('seen', now >= 89)

    const a = marks[Math.floor(now)]
    const b = marks[Math.min(LAST, Math.ceil(now))]
    for (const { el } of pins) el.hidden = !a
    if (a && b) {
      for (const { el, at } of pins) {
        const left = x + (a[at][0] + (b[at][0] - a[at][0]) * (now % 1)) * iw
        const top = y + (a[at][1] + (b[at][1] - a[at][1]) * (now % 1)) * ih
        el.style.setProperty('--x', `${Math.min(w - el.offsetWidth - 12, left - 18)}px`)
        el.style.setProperty('--y', `${top - el.offsetHeight - (at === 'spill' ? 46 : 20)}px`)
      }
    }
    if (now > 78) {
      const shot = nearest(feeds, Math.round((Math.min(FEED_LAST, now) - FEED_FIRST) / 2))
      if (shot) feedContext.drawImage(shot, 0, 0)
    }
  }

  async function start() {
    await load(pics, `/film/${set}/${pad(FIRST)}.webp`, FIRST)
    if (intro) {
      await Promise.race([
        Promise.all(Array.from({ length: FIRST }, (_, i) => load(pics, `/film/${set}/${pad(i)}.webp`, i))),
        new Promise((done) => setTimeout(done, 3000)),
      ])
      if (pics.filter(Boolean).length < 25) intro = false
    }
    ready = true
    queue()
    try {
      marks = (await (await fetch(`/film/${set}.json`)).json()) as Marks[]
    } catch (error) {
      // Only the pins need this file, so the film goes on without them.
      console.error('The film pins did not load', error)
    }
    queue()
    // Coarse to fine, so an early scroll always has a close frame to show.
    for (const step of [8, 4, 2, 1]) {
      if (listeners.signal.aborted) return
      const wanted = Array.from({ length: LAST - FIRST + 1 }, (_, i) => i + FIRST).filter(
        (i) => i % step === 0 && !pics[i],
      )
      await Promise.all(wanted.map((i) => load(pics, `/film/${set}/${pad(i)}.webp`, i)))
      if (step === 8) {
        await Promise.all(
          Array.from({ length: (FEED_LAST - FEED_FIRST) / 2 + 1 }, (_, i) =>
            load(feeds, `/film/feed/${pad(FEED_FIRST + i * 2)}.webp`, i),
          ),
        )
      }
    }
    film.dataset.ready = '1'
  }

  const { signal } = listeners
  window.addEventListener('scroll', queue, { passive: true, signal })
  window.addEventListener('resize', queue, { signal })
  if (!calm && window.matchMedia('(hover: hover)').matches) {
    window.addEventListener(
      'pointermove',
      (event) => {
        panGoal = event.clientX / window.innerWidth - 0.5
        queue()
      },
      { signal },
    )
  }
  start().catch((error: unknown) => console.error('The landing film did not load', error))

  return () => {
    listeners.abort()
    cancelAnimationFrame(queued)
  }
}
