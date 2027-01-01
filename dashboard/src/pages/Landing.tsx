import { useEffect, useRef } from 'react'
import { playFilm } from '../landing/film'
import '../landing/landing.css'

const SOURCE = 'https://github.com/toyeshhm/Democracy'

const SEEN = [
  { name: 'spill', where: 'aisle_4' },
  { name: 'blocked_exit', where: 'loading_dock' },
  { name: 'missing_ppe', where: 'warehouse' },
  { name: 'overcrowding', where: 'lobby' },
  { name: 'empty_shelf', where: 'produce' },
]

const STEPS = [
  { name: 'Slack', does: 'Post a message to a channel.' },
  { name: 'Google Sheets', does: 'Add a row.' },
  { name: 'Inventory', does: 'Change a stock count.' },
  { name: 'MCP', does: 'Call any tool on a server you connect.' },
  { name: 'Condition', does: 'Stop here unless something is true.' },
]

const RECEIPT = [
  { time: '14:02:11', what: 'spill, aisle_4', result: '0.95' },
  { time: '14:02:12', what: 'Inventory: jam −1', result: 'DONE' },
  { time: '14:02:13', what: 'Sheets: add row', result: 'DONE' },
  { time: '14:02:14', what: 'Slack: #floor', result: 'FAILED' },
]

export function Landing({ onOpen }: { onOpen: () => void }) {
  const film = useRef<HTMLElement>(null)
  useEffect(() => (film.current ? playFilm(film.current) : undefined), [])

  return (
    <div className="landing" id="top">
      <a className="landing-skip" href="#sees">Skip the film</a>
      <section className="film" ref={film} aria-label="What Democracy does, shown on a model shop">
        <div className="film-stage">
          <canvas className="film-canvas" aria-hidden="true" />
          <header className="film-nav">
            <a className="film-name" href="#top">Democracy</a>
            <nav aria-label="Main">
              <a href="#sees">How it works</a>
              <a href={SOURCE}>Source</a>
              <button type="button" onClick={onOpen}>Sign in</button>
            </nav>
          </header>
          <div className="film-hero">
            <h1>Give every camera a job.</h1>
            <p>Point Democracy at the cameras you already have. When one sees a problem, it runs the steps you set.</p>
            <div className="film-act">
              <a className="btn" href="/demo">Watch a recorded run</a>
              <a href="#run">Run it yourself</a>
            </div>
          </div>
          <p className="sr-only">
            The film shows one example. A jar falls in aisle 4 and nobody is near it. Camera 2, told to watch for
            spills, reports one. The steps you picked run: a Slack message to the floor team, then a row in the
            incident sheet. Each step lands in the run log, whether it worked or not.
          </p>
          <ol className="film-says" aria-hidden="true">
            <li data-from="62" data-to="87"><h2>A jar goes over.</h2><p>Aisle 4. Nobody is near it.</p></li>
            <li data-from="88" data-to="105"><h2>Camera 2 sees it.</h2><p>You told it to watch for spills. This one scores 0.95.</p></li>
            <li data-from="106" data-to="121"><h2>Your steps run.</h2><p>A Slack message to the floor team, then a row in the incident sheet. You picked both.</p></li>
            <li data-from="122" data-to="140"><h2>Someone is on it.</h2><p>Each step lands in the run log, whether it worked or not.</p></li>
          </ol>
          <figure className="feed" data-from="82" data-to="139">
            <canvas width="720" height="480" aria-hidden="true" />
            <svg viewBox="0 0 720 480" aria-hidden="true"><path pathLength="1" d="M3 3H717V477H3Z" /></svg>
            <b>spill 0.95</b>
            <figcaption><span>CAM 2</span><span>example run</span></figcaption>
          </figure>
          <p className="pin" data-at="spill" data-from="92" data-to="123"><b>Spill, aisle 4</b></p>
          <p className="pin" data-at="phone" data-from="110" data-to="127"><b>Floor team told</b><br />Slack and Sheets</p>
          <div className="film-end" data-from="146" data-to="200">
            <h2>Now give yours one.</h2>
            <div className="film-act">
              <a className="btn" href="/demo">Watch a recorded run</a>
              <a href="#run">Run it yourself</a>
            </div>
          </div>
        </div>
      </section>

      <main>
        <section className="sees" id="sees">
          <h2>Tell it what to watch for.</h2>
          <p>
            Name any problem in your own words and a vision model checks frames from that camera for it. Name nothing
            and the model says what it sees. An object detector then drops a finding unless it sees at least one
            thing the finding names. A person counts, and it can't tell whether the action happened, so some wrong
            findings still get through.
          </p>
          <ul className="shelf" aria-label="Examples of what you can name">
            {SEEN.map(({ name, where }) => (
              <li key={name}><b>{name}</b><span>{where}</span></li>
            ))}
          </ul>
        </section>

        <section className="steps">
          <div>
            <h2>You decide what happens next.</h2>
            <p>
              Pick the trigger: what was seen, where, how sure, and how long to wait before acting again. Then line up
              the steps. Drag them together, or describe what you want and edit the draft.
            </p>
          </div>
          <ol>
            {STEPS.map(({ name, does }) => (
              <li key={name}><h3>{name}</h3><p>{does}</p></li>
            ))}
          </ol>
        </section>

        <section className="log">
          <div className="receipt">
            <p className="receipt-head">RUN LOG<br />example, not a real run</p>
            <ul>
              {RECEIPT.map(({ time, what, result }) => (
                <li key={time} className={result === 'FAILED' ? 'failed' : undefined}>
                  <span>{time}</span><span>{what}</span><b>{result}</b>
                </li>
              ))}
            </ul>
            <p className="receipt-foot">Slack said: channel_not_found<br />2 of 3 steps done</p>
          </div>
          <div>
            <h2>When a step fails, it says so.</h2>
            <p>
              A step counts as done only after the other service confirms it. If Slack refuses the message, the run
              log shows the refusal.
            </p>
          </div>
        </section>

        <section className="where">
          <h2>Where your video goes</h2>
          <dl>
            <div><dt>Stays with you</dt><dd>The camera stream, the object detector, the event log and your workflows.</dd></div>
            <div><dt>Sent to NVIDIA</dt><dd>Sampled still frames, for the vision model. Host the model yourself and those stay with you too.</dd></div>
            <div><dt>Not a safety system</dt><dd>It can miss things and get them wrong. It does not detect falls. Keep the alarms and people you have.</dd></div>
          </dl>
        </section>

        <section className="run" id="run">
          <h2>Run it on your machine.</h2>
          <div>
            <p>You need Docker and an NVIDIA API key. Add a Composio key to automation/.env for Slack and Sheets.</p>
            <pre><code>{`git clone ${SOURCE}.git
cd Democracy
cp .env.example .env                         # set API_TOKEN
cp perception/.env.example perception/.env   # set NVIDIA_API_KEY
cp automation/.env.example automation/.env   # same key, for drafting workflows
make up`}</code></pre>
            <p>Then open localhost:5173, sign in with your token and add a camera by its RTSP address. To use a
              webcam or scan for ONVIF cameras, run the perception service outside Docker.</p>
            <div className="film-act">
              <a className="btn" href={SOURCE}>Get the source</a>
              <a href="/demo">Watch a recorded run</a>
            </div>
          </div>
        </section>
      </main>

      <footer className="landing-foot">
        <p>
          Built by <a href="https://github.com/toyeshhm">Toyeshh Medikonda</a>,{' '}
          <a href="https://github.com/MrFibonacc1">Huzaifa Rehan</a>,{' '}
          <a href="https://github.com/ethanzhoucool">Ethan Zhou</a> and{' '}
          <a href="https://github.com/michaelmzl">michaelmzl</a>.
        </p>
        <p>The shop is a model, made and rendered in Blender.</p>
      </footer>
    </div>
  )
}
