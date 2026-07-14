import {
  ArrowRight,
  Box,
  BrainCircuit,
  Camera,
  Check,
  ChevronRight,
  CircleDot,
  Eye,
  ScanLine,
  ShieldCheck,
  Workflow,
} from 'lucide-react'

export function Landing({ onOpen }: { onOpen: () => void }) {
  return (
    <div className="marketing-shell">
      <nav className="marketing-nav" aria-label="Main navigation">
        <a href="#top" className="brand-lockup" aria-label="Democracy home">
          <span className="brand-mark"><ScanLine aria-hidden="true" /></span>
          <span>Democracy</span>
        </a>
        <div className="marketing-nav-links">
          <a href="#system">System</a>
          <a href="#principles">Principles</a>
          <a href="#architecture">Architecture</a>
        </div>
        <div className="marketing-nav-actions">
          <button className="nav-sign-in" onClick={onOpen}>Sign in</button>
          <button className="signal-button signal-button-small" onClick={onOpen}>
            Open console <ArrowRight aria-hidden="true" />
          </button>
        </div>
      </nav>

      <main id="top">
        <section className="hero-section">
          <div className="hero-copy">
            <div className="signal-kicker">
              <span className="signal-pulse" /> Accountable computer vision
            </div>
            <h1>See what changed.<br /><em>Know why it matters.</em></h1>
            <p className="hero-lede">
              Democracy turns live video into clear, reviewable events—then connects
              those events to the workflows your team already trusts.
            </p>
            <div className="hero-actions">
              <button className="signal-button" onClick={onOpen}>
                Enter the workspace <ArrowRight aria-hidden="true" />
              </button>
              <a className="text-link" href="#system">
                Explore the system <ChevronRight aria-hidden="true" />
              </a>
            </div>
            <div className="trust-line" aria-label="System capabilities">
              <span><Check /> Local object grounding</span>
              <span><Check /> Traceable events</span>
              <span><Check /> Human control</span>
            </div>
          </div>

          <div className="aperture-wrap" aria-label="Illustrative detection interface preview">
            <div className="aperture-meta">
              <span>Interface preview</span>
              <span className="aperture-live"><i /> Analysis active</span>
            </div>
            <div className="evidence-aperture">
              <div className="aperture-grid" />
              <div className="camera-noise" />
              <div className="aperture-coordinate aperture-coordinate-top">CAM 01 / ENTRY</div>
              <div className="aperture-coordinate aperture-coordinate-bottom">21:04:18.294</div>
              <div className="subject-silhouette">
                <span className="subject-head" />
                <span className="subject-body" />
              </div>
              <div className="detection-box detection-person">
                <span className="detection-label">PERSON <b>98</b></span>
              </div>
              <div className="detection-box detection-hand">
                <span className="detection-label">HAND · MOVING</span>
              </div>
              <div className="motion-path" />
              <div className="focus-reticle"><CircleDot /></div>
            </div>
            <div className="aperture-readout">
              <span><i className="readout-dot blue" /> Objects grounded locally</span>
              <span><i className="readout-dot white" /> Semantic review ready</span>
              <small>Illustrative interface</small>
            </div>
          </div>
        </section>

        <section className="system-section" id="system">
          <div className="section-heading">
            <span className="section-index">SYSTEM / 01</span>
            <h2>From pixels to proof.</h2>
            <p>One continuous chain of evidence, from the camera frame to the action taken.</p>
          </div>
          <div className="system-flow">
            <article>
              <div className="flow-icon"><Camera /></div>
              <span className="flow-step">Observe</span>
              <h3>Live sources, not static demos.</h3>
              <p>Connect a local camera, stream, or recording and inspect every visible detection.</p>
            </article>
            <div className="flow-connector"><ArrowRight /></div>
            <article>
              <div className="flow-icon"><Eye /></div>
              <span className="flow-step">Understand</span>
              <h3>Track the object and the change.</h3>
              <p>Ground people, hands, and objects with stable boxes, motion trails, and confidence.</p>
            </article>
            <div className="flow-connector"><ArrowRight /></div>
            <article>
              <div className="flow-icon"><Workflow /></div>
              <span className="flow-step">Act</span>
              <h3>Route verified events.</h3>
              <p>Trigger workflows only when the model’s output clears the rules you define.</p>
            </article>
          </div>
        </section>

        <section className="principles-section" id="principles">
          <div className="principles-statement">
            <span className="section-index">PRINCIPLES / 02</span>
            <h2>Intelligence should be visible,<br />contestable, and under your control.</h2>
          </div>
          <div className="principle-grid">
            <article><ShieldCheck /><h3>Fail closed</h3><p>No quiet fallbacks that pretend an integration or model succeeded.</p></article>
            <article><Box /><h3>Ground every claim</h3><p>Semantic analysis stays tied to the object and frame that produced it.</p></article>
            <article><BrainCircuit /><h3>Separate signal from noise</h3><p>Stable tracking and incident gates keep one action from becoming twenty alerts.</p></article>
          </div>
        </section>

        <section className="architecture-section" id="architecture">
          <div className="architecture-copy">
            <span className="section-index">ARCHITECTURE / 03</span>
            <h2>Built as a system,<br />not a black box.</h2>
            <p>Perception, event storage, and automation remain separate and inspectable. Replace one layer without surrendering the rest.</p>
            <button className="signal-button signal-button-light" onClick={onOpen}>
              Open Democracy <ArrowRight />
            </button>
          </div>
          <div className="architecture-map" aria-label="System architecture diagram">
            <div className="map-node map-camera"><Camera /><span>Sources</span><small>Camera · RTSP · File</small></div>
            <div className="map-line map-line-one" />
            <div className="map-node map-vision"><ScanLine /><span>Perception</span><small>Detect · Ground · Track</small></div>
            <div className="map-line map-line-two" />
            <div className="map-node map-event"><CircleDot /><span>Event core</span><small>Normalize · Store · Audit</small></div>
            <div className="map-line map-line-three" />
            <div className="map-node map-workflow"><Workflow /><span>Workflows</span><small>Route · Execute · Verify</small></div>
          </div>
        </section>
      </main>

      <footer className="marketing-footer">
        <div className="brand-lockup"><span className="brand-mark"><ScanLine /></span><span>Democracy</span></div>
        <p>Vision infrastructure with an audit trail.</p>
        <button onClick={onOpen}>Sign in <ArrowRight /></button>
      </footer>
    </div>
  )
}
