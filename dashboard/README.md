# dashboard

The Democracy console, a single-page app to connect cameras, manage
integrations, wire up automations, and watch the live event feed and workflow
activity.

Vite + React + TypeScript, no UI-library dependencies (hand-rolled CSS design
system in `src/index.css`).

## Run

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # typecheck + production build to dist/
```

## How it talks to the backend

Set `VITE_AUTOMATION_URL` (see `.env.example`) to the `automation/` service.
Sign in with the services' `API_TOKEN`. It is typed at run time and kept in
`sessionStorage`; never put it in a `VITE_` variable, which ends up in the build.
When reachable, the dashboard polls `GET {url}/events` for live events. When a
service is unavailable, the UI reports it as offline and does not synthesize
events, cameras, workflows, connections, or successful mutations. UI cache is
kept in `localStorage`; **Clear local cache** removes it.

For browser cameras, the live tracker lazily loads MediaPipe Tasks Vision and
sends normalized hand boxes alongside each frame. Initialization never blocks
the server tracker, and the server pose model remains the fallback. Override
the pinned asset URLs in `.env` when the deployment must self-host them.

## Pages

- **Overview**: stat tiles, video analysis, workflow activity, and live events.
- **Cameras**: connect a webcam / RTSP / HLS / clip, pick a zone and which
  event types to detect; pause/resume/remove.
- **Integrations**: link supported Composio destinations and inspect backend
  execution readiness.
- **Automations**: rules mapping an event type (+ zone + confidence
  threshold) to a set of integration actions.
- **Event log**: full, filterable event history.

## Structure

```
src/
  App.tsx            # shell + view switching
  store.ts           # state, localStorage, and live backend polling
  types.ts           # mirrors shared/event_schema.json + config entities
  constants.ts       # event-type / category / source metadata
  integrations.ts    # supported integration capability definitions
  components/         # Sidebar, Modal, icons
  pages/             # Overview, Cameras, Integrations, Automations, Events
```

`Go live` in the top bar starts the event stream.
