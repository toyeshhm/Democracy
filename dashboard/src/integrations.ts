import type { Integration } from './types'

// Product capabilities, not connection state. Live status is supplied by the
// automation service and overlaid by the Integrations page.
export const integrationCatalog: Integration[] = [
  {
    id: 'gdrive',
    name: 'Google Drive',
    category: 'storage',
    status: 'disconnected',
    description: 'File snapshots and reports to Drive through Composio.',
    authType: 'oauth',
  },
  {
    id: 'gsheets',
    name: 'Google Sheets',
    category: 'storage',
    status: 'disconnected',
    description: 'Append event rows to a tracking sheet through Composio.',
    authType: 'oauth',
  },
  {
    id: 'slack',
    name: 'Slack',
    category: 'messaging',
    status: 'disconnected',
    description: 'Send workflow alerts to linked Slack destinations through Composio.',
    authType: 'oauth',
  },
]
