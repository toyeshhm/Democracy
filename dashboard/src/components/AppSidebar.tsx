import {
  Sidebar,
  SidebarContent,
  SidebarGroup,
  SidebarGroupContent,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  useSidebar,
} from '@/components/ui/sidebar'
import {
  LayoutGrid,
  Camera,
  Plug,
  Zap,
  Activity,
  List,
  FlaskConical,
  Sparkles,
} from 'lucide-react'

export type View =
  | 'overview'
  | 'assistant'
  | 'cameras'
  | 'integrations'
  | 'automations'
  | 'runs'
  | 'events'
  | 'testing'

interface Props {
  view: View
  onChange: (v: View) => void
  counts: { cameras: number; integrations: number; automations: number }
}

const NAV: {
  id: View
  label: string
  icon: React.ComponentType<{ className?: string }>
}[] = [
  { id: 'overview', label: 'Overview', icon: LayoutGrid },
  { id: 'assistant', label: 'AI Builder', icon: Sparkles },
  { id: 'cameras', label: 'Cameras', icon: Camera },
  { id: 'integrations', label: 'Integrations', icon: Plug },
  { id: 'automations', label: 'Workflows', icon: Zap },
  { id: 'runs', label: 'Runs', icon: Activity },
  { id: 'events', label: 'Event log', icon: List },
  { id: 'testing', label: 'Testing', icon: FlaskConical },
]

export function AppSidebar({ view, onChange, counts }: Props) {
  const { setOpenMobile } = useSidebar()
  const countFor = (id: View) =>
    id === 'cameras'
      ? counts.cameras
      : id === 'integrations'
        ? counts.integrations
        : id === 'automations'
          ? counts.automations
          : undefined

  return (
    <Sidebar>
      <SidebarHeader>
        <div className="flex items-center gap-2.5 px-2 py-2">
          <div className="leading-tight">
            <div className="font-display text-xl font-bold tracking-tight">Democracy</div>
            <div className="text-sm text-sidebar-foreground/75">Console</div>
          </div>
        </div>
      </SidebarHeader>

      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupContent>
            <SidebarMenu>
              {NAV.map((n) => {
                const c = countFor(n.id)
                const Icon = n.icon
                return (
                  <SidebarMenuItem key={n.id}>
                    <SidebarMenuButton
                      isActive={view === n.id}
                      onClick={() => {
                        onChange(n.id)
                        setOpenMobile(false)
                      }}
                      tooltip={n.label}
                    >
                      <Icon />
                      <span>{n.label}</span>
                    </SidebarMenuButton>
                    {c !== undefined && <SidebarMenuBadge>{c}</SidebarMenuBadge>}
                  </SidebarMenuItem>
                )
              })}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>
    </Sidebar>
  )
}
