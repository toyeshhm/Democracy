// The result of checking each recorded event against its clip, after the run. Kept apart
// from recording.json, which stays exactly as the run wrote it.
// A new recording has new event ids, so its events have to be checked again.
export const REVIEW: Record<string, { wrong: boolean; note: string }> = {
  d8cfdb812e024929a26e14425d785856: {
    wrong: true,
    note: 'Wrong. The cooler door is still shut here. It took one off the stock count anyway.',
  },
  '0f094274ee4a425b95e789374846f51f': {
    wrong: false,
    note: 'Matches the clip: the shopper opens the door, reaches in and shuts it.',
  },
}
