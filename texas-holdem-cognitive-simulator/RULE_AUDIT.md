# Texas Hold'em Rule Audit

The pasted Chinese rules are authoritative for the mechanics of each individual
hand. The project-specific continuous-session layer remains separate: 300
successive game stages, personality-dependent rebuys, and the late-session
target number of remaining players are experimental design choices rather than
standard Hold'em rules.

## Implemented from the pasted rules

- One standard 52-card deck with no jokers, reshuffled for every hand.
- Two private cards are dealt one card at a time, clockwise, starting left of
  the button.
- Small blind and big blind rotate with the button among players who still
  have chips.
- Preflop starts left of the big blind; postflop starts left of the button.
- One burn card is removed before the flop, turn, and river.
- The flop, turn, and river are dealt as 3, 1, and 1 community cards.
- A preflop raise is at least two big blinds; an unopened postflop bet is at
  least one big blind.
- Later full raises must add at least the previous full-raise increment.
- A short all-in below the minimum full raise does not reopen raising for
  players who have already acted in that street.
- Uncalled excess bets are returned to the bettor.
- Side pots are resolved by contribution levels and folded players cannot win.
- Tied pots are split; an odd chip is awarded clockwise from the button.
- Heads-up blind/action order follows the standard special case because the
  button posts the small blind preflop and acts first preflop.

## Deliberately retained project rules

- Eight personality agents are still the decision makers.
- The outer experiment still uses continuous 300-game sessions, buy-ins and
  rebuys, and the existing session stopping targets.
- The personality memory, Q-learning/deep-RL controller, and output CSV schema
  remain in place so old analyses can be compared with new runs.

Old output files are not rewritten automatically. New runs should be saved to
a new output directory or copied aside before comparison.
