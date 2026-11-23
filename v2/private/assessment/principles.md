# Assessment principles (PRIVATE)

<!-- MACROTOOL-PLACEHOLDER: seed list built from the existing agent prompt; replace with the founder's principles (required_inputs.md item 2), then delete this line -->

**SEED VERSION — to be replaced by the founder's list (`v2/docs/required_inputs.md`, item 2).** Everything below comes from guidance already in the current agent prompt or from the engine's documented behaviour, not from new judgment. It gives `assess_trade` something to reason from until the casebook arrives.

1. **Where does the cheapness come from?** A low or negative premium usually means options were sold. Name which, and on which side, and what happens beyond them.
2. **Overshoot.** For ratio structures, check what happens if spot goes well past the target: where the gain peaks, where it falls away, and whether losses become open-ended.
3. **Path vs expiry.** Compare interim scenarios (2 weeks, 25% and 50% of the tenor) with expiry. A structure that wins at expiry but loses on the way may not survive a stop or a mark-to-market review.
4. **The forward is not a forecast.** In high-carry pairs part of the move is already in the forward. A target between spot and the forward means the option side is decided by the forward, not by the PM's direction against spot.
5. **Carry alignment.** State whether the view runs with or against carry and what that does to holding cost. Use the engine's alignment; never infer it.
6. **Sizing is not protection.** A fixed-loss budget sizes the trade to a modelled loss at a stop; it is not a guaranteed maximum loss. A capped notional means the budget was not reached.
7. **Tails the PM excluded.** If the PM ruled out open-ended risk on a side, flag any structure that carries it, even if it ranks first.
8. **Kelly only on stated odds.** If Kelly was requested without a stated distribution, the trade is sized to a fixed loss; say so.
9. **Disagreeing with the ranking.** The ranking is scenario-weighted P&L. Disagree only with a specific reason the ranking does not capture (path, tail, management style, liquidity or event risk the PM mentioned) and name the alternative.
