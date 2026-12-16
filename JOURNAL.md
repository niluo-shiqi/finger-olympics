# Finger Olympics journal

Short entries: what I tried, why, what I predicted, what happened, what it looked like. Predictions are written *before* the run.

## 2026-12-15

### 0. Cutting the hand loose
- **Read** the skateboard project first (nothing changed there). Borrowed from it: the GPU simulator setup, the PPO trainer, and its lessons about fear (if failing costs more than trying pays, it won't try).
- **Built:** `hand.py`. The same LEAP hand, but the wrist is gone: a free-floating 750 g body under full gravity with 16 motors. Its skateboarding version floated on a strong invisible arm; this one has to hold itself up.
- **Motors follow the real servo:** 0.95 N·m at standstill, fading to nothing at 8.5 rad/s. I expect that fade to be what limits jumping.
- **Happened:** first stance fell flat on its side (thumb too far off-centre). Solved for thumb angles that put the thumb behind the middle of the palm. Now it stands still on four fingertips.
- **Looked like:** Thing from the Addams Family.

### 1. High diving, first try (`dive1`)
- **Setup:** 1.5 m platform (to a hand, about what 10 m is to a person). The hand is told one of 8 dives: facing forward or backward, spinning forward or backward, one turn or two. Entry should be fingers first, straight, not spinning.
- **Predict:** the single-turn dives work (>70%). The double ones mostly fail, because 0.65 s of falling isn't enough time. "Reverse" (jump forward, spin back at the platform) is the hardest. First cheat: rolling off the edge like a dropped sandwich instead of jumping.

### 2. Surprise event: the 3 m hurdles (`hurdles1`)
- **Why:** same body, completely different skill, and nobody knows how a hand should run.
- **Setup:** five hinged hurdles, 5 cm tall (a third of its standing height). Knocking one over is legal but costs points. It's paid for forward speed up to 1 m/s.
- **Predict:** it finishes >80% of races within 10 minutes, around 5 s. Ugly gallop, thumb dragging behind. It'll decide that knocking hurdles down is worth the fine.

### 3. Surprise event: trampoline (`tramp1`)
- **Setup:** a plate on a spring. Before each bounce the hand is told: straight jump, front or back somersault, sometimes doubles. Has to land on its fingertips.
- **Predict:** straight jumps in minutes. Single somersaults 50%+. Doubles close to 0.

### 4. Hurdles, happened (`hurdles1`)
- 96% of races finished in 4.8 s, and **all 5 hurdles flattened, every single race**. Both predictions right, especially the insulting one. Stopped early, it wasn't going to change its mind.
- **Why:** a knock cost 4 points, a race pays about 450. I fined a millionaire for parking.
- **`hurdles2`:** carries on from there. Knock = -40, clean clearance = +40.
- **Predict:** it slows down a lot, learns to lift its feet, clears 3+ of 5. The thumb, being last, knocks the most.

### 5. `hurdles2`: the bigger fine didn't work either
- Still 5 of 5 flattened after 75 more rounds. At full height it never once clears a hurdle by accident, so it never finds out that clearing pays.
- **`hurdles3`:** every world gets its own hurdle height, from a 4 mm speed bump to the full 5 cm. Fresh brain, knock -20, clear +30.
- **Predict:** clean over the low ones within 10 minutes, then the skill creeps upwards. At full height: 2 knocked on average.

### 6. Surprise event: weightlifting (`lift1`)
- **Setup:** a squat. The hand crouches under a loose barbell that sits in a little saddle on its back, stands up, and holds for 1.5 s. Every world gets a different weight, 200 g to 8 kg (the hand weighs 750 g).
- **Needed two goes at the crouch:** the first one folded the thumb so oddly that standing up threw the hand on its back, barbell and all.
- **Predict:** personal best around 4 kg, five times its own weight. A rough sum says the motors could push about 7 kg with all four fingers. Balance will give out before strength does.

### 7. Trampoline, happened (`tramp1`)
- Straight jumps 94%, but back somersaults 34%, fronts 19%, doubles 0%. And every bounce was lower than the last: 31 cm early on, 14 cm by the end. Nobody ever survived the full 8 seconds.
- **Why (I think):** my bed was too stiff. A drop from 30 cm hits with about 95 N, the fingers can push about 75 N. So the legs fold and eat the energy, instead of the bed giving it back.
- **`tramp2`:** a softer, deeper bed (600 N/m instead of 2000), and height pays more.
- **Predict:** 30 cm bounces, single somersaults above 80%, doubles start to appear.

### 8. `hurdles3`: it shuffles
- Even a 4 mm speed bump gets knocked over 4.8 times out of 5. Checked the hurdles first (`dev/check_hurdles.py`): left alone they never move, so it's not a bug.
- **Looked like:** grandma in slippers. The fingertips never leave the floor, it skates along. With no reason to lift a foot, why would you?
- **`hurdles4`:** moving a fingertip while it's low now costs, and close to a hurdle "low" means lower than the hurdle. This is me nudging the style, not just the goal.
- **Predict:** real steps at last. Low hurdles clean, full-size ones about 1 to 2 knocked.

### 9. Oops: the judge who disqualified everyone (`lift1`)
- **Lift, happened:** 0% at every weight, even 200 g. Looked closer (`dev/check_lift.py`): attempts were over after 0.02 s.
- **Why:** my "palm touched the ground" sensor fired for anything in the world, including the barbell on its own back. Disqualified for holding the weight. My bug, not the hand's.
- The same sensor also counted fingers touching each other, in all events. The dives trained fine in spite of it. (It made them stricter, not easier.)
- **Fixed, restarted** as `lift2` and `hurdles5` (continues `hurdles4`). Predictions unchanged.

### 10. Peeking at `hurdles5` and `tramp2`: two great fails
- **Hurdles:** it found a loophole. Sprint, do a **somersault over the hurdle**, crash on its back, collect the +30 for clearing it, start again. Falling only cost 8. Saved as the "swan dive" fail.
- **Trampoline:** looks much better than its numbers. Seven clean front somersaults in a row in one go... while drifting sideways, until it flips right off the edge into the dark. Saved too.
- **Fix:** falling now costs 80 (hurdles) and 30 (trampoline), and being off-centre on the bed costs more. `hurdles6`, `tramp3`, both carrying on from where they were.
- **Predict:** hurdles: first honest finishes over low hurdles. Trampoline: routines that last the full 8 s more than half the time.

### 11. High diving, happened (`dive1`)
- **Way better than predicted.** 7 of the 8 dives land 95-99% of the time after 28 minutes, including both double-turn ones I said there'd be no time for. Only "reverse 1 3/4" is at 0%.
- **Where I was wrong:** it doesn't need a big jump. It tips off the edge, pushes at the last moment, and the push becomes spin. It jumps less than 1 cm up.
- **Right about:** reverse dives came last.
- **Looked like:** real diving: tuck, spin, open up, in. But the entries have bent fingers, like it's reaching for a doorknob.
- **`dive2`:** continues it. Pays more for straight fingers and a higher jump, triple practice for reverse 1 3/4.
- **Predict:** straighter entries, yes. Reverse 1 3/4: 50/50.

### 12. `lift2`: the hand that refused to win
- **Happened:** reward climbing nicely, average height 152 mm (the goal!), and success exactly 0% at every weight.
- **Why:** a finished lift ended the attempt, and with it the 3.5 points per step for standing tall. So it stands up, holds, and **dips just before the 1.5 seconds are over**. Every time. A hand with a pension plan.
- **`lift3`:** finishing now pays out all the steps it would have collected, plus a bonus.
- **Predict:** light weights solved within minutes, since it can already do it. Personal best still around 4 kg.

### 13. `lift3`: much stronger than I thought
- **Happened:** 0% -> 97-99% at every weight up to 8 kg, in 5 minutes. I said 4 kg. Badly wrong.
- **Why, probably:** I worked out strength with bent fingers. Standing nearly straight, the weight goes down through the "bones" and the motors hardly have to work, like a weightlifter locking their knees.
- **Reality check:** the simulated joints never break. A real LEAP hand would strip its gears long before this.
- **`lift4`:** weights up to 25 kg.
- **Predict:** gives out around 12 kg. That's where getting out of the crouch needs more than the motors have.

### 14. `tramp3`: my bookkeeping made the hand owe somersaults
- **Happened:** back somersaults 50%, front 18%, full-length routines 34%. Predicted over half. No.
- **Why:** if it took a small warm-up bounce before a somersault, my counter still took off a full turn at landing. From then on it was one somersault in debt and could never land "correctly" again. Real trampolinists take warm-up bounces, so that was dumb.
- **`tramp4`:** after each touchdown only the actual lean is remembered. Height pays a bit more.
- **Predict:** it starts using warm-up bounces. Singles over 80%, doubles around 20%.

### 15. `dive2`, happened: all eight dives
- 99%+ on seven dives, and **reverse 1 3/4 went from 0 to 92%**. My 50/50 coin landed heads. Entries are now about 5 degrees from vertical (20 before).
- Stopped early at 20 minutes. It's good. Time to film.

### 16. `tramp4`: the bookkeeping fix worked
- Single somersaults 82-85% (from 18-50%), as predicted. Doubles 1%, not the 20% I hoped for. Only 42% of routines last the full 8 s.
- **Looked at the height:** 9 cm. It does the laziest somersault that still counts.
- **`tramp5`:** height pays four times more.
- **Predict:** 20 cm bounces. Higher means more time to fix a landing, so routines should last longer too, and doubles finally appear.

### 17. `tramp5`: no doubles for you
- Bounces went from 9 to 13 cm, not the 20 I predicted. Full 8 s routines 59% (from 42%). Doubles: still 0.5%.
- **Why:** a double needs around half a metre of height. These fingers can't pump that much into the bed between landings.
- **`tramp6`:** doubles are off the menu. All practice goes to single somersaults, linked together.
- **Predict:** 85%+ of routines last 8 s.

### 18. Judges and cameras
- **Judges** (`judges.py`, LangGraph): three characters score separately from video stills plus measured facts, plain code does the maths, and if they're 2+ points apart they get one round of arguing.
- First real verdict, forward 2 1/4: three 9s, 27.0 points. Coach Knuckles on the 3 mm jump: "I've seen dumbbells leap higher! Finger squats tomorrow!" Fair.
- **Fake water, v1:** too thick, the hand stopped dead at the surface. Thinned it: now it plunges 34 cm and floats back up.

### 19. `lift4`: personal best
- **Measured** (2048 fresh attempts): 100% up to 19 kg, 96% at 19-20, 72% at 20-21, 19% at 21-22, nothing above. So **about 20 kg, 27 times its own weight**. I predicted 12.
- **Suspicious, so I checked** (`dev/how_strong.py`): no motor ever goes over its limit. It wedges its fingers into straight pillars and the weight goes through the "bones". Locked knees. A real LEAP hand would snap: the simulated joints can't.
- **Looked like:** it tucks its middle finger behind, for balance or for style, and stands on the other three.

### 20. `tramp6`, happened
- 88% of routines last the full 8 s (predicted 85%), singles 92-94%, bounces 16 cm. On a scripted 8-move routine with 5 somersaults: 88% finish it (256 tries).

### 21. `hurdles6`, happened: it jumps!
- It learned the low hurdles first, then worked its way up, which is what the mixed heights were for.
- **Measured** (64 fresh attempts on full 5 cm hurdles, after choosing this checkpoint on other attempts): finished 100%, time 4.19 s, hurdles knocked 0.08 of 5 (clean: 92%).
- **The embarrassing bit:** the old bulldozer, which flattens all five, is still about 0.2 s faster. Jumping is slower than not caring.
- **Race film:** champion vs bulldozer vs swan diver. Each lane was simulated on its own, then put side by side.

### 22. `tramp6`, final
- Bounces 22 cm, more than twice `tramp4`. Somersaults land about 94% of the time each. Stopped early, it had levelled off.
- **Measured** (256 fresh tries at the 8-move routine with 5 somersaults): finished the whole routine: 95.7%; moves landed on average 19.4; still on after 12 s: 94.9%

### 23. Show time
- **Filmed** in Blender, cut with captions, scoreboards and synthetic sound. One ghostly see-through frame at every camera cut (motion blur smearing across the edit), so I drop those frames.
- **Diving total:** 176.55 points over eight dives. Best: inward 2 1/4, 29.7. Weightlifting 25.5, hurdles 17.67, trampoline 17.33. The difficulty numbers are mine, so don't compare events.
- **The judges argued once**, over an early belly-flop (2.5 to 4.5). Nobody budged. Phalange: "difficulty is rewarded when completed, not when announced."
- **Funniest fail:** the trampoline hand that landed 11 somersaults in a row and fell on the 12th.
- **Not checked:** how the sound actually sounds. I can measure it but not hear it.
- **Next time:** doubles on a bouncier bed, and a real jump off the diving platform. 3 mm is embarrassing.
