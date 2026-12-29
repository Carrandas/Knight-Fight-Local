# The knight fight, part 1 - notes

## Round 5 (28 December, early morning)

`out/preview.mp4`: 60 seconds, 960 x 412. Twenty-two of the 30 shots are rendered again (1033 of 1440 frames): 2, 5, 8 to 18, 20, 22 to 24 and 26 to 30. The other eight (1, 3, 4, 6, 7, 19, 21, 25) are the pictures of round 4. The version before it is `out/versions/v4.mp4`; this one becomes `out/versions/v5.mp4`.

### What changed
- **White's fall (23, 24)** is acted out anew. He no longer hangs in the air: legs go over, one knee folds while the other leg kicks, the free arm flails and reaches for the ground, the shield drags his other arm along. The full slow motion lasts 1.2 seconds instead of 2.2 and then runs up to normal speed before the cut, for men, horses, splinters and mud together; the next shot goes on in the same pose, height and speed. He strikes on shoulder and back, his legs slam after, he bounces and slides about a metre through the mud. The camera is nearer.
- **The last duel (30):** White moves from the first frame, changes his guard and steps in. Both swings are wound up and the blades can be seen along their whole way; after the clang the men push and the blades tremble until the end. The camera creeps nearer.
- **The first hit (13):** the lance cracks at Dark's shield and breaks backward into a few big pieces; the splinters are gone quickly. White's arm is thrown back low, so both men can be read all the time, and he stays in the picture until the end.
- **Dark's helmet (5):** a real gauntlet with fingers holds the helmet by its side, sets it down with weight, pushes it home and gives it a last tug.
- **The crowd (2)** is photographed differently: a low camera close by, half into the sun, haze, people in front out of focus, arms and hats in the air, jumping and shouting.
- **Mud on White (24, 26, 27, 29, 30):** dark, wet and thick on back, hip and legs, the same in every shot from the landing on. The ground in 27 is the same wet field as in the shots around it.
- **White gets up (27):** he pushes, his arm gives way, he sinks back, gathers himself and heaves himself up slowly.
- **Manes, horse cloth, king's beard:** manes lie over the neck and stream with the ride instead of standing up; the cloth hangs in folds from behind too; the beard has separate locks.
- **Small:** the flag behind White's helmet (29) is gone, the thrown sword (28) stays steel.
- **Sound** made again from the new movements.

### How it was checked
By nine specialists and by me, in single frames and rows of frames of every changed shot, and by program: number of swords and lances, hands on grips, sliding feet, frozen or jumping people, the aim of the lances, 318 of 322 sounds within 20 ms of their event. **Nobody has watched it as a running film and nobody has heard it: please watch and listen.**

### Not good enough yet, most important first
1. **The crowd close by (2)** cheers and has skin and wool now, but mouths are dark and some beards have hard edges.
2. **Wrists:** Dark's hand bends strongly while he sets on the helmet (5), and both men's wrists reach 35 to 39 degrees for a few frames in the last duel (30).
3. **The landing (24):** helmet and right arm turn very fast at the blow (40 to 50 degrees in one frame).
4. **White's fall (23)** still goes rather high, just above the edge of the royal box.
5. **Lances coming down (11, 20)** point up to 1.6 m beside the other man for a few frames, before they are clamped under the arm.
6. **His groping for the sword (27)** is short, and the hand is half hidden behind his forearm.
7. **Eight shots are not rendered again,** so the white horse and the king still have the old mane, cloth and beard there (1, 3, 6). The full film uses the new ones everywhere.
8. In the small preview the calm shots have no motion blur, to save time.

### For the user to decide
- **The slow motion of the fall (23)** lasts 1.2 seconds instead of 2.2 now and then speeds up toward the cut. Longer or shorter is one line: `KEYS` in `src/anim/pace.py`.
- **The horses' cloth** is ivory with a gold hem, as in the reference picture (`WOOL` in `src/build/cloth_look.py`).

### Render time
- **Preview:** 64 minutes for 1033 new frames, while the team was still using the card. The aim of 15 minutes for a whole preview is not reached.
- **Full film:** not rendered. Two test frames at 1920 x 822 with 96 samples worked: shot 2 took 12.5 s and shot 24 took 17.7 s, while other shots were rendering beside them. The estimate stays about 5 hours; it was not measured for the whole film.

## How it is made
- Blender 5.3, Cycles. Staging, cameras, cuts and timing come from the approved previz `knight-fight/v2`.
- Movement: own programs (skeletons, gait, springs), with recordings under the key poses in the fights on foot. The gallop is rebuilt after Muybridge's plate.
- Sound: every hoof, step, hit and breath comes from the events of the movement; score for the recorded orchestra. Separate files: `out/music.wav`, `out/effects.wav`, `out/score.mid`.

## Credits
- Movement recordings: The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217. BVH conversion: B. Hahne, cgspeed.com.
- Eadweard Muybridge, *Animal Locomotion*, 1887, plates 631 and 652.
- Horse with skeleton: https://blendswap.com/blend/28627 (free to use), reshaped, own gallop.
- Human Base Meshes 1.4.1, Blender Studio (CC0).
- Orchestra: VSCO 2 Community Edition (CC0).

---

# The round before (4), for comparison

## Round 4 (28 December, night)

`out/preview.mp4`: 60 seconds, 960 x 412, all 30 shots rendered again. The version before it is `out/versions/v3.mp4`; this one becomes `out/versions/v4.mp4`.

### What changed
- **The lances are really held (11, 12, 13, 20, 22, 23).** The butt is clamped under the right armpit, the fist sits behind the hand guard, the trunk leans into it. Coming down, the lance is heavy: it swings through, overshoots and is pulled in under the arm. In 12 and 22 the camera moved over the rider's right shoulder, so that you see arm, hand, lance and opponent in one picture. They still aim: in 12, 13 and 22 the line passes at most 0.4 m from the middle of the other man's shield (checked by program).
- **The fall (23, 24).** Made twice, by two people, one simulated and one acted by hand; the acted one is in the film. White is folded over the back of his saddle, his legs fly up, the horse runs out from under him, he reaches for the ground and slams onto his shoulders; hips and legs follow later, he bounces and slides half a metre.
- **The first hit (13).** The lances stay straight and burst from the tip in a cloud of thin splinters. No more poles hanging over the men.
- **Dark's face (5, 18)** is the brute of the portrait: thick black eyebrows of real strands, red scars, ruddy freckled skin, stubble, a snarl with teeth. He turns more toward us, and the camera in 5 is closer.
- **The horses' cloth** hangs free in folds, with an embroidered gold hem, and swings behind the gallop. It is ivory now, clearly different from the grey horse.
- **The crowd (2, 8, 15, 25, 28).** The people close by have clothes with real folds and weave, separate fingers and each their own way of cheering. There is a child on its father's shoulders. The camera in 2 is a little further away.
- **The horses in the calm shots (3 to 7, 14, 16 to 19)** move: they shift their weight, scrape, toss their heads, turn their ears; Dark's horse pulls and is held back. The riders answer.
- **Dark jumps down (26):** he lands open and readable, sword up behind him, head up. **White gets up (27)** heavier: he tries, sinks back, heaves. **The last blow (30)** has bigger wind-ups, and both men are jolted by it.
- **The throw (28):** the princess looks at the sword and follows it with her eyes; she takes it with two hands and heaves it up. The guard no longer hangs his head.
- **The pan in 8** starts slowly and comes to rest on the royal family.
- **Light:** lower, warmer sun with bright edges on armour and mud, softer backgrounds, more light on Dark, new trees, a worn brown fence. The thrown sword is steel instead of pure white.
- **Sound,** made again from the new movements. The last clang has its silence back: the sound drops away in the quarter of a second before it.

### How it was checked
By eleven specialists and by me, in single frames and rows of frames of every shot, and by program: number of swords and lances, hands on grips, sliding feet, frozen or jumping people, the aim of the lances, 315 of 319 sounds within 20 ms of their event. **Nobody has watched it as a running film and nobody has heard it: please watch and listen.**

### Not good enough yet, most important first
1. **The fall (23):** in the last 20 frames of the slow motion White's arms and legs hardly change their position. His horse's hooves slide a little in this shot.
2. **Wrists** bend 35 to 48 degrees for a few frames: the catch (29), the clang (30), the hit (13).
3. **The crowd close by (2):** few people smile, some skirts are stiff, a waved hat looks like a crescent.
4. **Lances coming down (11, 20):** before they are clamped under the arm they point up to 1.6 m beside the other man for a few frames.
5. **Dark's brow scar** is best seen in 5; in 18 the helmet covers it.
6. **The pan (8):** the stand beside the box still smears during the turn.
7. **White's shoulder plates** are perhaps a little too large in his portrait (4).
8. In the small preview the calm shots have no motion blur, to save time.

### For the user to decide
- **The horses' cloth** is ivory with a gold hem, as in the reference picture. Whiter or yellower is one number (`WOOL` in `src/build/cloth_look.py`).
- **The sun** stands at Dark's end since round 2; it is warmer and lower now. `SUN` in `src/grade.py`.

### Render time
- **Preview:** 82 minutes for all 1440 frames (03:54 to 05:16), plus 5 minutes for shot 20, whose light was corrected. The aim of 15 minutes is not reached.
- **Full film:** expected about 5 hours. That is an estimate from two frames each of shots 3 (18.0 s per frame), 13 (9.1 s) and 23 at 1920 x 822 with 96 samples; the full film itself was not rendered. One shot at a time, about half a minute per shot to get ready.


---

# Final version: v6 (29 December 2026)

`out/final-v6.mp4`: 60 seconds, 1920 x 822, 24 fps, 1440 frames, approved by the user. The six princess shots (3, 8, 15, 16, 25, 28) are new; all other frames are those of `final-v5.mp4`. How: `work/princess/PLAN.md`.

More credits, next to the list above: heads and hair from MetaHuman (Epic Games), reshaped after own Seedream portraits, which are also the skin.

YouTube title suggested to the user: "The Joust | A 1-Minute Knight Film Made with Claude and Blender". Chapters: 0:00 The ribbon, 0:19 The first charge, 0:30 The second charge, 0:46 The sword.

## Cleaned up (29 December 2026)

The project is finished. Removed: the copies `knight-fight-local-lastgood` and `-review`, all single frames, backups, logs, trial work, `final-v2`, `final-v5` and `preview`. Kept: `final-v6.mp4`, `thumbnail.png`, sound and score, the small older versions in `out/versions`, and all source, models and motion. Older notes may name files that are gone.

To render again: `render_final.cmd`. The horses' cloth is simulated again the first time (it was a cache of 9 GB), and sound effects are made again from the source, so both take longer once.
